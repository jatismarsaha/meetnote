"""meetnote: record meetings and turn them into local, timestamped notes with Whisper (MLX on Apple GPU, or faster-whisper)."""
import argparse
import ctypes
import importlib.util
import itertools
import datetime as dt
import json
import os
import platform
import plistlib
import queue
import re
import shutil
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
import wave
from pathlib import Path

import numpy as np

RATE = 16000  # whisper's native sample rate
NOTES_DIR = Path.home() / "MeetNotes"
# harmless numpy/Accelerate noise on macOS during feature extraction
warnings.filterwarnings("ignore", message=".*encountered in matmul")


MLX_REPOS = {"large-v3-turbo": "mlx-community/whisper-large-v3-turbo", "turbo": "mlx-community/whisper-large-v3-turbo",
             "distil-large-v3": "mlx-community/distil-whisper-large-v3"}


def mlx_available():
    return sys.platform == "darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx_whisper")


class FasterEngine:
    """faster-whisper on the CPU: works on every Mac."""
    def __init__(self, name):
        from faster_whisper import WhisperModel
        self.model = WhisperModel("large-v3-turbo" if name == "turbo" else name, device="cpu", compute_type="int8")

    def segments(self, audio, language=None, context=None):
        segs, info = self.model.transcribe(audio, vad_filter=True, beam_size=5, **whisper_opts(language, context))
        return [(s.start, s.end, s.text.strip()) for s in segs], info.language, info.duration


class MlxEngine:
    """MLX on the Apple Silicon GPU: ~3x faster than CPU."""
    def __init__(self, name):
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder
        self.repo = name if "/" in name else MLX_REPOS.get(name, f"mlx-community/whisper-{name}-mlx")
        # load (and download) now, into the cache mlx_whisper.transcribe uses, so a bad name fails before recording
        ModelHolder.get_model(self.repo, mx.float16)

    def segments(self, audio, language=None, context=None):
        import mlx_whisper
        from faster_whisper import decode_audio  # reads any audio/video file without needing ffmpeg
        from faster_whisper.vad import SpeechTimestampsMap, get_speech_timestamps
        if isinstance(audio, str):
            audio = decode_audio(audio, sampling_rate=RATE)
        # MLX has no voice filter, and Whisper invents text ("Thank you.") in silence:
        # transcribe only the speech, then map times back to the full recording.
        speech = get_speech_timestamps(audio)
        if not speech:
            return [], language or "unknown", len(audio) / RATE
        opts = whisper_opts(language, context)
        opts.pop("multilingual")  # mlx_whisper can't switch: it detects the language once, from the first 30 s
        segs = []
        for window in speech_windows(speech):  # mlx_whisper holds the whole input's spectrogram in memory
            r = mlx_whisper.transcribe(speech_only(audio, window), path_or_hf_repo=self.repo, verbose=None, **opts)
            opts["language"] = r["language"]  # keep the first window's language, as one pass would
            t = SpeechTimestampsMap(window, RATE)  # counts everything before the window as silence: absolute times
            segs += [(t.get_original_time(s["start"]), t.get_original_time(s["end"], is_end=True), s["text"].strip())
                     for s in r["segments"]]
        return segs, opts["language"], len(audio) / RATE


def speech_only(audio, speech):
    """The speech stretches joined in one copy (faster-whisper's collect_chunks re-copies per stretch: 11 GB for 1 h)."""
    return np.concatenate([audio[c["start"]:c["end"]] for c in speech])


def speech_windows(speech, limit=20 * 60 * RATE):
    """Group speech stretches into windows of at most `limit` samples of speech (a longer stretch stays whole)."""
    windows, size = [[]], 0
    for c in speech:
        if windows[-1] and size + c["end"] - c["start"] > limit:
            windows.append([])
            size = 0
        windows[-1].append(c)
        size += c["end"] - c["start"]
    return windows


def load_model(name, engine="auto"):
    # a Hugging Face repo that isn't an MLX conversion is a faster-whisper (CTranslate2) model
    use_mlx = engine == "mlx" or (engine == "auto" and mlx_available() and ("/" not in name or "mlx" in name.lower()))
    print(f"Loading model '{name}' on {'Apple GPU (MLX)' if use_mlx else 'CPU'} (downloads it the first time)...",
          file=sys.stderr)
    try:
        return MlxEngine(name) if use_mlx else FasterEngine(name)
    except Exception as e:
        raise SystemExit(f"Can't load model '{name}': {e}\nCheck the name (see `meetnote record -h`), your internet "
                         f"connection, or try --engine {'faster' if use_mlx else 'mlx'}.")


def ts(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# Whisper has no "Hinglish" language; decoding as Hindi with a romanized example prompt
# keeps mixed Hindi-English speech in Roman script instead of Devanagari or an English translation.
HINGLISH_PROMPT = "Haan, toh aaj ki meeting mein hum project ke baare mein baat karenge. Deadline Friday hai, okay?"


def whisper_opts(language=None, context=None):
    if language and language.lower() == "hinglish":
        return {"language": "hi", "initial_prompt": HINGLISH_PROMPT + (" " + context if context else ""),
                "multilingual": False}
    # with no language given, faster-whisper detects it per stretch of audio so meetings that switch languages work
    return {"language": language, "initial_prompt": context, "multilingual": language is None}


def transcribe(model, audio, language=None, context=None, echo=True):
    """Return list of (start, end, text). `audio` is a file path or float32 16 kHz array."""
    segments, lang, duration = model.segments(audio, language, context)
    out = [s for s in segments if s[2]]
    for start, _, text in out if echo else []:
        print(f"[{ts(start)}] {text}", flush=True)
    return out, lang, duration


def summarize(transcript_text, ollama_model):
    """Ask a local Ollama model for a summary. Returns None if Ollama isn't running."""
    prompt = (
        "You are a meeting assistant. From this meeting transcript write, in Markdown:\n"
        "## Summary (3-6 bullets)\n## Key decisions\n## Action items (owner, task, due date if said)\n"
        "## Open questions\nOnly use facts from the transcript.\n\nTranscript:\n" + transcript_text
    )
    # Ollama's default context window silently drops the start of a long meeting
    body = json.dumps({"model": ollama_model, "prompt": prompt, "stream": False,
                       "options": {"num_ctx": 32768}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.loads(r.read())["response"].strip()
    except urllib.error.HTTPError as e:
        why = (f"Ollama has no model '{ollama_model}'. Run: ollama pull {ollama_model}" if e.code == 404
               else f"Ollama error {e.code}: {e.read().decode(errors='replace')[:200]}")
    except OSError as e:
        why = f"Ollama not reachable ({e}). Install from https://ollama.com"
    except (ValueError, KeyError, AttributeError) as e:
        why = f"unexpected reply from Ollama ({e!r})"
    print(f"Skipping summary: {why}", file=sys.stderr)
    return None


def write_notes(folder, title, segments, language, duration, summary, source, started):
    lines = [
        f"# {title}", "",
        f"- **Date:** {started:%Y-%m-%d %H:%M}",
        f"- **Duration:** {ts(duration)}",
        f"- **Language:** {language}",
        f"- **Audio:** {source}",
    ] + (["- **Screen video:** screen.mov"] if (folder / "screen-raw.mov").exists() else []) + [""]
    if summary:
        lines += [summary, ""]
    lines += ["## Transcript", ""]
    lines += [f"**[{ts(s)}]** {t}  " for s, _, t in segments]
    md = folder / "notes.md"
    md.write_text("\n".join(lines) + "\n")
    (folder / "transcript.txt").write_text(" ".join(t for _, _, t in segments) + "\n")
    return md


def make_folder(title, when=None):
    """A new folder for every recording: reusing one would overwrite its audio.wav."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower())[:60].strip("-") or "meeting"
    base = f"{when or dt.datetime.now():%Y-%m-%d_%H%M}_{slug}"
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    for n in itertools.count(1):
        folder = NOTES_DIR / (base if n == 1 else f"{base}-{n}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            pass


def finish(args, model, audio_path, folder, started=None, echo=True, audio=None):
    """`audio` is the already decoded file, if any; `started` is when the meeting began."""
    print("\nTranscribing full recording...", file=sys.stderr)
    segments, language, duration = transcribe(model, str(audio_path) if audio is None else audio,
                                              args.language, args.context, echo)
    summary = None
    if args.summarize and segments:
        print("Summarizing with Ollama...", file=sys.stderr)
        summary = summarize("\n".join(f"[{ts(s)}] {t}" for s, _, t in segments), args.ollama_model)
    source = audio_path.name if audio_path.parent == folder else str(audio_path)
    md = write_notes(folder, args.title, segments, language, duration, summary, source, started or dt.datetime.now())
    print(f"\nSaved: {md}")
    return md


SCREEN_BLOCKED = ("macOS blocked the screen recording. Allow meetnote in System Settings > "
                  "Privacy & Security > Screen & System Audio Recording, then quit and reopen meetnote.")


def start_screen(folder):
    """Start a full-screen video, with the Mac's sound (the other people) and the mic, using macOS screencapture."""
    # stdin stays open because screencapture also stops at the end of its input
    proc = subprocess.Popen(["screencapture", "-v", "-x", "-C", "-g", "-A", str(folder / "screen-raw.mov")],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    if proc.poll() is not None:  # it quits at once when macOS refuses the permission
        notify(SCREEN_BLOCKED)
        return None
    proc.helpers = replayd_pids()
    OWN_PIDS.update({proc.pid} | proc.helpers)
    return proc


def replayd_pids():
    """macOS's recording service, which holds the mic for screencapture: it must not look like a meeting app."""
    out = subprocess.run(["pgrep", "-x", "replayd"], capture_output=True, text=True).stdout
    return {int(p) for p in out.split()}


def stop_screen(proc):
    proc.send_signal(signal.SIGINT)  # what Ctrl+C does: it finishes writing the movie
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        proc.kill()
    OWN_PIDS.difference_update({proc.pid} | proc.helpers)


def shrink_screen(folder):
    """Re-encode the raw recording (several GB an hour) to HEVC 1080p as screen.mov, keeping the raw file if that fails."""
    raw, out = folder / "screen-raw.mov", folder / "screen.mov"
    if not raw.exists():
        return
    r = subprocess.run(["avconvert", "-s", str(raw), "-p", "PresetHEVC1920x1080", "-o", str(out), "--replace"],
                       capture_output=True)
    if r.returncode == 0 and out.exists() and out.stat().st_size:
        raw.unlink()
    else:
        raw.replace(out)


def record_to(path, device=None, stop=None, on_chunk=None):
    """Record the mic to a 16 kHz WAV until `stop` is set or Ctrl+C."""
    import sounddevice as sd
    q = queue.Queue()
    stop = stop or threading.Event()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)

        def write(data):
            # write every chunk to disk immediately so a crash never loses the meeting
            wf.writeframes((np.clip(data, -1, 1) * 32767).astype(np.int16).tobytes())
            if on_chunk:
                on_chunk(data)

        try:
            with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", device=device,
                                callback=lambda indata, frames, t, status: q.put(indata[:, 0].copy())):
                while not stop.is_set():
                    try:
                        write(q.get(timeout=0.2))
                    except queue.Empty:
                        pass
        except KeyboardInterrupt:
            pass
        while not q.empty():
            write(q.get())


def cmd_record(args):
    model = load_model(args.model, args.engine)
    started = dt.datetime.now()
    folder = make_folder(args.title, started)
    audio_path = folder / "audio.wav"
    live, live_q = [], queue.Queue(maxsize=2)  # a slow Mac skips preview chunks instead of falling behind

    def live_preview():
        # shortcut: preview chunks are cut every N seconds so words at the edges can be clipped;
        # the final notes come from a full pass over the whole recording.
        while True:
            chunk = live_q.get()
            if chunk is None:
                return
            for _, _, text in model.segments(chunk, args.language, args.context)[0]:
                if text:
                    print(f"  … {text}", flush=True)

    def on_chunk(data):
        live.append(data)
        if sum(len(c) for c in live) >= RATE * args.chunk:
            try:
                live_q.put_nowait(np.concatenate(live))
            except queue.Full:
                pass
            live.clear()

    preview = threading.Thread(target=live_preview, daemon=True)
    if args.live:
        preview.start()
    stop = threading.Event()
    if args.auto_stop:
        threading.Thread(target=stop_when_meeting_ends, args=(stop, args.end_after), daemon=True).start()
    print(f"Recording to {audio_path}\nPress Ctrl+C to stop"
          f"{' (or it stops by itself when the meeting app leaves the mic)' if args.auto_stop else ''}.\n", file=sys.stderr)
    screen = start_screen(folder) if args.screen else None
    try:
        record_to(audio_path, args.device, stop, on_chunk=on_chunk if args.live else None)
    finally:  # never leave the screen recorder running
        if screen:
            stop_screen(screen)
    print("\nStopped.", file=sys.stderr)
    if args.live:
        # two transcriptions on one MLX model crash the process: drop pending previews and let the current one end
        try:
            while True:
                live_q.get_nowait()
        except queue.Empty:
            pass
        live_q.put(None)
        preview.join()
    finish(args, model, audio_path, folder, started)
    if args.screen:
        print("Compressing the screen video...", file=sys.stderr)
        shrink_screen(folder)


def cmd_transcribe(args):
    from faster_whisper import decode_audio  # reads any audio/video file without needing ffmpeg
    src = Path(args.file).expanduser().resolve()
    if not src.is_file():
        sys.exit(f"File not found: {src}")
    try:
        audio = decode_audio(str(src), sampling_rate=RATE)
    except Exception as e:
        sys.exit(f"Can't read audio from {src}: {e}")
    if args.title == "Meeting":
        args.title = src.stem
    model = load_model(args.model, args.engine)
    finish(args, model, src, make_folder(args.title), audio=audio)


def cmd_devices(args):
    import sounddevice as sd
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            print(f"{i}: {d['name']}")


def _fourcc(code):
    return int.from_bytes(code.encode(), "big")


class _Addr(ctypes.Structure):
    _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]


CA = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")


def _prop(obj, selector, ctype):
    val, size = ctype(), ctypes.c_uint32(ctypes.sizeof(ctype))
    addr = _Addr(_fourcc(selector), _fourcc("glob"), 0)
    err = CA.AudioObjectGetPropertyData(obj, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(val))
    return None if err else val.value


def _ids(obj, selector, scope="glob"):
    """A list-of-AudioObjectIDs property, or None if it can't be read."""
    addr, size = _Addr(_fourcc(selector), _fourcc(scope), 0), ctypes.c_uint32(0)
    if CA.AudioObjectGetPropertyDataSize(obj, ctypes.byref(addr), 0, None, ctypes.byref(size)):
        return None
    ids = (ctypes.c_uint32 * (size.value // 4))()
    if CA.AudioObjectGetPropertyData(obj, ctypes.byref(addr), 0, None, ctypes.byref(size), ids):
        return None
    return list(ids)


def recording_pids(procs):
    """PIDs that really record, from (pid, is_running_input, input_devices) per CoreAudio process.
    Siri (corespeechd) and MediaRemoteUIService tap the speakers whenever sound plays (YouTube, `say`):
    CoreAudio calls that running input too, but those taps read from no input device."""
    return {pid for pid, running, devices in procs if pid is not None and running and devices}


def mic_users():
    """PIDs of apps recording from any mic right now, or None if this macOS (before 14.2) can't tell."""
    procs = _ids(1, "prs#")  # kAudioHardwarePropertyProcessObjectList
    if procs is None:
        return None
    rows = []
    for p in procs:
        # 'piri' = kAudioProcessPropertyIsRunningInput, 'ppid' = kAudioProcessPropertyPID,
        # 'pdv#' in the input scope = kAudioProcessPropertyDevices it reads from
        running = _prop(p, "piri", ctypes.c_uint32)
        rows.append((_prop(p, "ppid", ctypes.c_int32), running, running and _ids(p, "pdv#", "inpt")))
    return recording_pids(rows)


OWN_PIDS = {os.getpid()}  # meetnote and its screen recorder, which also opens the mic


def mic_in_use():
    """True if an app other than meetnote itself is using a microphone."""
    users = mic_users()
    if users is not None:
        return bool(users - OWN_PIDS)
    # older macOS: can only ask whether the default mic is on at all (meetnote's own recording included)
    dev = _prop(1, "dIn ", ctypes.c_uint32)  # kAudioHardwarePropertyDefaultInputDevice
    return bool(dev and _prop(dev, "gone", ctypes.c_uint32))  # kAudioDevicePropertyDeviceIsRunningSomewhere


def stop_when_meeting_ends(stop, grace=20, on_end=None, poll=2, enabled=lambda: True):
    """Set `stop` once another app has used the mic during this recording and then left it for `grace` seconds.
    A recording with no meeting app (an in-person meeting) never stops by itself. `enabled` is checked live."""
    if mic_users() is None:
        print("Auto-stop needs macOS 14.2 or newer (older ones can't tell meetnote's own recording from the "
              "meeting app's): stop the recording yourself.", file=sys.stderr)
        return
    seen, quiet_since = False, None
    while not stop.wait(poll):
        if not enabled():
            seen, quiet_since = False, None
        elif mic_in_use():
            seen, quiet_since = True, None
        elif seen:
            quiet_since = quiet_since or time.time()
            if time.time() - quiet_since >= grace:
                print("\nThe meeting app let go of the mic: meeting over, stopping.", file=sys.stderr)
                if on_end:
                    on_end()
                stop.set()


class MeetingDetector:
    """Says when to ask about a meeting: the mic has been busy `on` seconds in a row. Asks once per mic session,
    re-arming after `off` idle seconds, so a flickering mic (system audio services) doesn't pop up."""
    def __init__(self, busy_now, on=3, off=5):
        self.armed, self.on, self.off = not busy_now, on, off  # never ask for a mic that was already on
        self.busy_since = self.idle_since = None

    def update(self, busy, now, can_ask=True):
        """True when it's time to ask. While `can_ask` is False (e.g. saving notes) a meeting stays pending."""
        if not busy:
            self.busy_since = None
            self.idle_since = now if self.idle_since is None else self.idle_since
            self.armed = self.armed or now - self.idle_since >= self.off
            return False
        self.idle_since = None
        self.busy_since = now if self.busy_since is None else self.busy_since
        if self.armed and can_ask and now - self.busy_since >= self.on:
            self.armed = False
            return True
        return False


def ask_to_start():
    """Mac popup; True if the user clicks Start. Times out as 'no' after 60 s."""
    script = ('display dialog "Your microphone just turned on. Looks like a meeting started.\\n\\n'
              'Start taking notes with meetnote?" with title "meetnote" buttons {"Not now", "Start"} '
              'default button "Start" giving up after 60')
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return "button returned:Start" in r.stdout and "gave up:true" not in r.stdout


def record_cmd(args, cmd="record"):
    """The command line that runs `cmd` (record, app or watch) with every option it shares with `args`."""
    out = [sys.executable, "-m", "meetnote", cmd, f"--title={args.title}", f"--model={args.model}",
           f"--engine={args.engine}", f"--ollama-model={args.ollama_model}"]
    out += [f"--language={args.language}"] if args.language else []
    out += [f"--context={args.context}"] if args.context else []
    out += ["--summarize"] if args.summarize else []
    out += ["--screen"] if args.screen else []
    if cmd != "watch" and getattr(args, "device", None) is not None:
        out.append(f"--device={args.device}")
    if cmd == "watch":
        out.append(f"--interval={args.interval}")
    return out


def open_recording_window(args):
    cmd = " ".join(shlex.quote(c) for c in record_cmd(args)).replace("\\", "\\\\").replace('"', '\\"')
    subprocess.run(["osascript", "-e", f'tell application "Terminal" to do script "{cmd}"',
                    "-e", 'tell application "Terminal" to activate'])


PLIST = Path.home() / "Library/LaunchAgents/com.meetnote.watch.plist"
APP = Path.home() / "Applications/meetnote.app"
# outside the signed app, so changing options never changes its signature (macOS ties the mic permission to it)
RUN_SH = Path.home() / "Library/Application Support/meetnote/run.sh"
LAUNCHER_C = r"""
#include <pwd.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
int main(void) {
    char script[4096]; pid_t child; int status;
    const char *home = getenv("HOME");
    if (!home) home = getpwuid(getuid())->pw_dir;
    snprintf(script, sizeof script, "%s/Library/Application Support/meetnote/run.sh", home);
    char *argv[] = {"/bin/sh", script, NULL};
    if (posix_spawn(&child, "/bin/sh", NULL, NULL, argv, environ)) return 1;
    waitpid(child, &status, 0);
    return WEXITSTATUS(status);
}
"""


def build_app(prog, log):
    """Wrap the menu bar app in a real .app. macOS silently gives a bare Python process started at login
    a silent microphone; an app that declares microphone use gets the normal "allow microphone" prompt."""
    RUN_SH.parent.mkdir(parents=True, exist_ok=True)
    RUN_SH.write_text("exec " + " ".join(shlex.quote(c) for c in prog) + f" >> {shlex.quote(log)} 2>&1\n")
    info = plistlib.dumps({
        "CFBundleIdentifier": "com.meetnote.app", "CFBundleName": "meetnote", "CFBundleExecutable": "meetnote",
        "CFBundlePackageType": "APPL", "CFBundleVersion": "1", "LSUIElement": True,
        "NSMicrophoneUsageDescription": "meetnote records your meetings to write notes on this Mac.",
    })
    # rebuilding re-signs the app and macOS forgets the mic permission, so keep it unless the launcher changed
    if (APP / "Contents/MacOS/meetnote").exists() and all(
            p.exists() and p.read_bytes() == b for p, b in ((APP / "Contents/Info.plist", info),
                                                             (APP / "Contents/Resources/launcher.c", LAUNCHER_C.encode()))):
        return
    build = APP.parent / ".meetnote-build"  # build aside, so a failed build leaves the installed app alone
    shutil.rmtree(build, ignore_errors=True)
    new = build / APP.name
    (new / "Contents/MacOS").mkdir(parents=True)
    (new / "Contents/Resources").mkdir()
    (new / "Contents/Info.plist").write_bytes(info)
    # macOS only asks for the mic on behalf of a compiled app, so the launcher is a tiny C program.
    # It starts python as a child (not exec) so the mic use is credited to meetnote.app.
    src = new / "Contents/Resources/launcher.c"
    src.write_text(LAUNCHER_C)
    subprocess.run(["cc", "-O2", "-o", str(new / "Contents/MacOS/meetnote"), str(src)], check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", str(new)], check=True, capture_output=True)
    shutil.rmtree(APP, ignore_errors=True)
    new.rename(APP)
    build.rmdir()


def install_agent(args):
    log = str(NOTES_DIR / f"{args.cmd}.log")
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    prog = record_cmd(args, args.cmd)
    if args.cmd == "app":
        if subprocess.run(["xcode-select", "-p"], capture_output=True).returncode:
            sys.exit("meetnote app --install needs Apple's Command Line Tools to build meetnote.app.\n"
                     "Run: xcode-select --install   then run this command again.")
        try:  # build before touching the old install, so a failure leaves it working
            build_app(prog, log)
        except (OSError, subprocess.CalledProcessError) as e:
            sys.exit(f"Couldn't build meetnote.app: {e}")
        job = {"ProgramArguments": ["/usr/bin/open", "-a", str(APP)]}  # no KeepAlive: Quit means quit
    else:
        job = {"ProgramArguments": prog, "KeepAlive": True, "ThrottleInterval": 30,
               "StandardOutPath": log, "StandardErrorPath": log}
    stop_agent()
    if args.cmd == "watch":  # the watcher replaces the app
        shutil.rmtree(APP, ignore_errors=True)
        RUN_SH.unlink(missing_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps({"Label": "com.meetnote.watch", "RunAtLoad": True, **job}))
    r = subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(PLIST)], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"Installed, but launchctl couldn't start it now ({r.stderr.strip()}). It starts at your next login.")
    print(f"meetnote {args.cmd} will now run in the background, and at every login.\nLog: {log}")


def agent_pids(ps_output, exe):
    """meetnote.app's launcher and its python child, from `ps -axo pid=,ppid=,command=`; never this process."""
    rows = [r for r in (line.split(None, 2) for line in ps_output.splitlines()) if len(r) == 3]
    launchers = {int(pid) for pid, _, command in rows if command.startswith(exe)}
    children = {int(pid) for pid, ppid, _ in rows if int(ppid) in launchers}
    return (launchers | children) - {os.getpid(), os.getppid()}


def stop_agent():
    """Stop the installed watcher or menu bar app (not a `meetnote watch` someone runs in a Terminal)."""
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(PLIST)], capture_output=True)
    ps = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    for pid in agent_pids(ps, str(APP / "Contents/MacOS/meetnote")):  # started by `open`, so not in the launchd job
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def uninstall_agent(quiet=False):
    stop_agent()
    for f in (PLIST, RUN_SH):
        if f.exists():
            f.unlink()
    if APP.exists():
        shutil.rmtree(APP)
    if not quiet:
        print("meetnote removed from login.")


def cmd_watch(args):
    if args.install:
        return install_agent(args)
    if args.uninstall:
        return uninstall_agent()
    trim_log("watch")
    print("Watching for meetings (mic turning on). Ctrl+C to quit.", flush=True)
    detector = MeetingDetector(mic_in_use())
    while True:
        if detector.update(mic_in_use(), time.monotonic()):
            print(f"{dt.datetime.now():%H:%M} mic turned on, asking", flush=True)
            if ask_to_start():
                open_recording_window(args)
        time.sleep(args.interval)


def trim_log(name):
    """Start the background log afresh once it passes 1 MB, so it can't grow forever."""
    log = NOTES_DIR / f"{name}.log"
    if log.exists() and log.stat().st_size > 1_000_000:
        log.write_text("")


def mic_works(device=None, seconds=1.0):
    """Open the mic briefly (this is what makes macOS ask for permission) and check it hears anything.
    macOS answers a blocked mic with pure zeros rather than an error."""
    import sounddevice as sd
    audio = sd.rec(int(seconds * RATE), samplerate=RATE, channels=1, dtype="int16", device=device, blocking=True)
    return bool(np.any(audio))


MIC_BLOCKED = ("meetnote heard no sound from the microphone. If macOS blocked it, allow meetnote in "
               "System Settings > Privacy & Security > Microphone.")


def notify_cmd(text):
    # the text goes in as an argument, not into the script, so quotes in an error message can't break it
    return ["osascript", "-e", "on run argv", "-e", 'display notification (item 1 of argv) with title "meetnote"',
            "-e", "end run", text]


def notify(text):
    subprocess.run(notify_cmd(text))


def cmd_app(args):
    if args.install:
        return install_agent(args)
    if args.uninstall:
        return uninstall_agent()
    import rumps

    class MeetnoteApp(rumps.App):
        # AppKit must only be touched on the main thread, so worker threads set self.state
        # and the 1-second timer redraws the menu from it.
        def __init__(self):
            super().__init__("meetnote", title="🎙", quit_button=None)
            self.toggle_item = rumps.MenuItem("Start recording", callback=self.toggle)
            self.watch_item = rumps.MenuItem("Ask when a meeting starts", callback=self.toggle_watch)
            self.watch_item.state = True
            self.auto_item = rumps.MenuItem("Stop when the meeting ends", callback=self.toggle_watch)
            self.auto_item.state = True
            self.screen_item = rumps.MenuItem("Record screen video", callback=self.toggle_watch)
            self.screen_item.state = args.screen
            self.menu = [
                self.toggle_item, None,
                rumps.MenuItem("Open notes folder", callback=lambda _: subprocess.run(["open", str(NOTES_DIR)])),
                self.watch_item, self.auto_item, self.screen_item, None,
                rumps.MenuItem("Quit meetnote", callback=self.quit),
            ]
            self.state, self.started, self.model = "idle", 0.0, None
            self.want_start = self.asking = self.quitting = False
            self.model_lock = threading.Lock()
            self.detector = MeetingDetector(mic_in_use())
            self.timer = rumps.Timer(self.tick, 1)
            self.timer.start()

        def tick(self, _):
            if self.quitting and self.state == "idle":
                rumps.quit_application()
                return
            if self.want_start:
                self.want_start = False
                self.start()
            if self.state == "recording":
                self.title = f"🔴 {ts(time.time() - self.started)}"
                self.toggle_item.title = "Stop & save notes"
                self.detector.armed = False  # the meeting being recorded mustn't pop up again afterwards
                return
            self.title = "⏳" if self.state == "saving" else "🎙"
            self.toggle_item.title = "Saving notes…" if self.state == "saving" else "Start recording"
            can_ask = self.state == "idle" and not self.asking
            if self.detector.update(mic_in_use(), time.monotonic(), can_ask) and self.watch_item.state:
                self.asking = True
                threading.Thread(target=self.ask, daemon=True).start()

        def ask(self):
            self.want_start = ask_to_start()
            self.asking = False

        def toggle(self, _):
            if self.state == "idle":
                self.start()
            elif self.state == "recording":
                self.stop_evt.set()
                self.state = "saving"

        def toggle_watch(self, item):
            item.state = not item.state

        def start(self):
            if self.state != "idle":
                return
            self.started_at = dt.datetime.now()
            self.folder = make_folder(args.title, self.started_at)
            self.audio = self.folder / "audio.wav"
            self.stop_evt = threading.Event()
            self.started, self.state = time.time(), "recording"
            self.auto_ended = False
            self.worker = threading.Thread(target=self.record_and_save, daemon=True)
            self.worker.start()
            threading.Thread(target=stop_when_meeting_ends, daemon=True,
                             args=(self.stop_evt, 20, lambda: setattr(self, "auto_ended", True)),
                             kwargs={"enabled": lambda: self.auto_item.state}).start()

        def get_model(self):
            with self.model_lock:
                if self.model is None:
                    self.model = load_model(args.model, args.engine)
            return self.model

        def record_and_save(self):
            try:
                screen = start_screen(self.folder) if self.screen_item.state else None
                try:
                    record_to(self.audio, args.device, self.stop_evt)
                finally:  # never leave the screen recorder running
                    self.state = "saving"
                    if screen:
                        stop_screen(screen)
                md = finish(args, self.get_model(), self.audio, self.folder, self.started_at, echo=False)
                shrink_screen(self.folder)
                notify("Meeting ended: notes saved" if self.auto_ended else "Meeting notes saved")
                subprocess.run(["open", str(md)])
            except (Exception, SystemExit) as e:  # keep the menu bar app alive; the audio stays on disk
                kept = self.audio.exists() and self.audio.stat().st_size > 44  # 44 = empty WAV header
                notify(f"Error: {e}" + (f" | Audio kept. To retry: meetnote transcribe {shlex.quote(str(self.audio))}"
                                        if kept else ""))
            self.state = "idle"

        def quit(self, _):
            if self.state == "recording":
                self.stop_evt.set()
                self.state = "saving"
            if self.state == "saving":  # the timer quits once the notes are saved
                self.quitting = True
                notify("Saving your notes first; meetnote quits when they're done.")
                return
            rumps.quit_application()

    trim_log("app")
    app = MeetnoteApp()

    def startup():  # ask for the mic and load the model at launch, not mid-meeting
        try:
            if not mic_works(args.device):
                notify(MIC_BLOCKED)
                subprocess.run(["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"])
        except Exception as e:
            notify(f"meetnote can't open the microphone: {e}")
        try:
            app.get_model()
        except (Exception, SystemExit) as e:
            notify(str(e))
    threading.Thread(target=startup, daemon=True).start()
    from AppKit import NSApplication
    NSApplication.sharedApplication().setActivationPolicy_(1)  # accessory: menu bar only, no Dock icon
    app.run()


def language(value):
    from faster_whisper.tokenizer import _LANGUAGE_CODES
    if value.lower() == "hinglish" or value in _LANGUAGE_CODES:
        return value
    raise argparse.ArgumentTypeError(f"unknown language '{value}': use a code like en, hi, bn, or 'hinglish'")


def chunk_seconds(value):
    if int(value) < 5:
        raise argparse.ArgumentTypeError("must be at least 5 seconds")
    return int(value)


def parser():
    p = argparse.ArgumentParser(prog="meetnote", description="Local meeting recorder + transcriber "
                                "(Whisper with MLX on the Apple GPU, or faster-whisper on the CPU).")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-t", "--title", default="Meeting", help="meeting title (used for the folder name)")
    common.add_argument("-m", "--model", default="large-v3-turbo",
                        help="whisper model: tiny, base, small, medium, large-v2, large-v3, large-v3-turbo, "
                             "distil-large-v3, or a Hugging Face repo (default: large-v3-turbo)")
    common.add_argument("--engine", choices=["auto", "mlx", "faster"], default="auto",
                        help="auto: MLX on the Apple Silicon GPU if installed, else faster-whisper on the CPU")
    common.add_argument("-l", "--language", type=language, default=None,
                        help="language code like en, hi, bn, or 'hinglish' for Hindi+English in Roman script; "
                             "default auto-detect")
    common.add_argument("-c", "--context", default=None,
                        help="names, acronyms or topic to improve accuracy, e.g. 'Q3 roadmap, Priya, Kubernetes'")
    common.add_argument("-s", "--summarize", action="store_true",
                        help="add summary, decisions and action items using a local Ollama model")
    common.add_argument("--screen", action="store_true",
                        help="also record a full-screen video with the meeting's sound (screen.mov)")
    common.add_argument("--ollama-model", default="llama3.2", help="Ollama model for --summarize (default: llama3.2)")

    r = sub.add_parser("record", parents=[common], help="record from the mic and take notes")
    r.add_argument("-d", "--device", type=int, default=None, help="input device number (see `meetnote devices`)")
    r.add_argument("--no-live", dest="live", action="store_false", help="don't show live transcript while recording")
    r.add_argument("--chunk", type=chunk_seconds, default=15, help="seconds per live preview chunk (default 15)")
    r.add_argument("--no-auto-stop", dest="auto_stop", action="store_false",
                   help="keep recording after the meeting app (Zoom, Teams, Meet…) stops using the mic")
    r.add_argument("--end-after", type=int, default=20,
                   help="seconds the meeting app must be off the mic before stopping (default 20)")
    r.set_defaults(func=cmd_record)

    t = sub.add_parser("transcribe", parents=[common], help="take notes from an existing audio/video file")
    t.add_argument("file")
    t.set_defaults(func=cmd_transcribe)

    sub.add_parser("devices", help="list microphones / input devices").set_defaults(func=cmd_devices)

    w = sub.add_parser("watch", parents=[common],
                       help="pop up and offer to take notes whenever a meeting turns your mic on")
    w.add_argument("--install", action="store_true", help="run the watcher in the background and at every login")
    w.add_argument("--uninstall", action="store_true", help="stop and remove the background watcher")
    w.add_argument("--interval", type=float, default=2, help="seconds between mic checks (default 2)")
    w.set_defaults(func=cmd_watch)

    a = sub.add_parser("app", parents=[common], help="menu bar app: start/stop recording, meeting popup built in")
    a.add_argument("-d", "--device", type=int, default=None, help="input device number (see `meetnote devices`)")
    a.add_argument("--install", action="store_true", help="run the menu bar app at every login (replaces `watch --install`)")
    a.add_argument("--uninstall", action="store_true", help="stop and remove it from login")
    a.set_defaults(func=cmd_app)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
