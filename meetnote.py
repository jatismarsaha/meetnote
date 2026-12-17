"""meetnote: record meetings and turn them into local, timestamped notes with Whisper (MLX on Apple GPU, or faster-whisper)."""
import argparse
import ctypes
import importlib.util
import datetime as dt
import json
import os
import platform
import plistlib
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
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
    """MLX on the Apple Silicon GPU: ~3x faster than CPU, and keeps mixed-language speech as spoken."""
    def __init__(self, name):
        self.repo = name if "/" in name else MLX_REPOS.get(name, f"mlx-community/whisper-{name}-mlx")

    def segments(self, audio, language=None, context=None):
        import mlx_whisper
        from faster_whisper import decode_audio  # reads any audio/video file without needing ffmpeg
        from faster_whisper.vad import SpeechTimestampsMap, collect_chunks, get_speech_timestamps
        if isinstance(audio, str):
            audio = decode_audio(audio, sampling_rate=RATE)
        # MLX has no voice filter, and Whisper invents text ("Thank you.") in silence:
        # transcribe only the speech, then map times back to the full recording.
        speech = get_speech_timestamps(audio)
        if not speech:
            return [], language or "unknown", len(audio) / RATE
        opts = whisper_opts(language, context)
        opts.pop("multilingual")  # MLX already switches language within a meeting
        r = mlx_whisper.transcribe(np.concatenate(collect_chunks(audio, speech)[0]),
                                   path_or_hf_repo=self.repo, verbose=None, **opts)
        t = SpeechTimestampsMap(speech, RATE)
        segs = [(t.get_original_time(s["start"]), t.get_original_time(s["end"], is_end=True), s["text"].strip())
                for s in r["segments"]]
        return segs, r["language"], len(audio) / RATE


def load_model(name, engine="auto"):
    use_mlx = engine == "mlx" or (engine == "auto" and mlx_available())
    print(f"Loading model '{name}' on {'Apple GPU (MLX)' if use_mlx else 'CPU'} (first run downloads it)...",
          file=sys.stderr)
    return MlxEngine(name) if use_mlx else FasterEngine(name)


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
    # with no language given, detect it per stretch of audio so meetings that switch languages work
    return {"language": language, "initial_prompt": context, "multilingual": language is None}


def transcribe(model, audio, language=None, context=None):
    """Return list of (start, end, text). `audio` is a file path or float32 16 kHz array."""
    segments, lang, duration = model.segments(audio, language, context)
    out = [s for s in segments if s[2]]
    for start, _, text in out:
        print(f"[{ts(start)}] {text}", flush=True)
    return out, lang, duration


def summarize(transcript_text, ollama_model):
    """Ask a local Ollama model for a summary. Returns None if Ollama isn't running."""
    prompt = (
        "You are a meeting assistant. From this meeting transcript write, in Markdown:\n"
        "## Summary (3-6 bullets)\n## Key decisions\n## Action items (owner, task, due date if said)\n"
        "## Open questions\nOnly use facts from the transcript.\n\nTranscript:\n" + transcript_text
    )
    body = json.dumps({"model": ollama_model, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["response"].strip()
    except OSError as e:
        print(f"Skipping summary: Ollama not reachable ({e}). Install from https://ollama.com", file=sys.stderr)
        return None


def write_notes(folder, title, segments, language, duration, summary, source):
    lines = [
        f"# {title}", "",
        f"- **Date:** {dt.datetime.now():%Y-%m-%d %H:%M}",
        f"- **Duration:** {ts(duration)}",
        f"- **Language:** {language}",
        f"- **Audio:** {source}", "",
    ]
    if summary:
        lines += [summary, ""]
    lines += ["## Transcript", ""]
    lines += [f"**[{ts(s)}]** {t}  " for s, _, t in segments]
    md = folder / "notes.md"
    md.write_text("\n".join(lines) + "\n")
    (folder / "transcript.txt").write_text(" ".join(t for _, _, t in segments) + "\n")
    return md


def make_folder(title):
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "meeting"
    folder = NOTES_DIR / f"{dt.datetime.now():%Y-%m-%d_%H%M}_{slug}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def finish(args, model, audio_path, folder):
    print("\nTranscribing full recording...", file=sys.stderr)
    segments, language, duration = transcribe(model, str(audio_path), args.language, args.context)
    summary = None
    if args.summarize and segments:
        print("Summarizing with Ollama...", file=sys.stderr)
        summary = summarize("\n".join(f"[{ts(s)}] {t}" for s, _, t in segments), args.ollama_model)
    md = write_notes(folder, args.title, segments, language, duration, summary, audio_path.name)
    print(f"\nSaved: {md}")
    return md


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
    folder = make_folder(args.title)
    audio_path = folder / "audio.wav"
    live, live_q = [], queue.Queue()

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
            live_q.put(np.concatenate(live))
            live.clear()

    if args.live:
        threading.Thread(target=live_preview, daemon=True).start()
    print(f"Recording to {audio_path}\nPress Ctrl+C to stop.\n", file=sys.stderr)
    record_to(audio_path, args.device, on_chunk=on_chunk if args.live else None)
    live_q.put(None)
    print("\nStopped.", file=sys.stderr)
    finish(args, model, audio_path, folder)


def cmd_transcribe(args):
    src = Path(args.file).expanduser().resolve()
    if not src.exists():
        sys.exit(f"File not found: {src}")
    if args.title == "Meeting":
        args.title = src.stem
    model = load_model(args.model, args.engine)
    finish(args, model, src, make_folder(args.title))


def cmd_devices(args):
    import sounddevice as sd
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            print(f"{i}: {d['name']}")


def _fourcc(code):
    return int.from_bytes(code.encode(), "big")


class _Addr(ctypes.Structure):
    _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]


def mic_in_use():
    """True if any app is using the default microphone (CoreAudio 'is running somewhere')."""
    # shortcut: only checks the default input device; check every input device if a meeting app uses a non-default mic.
    ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
    dev, val = ctypes.c_uint32(0), ctypes.c_uint32(0)
    size = ctypes.c_uint32(4)
    addr = _Addr(_fourcc("dIn "), _fourcc("glob"), 0)  # kAudioHardwarePropertyDefaultInputDevice
    if ca.AudioObjectGetPropertyData(1, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(dev)) or not dev.value:
        return False
    size = ctypes.c_uint32(4)
    addr = _Addr(_fourcc("gone"), _fourcc("glob"), 0)  # kAudioDevicePropertyDeviceIsRunningSomewhere
    if ca.AudioObjectGetPropertyData(dev, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(val)):
        return False
    return bool(val.value)


def ask_to_start():
    """Mac popup; True if the user clicks Start. Times out as 'no' after 60 s."""
    script = ('display dialog "Your microphone just turned on. Looks like a meeting started.\\n\\n'
              'Start taking notes with meetnote?" with title "meetnote" buttons {"Not now", "Start"} '
              'default button "Start" giving up after 60')
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return "button returned:Start" in r.stdout and "gave up:true" not in r.stdout


def record_cmd(args):
    cmd = [sys.executable, "-m", "meetnote", "record", "-m", args.model, "--engine", args.engine]
    if args.language:
        cmd += ["-l", args.language]
    if args.summarize:
        cmd += ["-s", "--ollama-model", args.ollama_model]
    return cmd


def open_recording_window(args):
    cmd = " ".join(shlex.quote(c) for c in record_cmd(args)).replace("\\", "\\\\").replace('"', '\\"')
    subprocess.run(["osascript", "-e", f'tell application "Terminal" to do script "{cmd}"',
                    "-e", 'tell application "Terminal" to activate'])


PLIST = Path.home() / "Library/LaunchAgents/com.meetnote.watch.plist"


def install_agent(args):
    log = str(NOTES_DIR / "watch.log")
    NOTES_DIR.mkdir(exist_ok=True)
    prog = record_cmd(args)
    prog[3] = args.cmd  # same options, but run the watcher or the menu bar app
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps({
        "Label": "com.meetnote.watch", "ProgramArguments": prog,
        "RunAtLoad": True, "KeepAlive": True, "StandardOutPath": log, "StandardErrorPath": log,
    }))
    target = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", target, str(PLIST)], capture_output=True)
    subprocess.run(["launchctl", "bootstrap", target, str(PLIST)], check=True)
    print(f"meetnote {args.cmd} will now run in the background, and at every login.\nLog: {log}")


def uninstall_agent():
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(PLIST)], capture_output=True)
    if PLIST.exists():
        PLIST.unlink()
    print("Background watcher removed.")


def cmd_watch(args):
    if args.install:
        return install_agent(args)
    if args.uninstall:
        return uninstall_agent()
    print("Watching for meetings (mic turning on). Ctrl+C to quit.", flush=True)
    was_busy = mic_in_use()  # don't pop up for a mic that was already on when we started
    while True:
        busy = mic_in_use()
        if busy and not was_busy:
            print(f"{dt.datetime.now():%H:%M} mic turned on, asking", flush=True)
            if ask_to_start():
                open_recording_window(args)
        # ask once per mic session: re-arm only after the mic goes idle again
        was_busy = busy
        time.sleep(args.interval)


def notify(text):
    subprocess.run(["osascript", "-e", f'display notification "{text}" with title "meetnote"'])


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
            self.menu = [
                self.toggle_item, None,
                rumps.MenuItem("Open notes folder", callback=lambda _: subprocess.run(["open", str(NOTES_DIR)])),
                self.watch_item, None,
                rumps.MenuItem("Quit meetnote", callback=self.quit),
            ]
            self.state, self.started, self.model = "idle", 0.0, None
            self.want_start = self.asking = False
            self.was_busy = mic_in_use()
            self.timer = rumps.Timer(self.tick, 1)
            self.timer.start()

        def tick(self, _):
            if self.want_start:
                self.want_start = False
                self.start()
            if self.state == "recording":
                self.title = f"🔴 {ts(time.time() - self.started)}"
                self.toggle_item.title = "Stop & save notes"
                self.was_busy = True  # our own recording keeps the mic on
                return
            self.title = "⏳" if self.state == "saving" else "🎙"
            self.toggle_item.title = "Saving notes…" if self.state == "saving" else "Start recording"
            busy = mic_in_use()
            if busy and not self.was_busy and self.watch_item.state and self.state == "idle" and not self.asking:
                self.asking = True
                threading.Thread(target=self.ask, daemon=True).start()
            self.was_busy = busy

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
            self.folder = make_folder(args.title)
            self.audio = self.folder / "audio.wav"
            self.stop_evt = threading.Event()
            self.started, self.state = time.time(), "recording"
            self.worker = threading.Thread(target=self.record_and_save, daemon=True)
            self.worker.start()

        def record_and_save(self):
            try:
                record_to(self.audio, args.device, self.stop_evt)
                self.state = "saving"
                if self.model is None:
                    self.model = load_model(args.model, args.engine)
                md = finish(args, self.model, self.audio, self.folder)
                notify("Meeting notes saved")
                subprocess.run(["open", str(md)])
            except Exception as e:  # keep the menu bar app alive; the audio stays on disk
                notify(f"Error: {e}. Audio kept in {self.folder}")
            self.state = "idle"

        def quit(self, _):
            if self.state == "recording":
                self.stop_evt.set()
                time.sleep(0.5)  # let the recorder close the WAV file cleanly
                notify(f"Recording saved without notes. Run: meetnote transcribe {self.audio}")
            rumps.quit_application()

    app = MeetnoteApp()
    from AppKit import NSApplication
    NSApplication.sharedApplication().setActivationPolicy_(1)  # accessory: menu bar only, no Dock icon
    app.run()


def main(argv=None):
    p = argparse.ArgumentParser(prog="meetnote", description="Local meeting recorder + transcriber (faster-whisper).")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-t", "--title", default="Meeting", help="meeting title (used for the folder name)")
    common.add_argument("-m", "--model", default="large-v3-turbo",
                        help="whisper model: tiny, base, small, medium, large-v2, large-v3, large-v3-turbo, "
                             "distil-large-v3, or a Hugging Face repo (default: large-v3-turbo)")
    common.add_argument("--engine", choices=["auto", "mlx", "faster"], default="auto",
                        help="auto: MLX on the Apple Silicon GPU if installed, else faster-whisper on the CPU")
    common.add_argument("-l", "--language", default=None, help="language code like en, hi, bn, or 'hinglish' for Hindi+English in Roman script; default auto-detect (handles switching)")
    common.add_argument("-c", "--context", default=None,
                        help="names, acronyms or topic to improve accuracy, e.g. 'Q3 roadmap, Priya, Kubernetes'")
    common.add_argument("-s", "--summarize", action="store_true",
                        help="add summary, decisions and action items using a local Ollama model")
    common.add_argument("--ollama-model", default="llama3.2", help="Ollama model for --summarize (default: llama3.2)")

    r = sub.add_parser("record", parents=[common], help="record from the mic and take notes")
    r.add_argument("-d", "--device", type=int, default=None, help="input device number (see `meetnote devices`)")
    r.add_argument("--no-live", dest="live", action="store_false", help="don't show live transcript while recording")
    r.add_argument("--chunk", type=int, default=15, help="seconds per live preview chunk (default 15)")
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

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
