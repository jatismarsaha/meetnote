"""meetnote: record meetings and turn them into local, timestamped notes with faster-whisper."""
import argparse
import ctypes
import datetime as dt
import json
import os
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


def load_model(name):
    from faster_whisper import WhisperModel
    print(f"Loading model '{name}' (first run downloads it)...", file=sys.stderr)
    return WhisperModel(name, device="cpu", compute_type="int8")


def ts(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def transcribe(model, audio, language=None, context=None):
    """Return list of (start, end, text). `audio` is a file path or float32 16 kHz array."""
    segments, info = model.transcribe(
        audio, language=language, initial_prompt=context,
        vad_filter=True, beam_size=5,
    )
    out = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            out.append((seg.start, seg.end, text))
            print(f"[{ts(seg.start)}] {text}", flush=True)
    return out, info.language, info.duration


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


def cmd_record(args):
    import sounddevice as sd
    model = load_model(args.model)
    folder = make_folder(args.title)
    audio_path = folder / "audio.wav"
    q = queue.Queue()
    live = []  # buffer of float32 chunks for the live preview

    def on_audio(indata, frames, time, status):
        q.put(indata.copy())

    def live_preview():
        # shortcut: preview chunks are cut every N seconds so words at the edges can be clipped;
        # the final notes come from a full pass over the whole recording.
        while True:
            chunk = live_q.get()
            if chunk is None:
                return
            segs, _ = model.transcribe(chunk, language=args.language, initial_prompt=args.context, vad_filter=True)
            for seg in segs:
                if seg.text.strip():
                    print(f"  … {seg.text.strip()}", flush=True)

    live_q = queue.Queue()
    worker = threading.Thread(target=live_preview, daemon=True)
    if args.live:
        worker.start()

    print(f"Recording to {audio_path}\nPress Ctrl+C to stop.\n", file=sys.stderr)
    with wave.open(str(audio_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        try:
            with sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                                device=args.device, callback=on_audio):
                pending = 0
                while True:
                    data = q.get()
                    # write every chunk to disk immediately so a crash never loses the meeting
                    wf.writeframes((np.clip(data[:, 0], -1, 1) * 32767).astype(np.int16).tobytes())
                    if args.live:
                        live.append(data[:, 0])
                        pending += len(data)
                        if pending >= RATE * args.chunk:
                            live_q.put(np.concatenate(live))
                            live.clear()
                            pending = 0
        except KeyboardInterrupt:
            while not q.empty():
                wf.writeframes((np.clip(q.get()[:, 0], -1, 1) * 32767).astype(np.int16).tobytes())
    live_q.put(None)
    print("\nStopped.", file=sys.stderr)
    finish(args, model, audio_path, folder)


def cmd_transcribe(args):
    src = Path(args.file).expanduser().resolve()
    if not src.exists():
        sys.exit(f"File not found: {src}")
    if args.title == "Meeting":
        args.title = src.stem
    model = load_model(args.model)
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
    cmd = [sys.executable, "-m", "meetnote", "record", "-m", args.model]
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
    prog[3] = "watch"  # same options, but run the watcher
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps({
        "Label": "com.meetnote.watch", "ProgramArguments": prog,
        "RunAtLoad": True, "KeepAlive": True, "StandardOutPath": log, "StandardErrorPath": log,
    }))
    target = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", target, str(PLIST)], capture_output=True)
    subprocess.run(["launchctl", "bootstrap", target, str(PLIST)], check=True)
    print(f"meetnote will now watch for meetings in the background, and at every login.\nLog: {log}")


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


def main(argv=None):
    p = argparse.ArgumentParser(prog="meetnote", description="Local meeting recorder + transcriber (faster-whisper).")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-t", "--title", default="Meeting", help="meeting title (used for the folder name)")
    common.add_argument("-m", "--model", default="small",
                        help="whisper model: tiny, base, small, medium, large-v3, distil-large-v3 (default: small)")
    common.add_argument("-l", "--language", default=None, help="language code like en, hi; default auto-detect")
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

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
