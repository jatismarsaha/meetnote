"""Run: python test_meetnote.py  (uses macOS `say` to make speech, then checks notes are written)."""
import io, subprocess, tempfile, threading, urllib.error, urllib.request
from contextlib import redirect_stderr
from pathlib import Path
import numpy as np
import meetnote
from faster_whisper import decode_audio
from faster_whisper.vad import SpeechTimestampsMap, collect_chunks

np.random.seed(0)
real = {k: getattr(meetnote, k) for k in ("NOTES_DIR", "mic_in_use", "mic_users")}

assert meetnote.ts(65) == "01:05" and meetnote.ts(3725) == "01:02:05"
assert meetnote.whisper_opts("Hinglish")["language"] == "hi"

# meeting detection: speaker taps (Siri, MediaRemoteUIService) report running input but read no input device
assert meetnote.recording_pids([(922, 1, []), (500, 1, None), (100, 1, [88]), (None, 1, [88]), (7, 0, 0)]) == {100}

# debounce: a flickering mic never asks; 3 s busy asks once; re-arms only after 5 s idle
d = meetnote.MeetingDetector(busy_now=False)
assert not any(d.update(b, t) for t, b in enumerate([1, 0, 1, 0, 1, 0]))
assert [d.update(True, t) for t in range(10, 15)] == [False, False, False, True, False]
assert not any(d.update(b, t) for t, b in zip(range(20, 30), [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]))  # idle 3 s: not re-armed
assert not any(d.update(False, t) for t in range(30, 36)) and d.update(True, 40) is False and d.update(True, 43)
d = meetnote.MeetingDetector(busy_now=True)  # mic already on at launch
assert not any(d.update(True, t) for t in range(10))
d = meetnote.MeetingDetector(busy_now=False)  # a meeting starting while busy saving still asks afterwards
assert not any(d.update(True, t, can_ask=False) for t in range(6)) and d.update(True, 6)

# notifications: the text is an osascript argument, never part of the script
cmd = meetnote.notify_cmd('Error: "quoted" \\ text')
assert cmd[-1] == 'Error: "quoted" \\ text' and not any("quoted" in c for c in cmd[:-1])

# speech_only matches faster-whisper's collect_chunks
audio = np.random.randn(20000).astype(np.float32)
speech = [{"start": 100, "end": 900}, {"start": 4000, "end": 9000}, {"start": 15000, "end": 15001}]
assert np.array_equal(meetnote.speech_only(audio, speech), np.concatenate(collect_chunks(audio, speech)[0]))
# long recordings go in windows; each window's times map back to the full recording
assert meetnote.speech_windows(speech, limit=5500) == [speech[:1], speech[1:]]
assert meetnote.speech_windows(speech) == [speech]
assert SpeechTimestampsMap(speech[1:], 1000).get_original_time(0.5) == 4.5  # 0.5 s into a window starting at 4 s

# options survive app/watch --install: the generated command parses back to the same options
a = meetnote.parser().parse_args(["app", "-t", "Q3 sync", "-m", "small", "-l", "hi", "--context=-dash, \"quote\"",
                                  "-s", "--ollama-model", "qwen", "-d", "2", "--screen"])
b = meetnote.parser().parse_args(meetnote.record_cmd(a, "app")[3:])
assert {k: v for k, v in vars(a).items() if k != "func"} == {k: v for k, v in vars(b).items() if k != "func"}
w = meetnote.parser().parse_args(["watch", "--interval", "5", "-t", "x"])
assert meetnote.parser().parse_args(meetnote.record_cmd(w, "watch")[3:]).interval == 5
assert meetnote.parser().parse_args(meetnote.record_cmd(w)[3:]).cmd == "record"
for bad in (["record", "-l", "xx"], ["record", "--chunk", "2"]):
    try:
        with redirect_stderr(io.StringIO()):
            meetnote.parser().parse_args(bad)
        raise AssertionError(f"accepted {bad}")
    except SystemExit:
        pass

# uninstall stops only the app's launcher and its child, never this process or a manual `meetnote watch`
ps = f"""  10 1 /Users/u/Applications/meetnote.app/Contents/MacOS/meetnote
  11 10 /usr/bin/python3 -m meetnote app -m small
  12 1 /usr/bin/python3 -m meetnote watch
  {meetnote.os.getpid()} 99 /usr/bin/python3 -m meetnote app --install"""
assert meetnote.agent_pids(ps, "/Users/u/Applications/meetnote.app/Contents/MacOS/meetnote") == {10, 11}

# a summary failure is reported, not raised
def no_model(*a, **k):
    raise urllib.error.HTTPError("u", 404, "not found", {}, io.BytesIO(b""))
urlopen, urllib.request.urlopen = urllib.request.urlopen, no_model
err = io.StringIO()
with redirect_stderr(err):
    assert meetnote.summarize("hi", "nope") is None
urllib.request.urlopen = urlopen
assert "ollama pull nope" in err.getvalue(), err.getvalue()

with tempfile.TemporaryDirectory() as d:
    meetnote.NOTES_DIR = Path(d)
    # never reuse a folder (that would overwrite audio.wav), and cap long titles
    f1, f2 = meetnote.make_folder("Same"), meetnote.make_folder("Same")
    assert f1 != f2 and f1.is_dir() and f2.is_dir()
    assert len(meetnote.make_folder("x" * 300).name) < 80
    audio = Path(d) / "talk.aiff"
    subprocess.run(["say", "-o", str(audio), "Hello team. We decided to ship the release on Friday."], check=True)
    meetnote.main(["transcribe", str(audio), "-m", "tiny", "-l", "en"])
    notes = next(Path(d).glob("*_talk/notes.md")).read_text()
    assert "Friday" in notes and "## Transcript" in notes, notes

    # silence must give no text, and speech after 10 s of silence must keep its real time
    model = meetnote.load_model("tiny")
    noise = (np.random.randn(meetnote.RATE * 10) * 0.01).astype(np.float32)
    assert model.segments(noise, "en")[0] == [], "made-up text in silence"
    segs = model.segments(np.concatenate([noise, decode_audio(str(audio))]), "en")[0]
    assert segs and segs[0][0] >= 9, segs
# auto-stop: never stops without a meeting app; stops after the meeting app leaves the mic
meetnote.mic_users = lambda: set()
stopped = threading.Event()
meetnote.mic_in_use = iter([True] * 5 + [False] * 1000).__next__
t = threading.Thread(target=meetnote.stop_when_meeting_ends, args=(stopped, 0.25), kwargs={"poll": 0.05}); t.start(); t.join(2)
assert stopped.is_set(), "did not stop after the meeting app left the mic"
never = threading.Event()
meetnote.mic_in_use = lambda: False
t = threading.Thread(target=meetnote.stop_when_meeting_ends, args=(never, 0.25), kwargs={"poll": 0.05}, daemon=True); t.start(); t.join(1)
assert not never.is_set(), "stopped an in-person recording"
never.set()
# unticking "Stop when the meeting ends" mid-recording takes effect
off = threading.Event()
meetnote.mic_in_use = iter([True] * 5 + [False] * 1000).__next__
t = threading.Thread(target=meetnote.stop_when_meeting_ends, args=(off, 0.25), daemon=True,
                     kwargs={"poll": 0.05, "enabled": lambda: False}); t.start(); t.join(1)
assert not off.is_set(), "auto-stop ignored the menu toggle"
off.set()
# macOS before 14.2 can't tell meetnote's own recording apart: no auto-stop at all
meetnote.mic_users, meetnote.mic_in_use = (lambda: None), (lambda: False)
old = threading.Event()
with redirect_stderr(io.StringIO()):
    meetnote.stop_when_meeting_ends(old, 0, poll=0.01)  # returns at once
assert not old.is_set()
for k, v in real.items():
    setattr(meetnote, k, v)
print("OK")
