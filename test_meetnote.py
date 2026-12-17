"""Run: python test_meetnote.py  (uses macOS `say` to make speech, then checks notes are written)."""
import subprocess, tempfile
from pathlib import Path
import numpy as np
import meetnote
from faster_whisper import decode_audio

assert meetnote.ts(65) == "01:05" and meetnote.ts(3725) == "01:02:05"
assert meetnote.whisper_opts("Hinglish")["language"] == "hi"

with tempfile.TemporaryDirectory() as d:
    meetnote.NOTES_DIR = Path(d)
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
import threading
stopped = threading.Event()
meetnote.mic_in_use = iter([True] * 5 + [False] * 1000).__next__
t = threading.Thread(target=meetnote.stop_when_meeting_ends, args=(stopped, 0.25), kwargs={"poll": 0.05}); t.start(); t.join(2)
assert stopped.is_set(), "did not stop after the meeting app left the mic"
never = threading.Event()
meetnote.mic_in_use = lambda: False
t = threading.Thread(target=meetnote.stop_when_meeting_ends, args=(never, 0.25), kwargs={"poll": 0.05}, daemon=True); t.start(); t.join(1)
assert not never.is_set(), "stopped an in-person recording"
never.set()
print("OK")
