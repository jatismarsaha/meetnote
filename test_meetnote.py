"""Run: python test_meetnote.py  (uses macOS `say` to make speech, then checks notes are written)."""
import subprocess, tempfile
from pathlib import Path
import meetnote

assert meetnote.ts(65) == "01:05" and meetnote.ts(3725) == "01:02:05"

with tempfile.TemporaryDirectory() as d:
    meetnote.NOTES_DIR = Path(d)
    audio = Path(d) / "talk.aiff"
    subprocess.run(["say", "-o", str(audio), "Hello team. We decided to ship the release on Friday."], check=True)
    meetnote.main(["transcribe", str(audio), "-m", "tiny", "-l", "en"])
    notes = next(Path(d).glob("*_talk/notes.md")).read_text()
    assert "Friday" in notes and "## Transcript" in notes, notes
print("OK")
