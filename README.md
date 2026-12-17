# meetnote

Record a meeting on your Mac and get a timestamped transcript and notes. Everything runs locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), so no audio leaves your machine.

## Install

Needs Python 3.9+ (already on macOS). The pip upgrade is needed because the pip bundled with macOS is too old to install this package.

```bash
python3 -m pip install --user --upgrade pip
python3 -m pip install --user git+https://github.com/jatismarsaha/meetnote.git
```

If `meetnote` isn't found after installing, add pip's bin folder to your PATH:

```bash
echo 'export PATH="$HOME/Library/Python/3.9/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

The first run downloads the Whisper model (`small` is about 500 MB).

## Use

```bash
meetnote record -t "Weekly sync"
```

Press **Ctrl+C** to stop. You'll see a live transcript while it records. When you stop, it transcribes the whole recording again for the best accuracy and saves:

```
~/MeetNotes/2026-12-17_1030_weekly-sync/
  audio.wav        the recording (written as it records, so a crash loses nothing)
  notes.md         title, date, duration, (summary) and the timestamped transcript
  transcript.txt   plain text
```

Already have a recording (mp3, m4a, mp4, wav, …)?

```bash
meetnote transcribe ~/Downloads/call.m4a
```

### Pop up automatically when a meeting starts

```bash
meetnote watch
```

When Zoom, Teams, Google Meet (or any app) turns your microphone on, a popup asks **Start taking notes?** Click **Start** and a Terminal window opens and records; press Ctrl+C there when the meeting ends. The watcher never records or listens by itself: it only checks every 2 seconds whether the mic is on, and asks once per call.

`meetnote watch` runs only while that terminal is open. To have it always running, including after a restart:

```bash
meetnote watch --install
```

Turn it off any time with `meetnote watch --uninstall`. Options like `-m small -s` given to `watch` are used for the recordings it starts. The first time, macOS asks to let it control Terminal: click OK.

### Options

| Option | What it does |
|---|---|
| `-t "Title"` | meeting name |
| `-m small` | model: `tiny`, `base`, `small` (default), `medium`, `large-v3`, `distil-large-v3`. Bigger is more accurate and slower |
| `-l en` | language; auto-detected if omitted (works for Hindi, Bengali and ~100 others) |
| `-c "Priya, Q3 roadmap, K8s"` | names and jargon to help spelling |
| `-s` | add summary, decisions, action items and open questions (needs [Ollama](https://ollama.com)) |
| `-d 3` | record from input device 3 (`meetnote devices` lists them) |
| `--no-live` | skip the live transcript while recording |

### Summaries (optional)

Install [Ollama](https://ollama.com), then:

```bash
ollama pull llama3.2
meetnote record -t "Standup" -s
```

### Recording Zoom / Meet / Teams audio

The mic only hears you (and the other side if you're on speakers). To capture both sides on headphones:

1. Install [BlackHole 2ch](https://existential.audio/blackhole/).
2. In **Audio MIDI Setup**, create a **Multi-Output Device** (your headphones + BlackHole) and set it as the system output.
3. Also create an **Aggregate Device** (your mic + BlackHole).
4. Run `meetnote devices` and record from the Aggregate Device: `meetnote record -d <number>`.

The first recording asks for microphone permission for your Terminal app. If it sits at "Recording…" with no live text, allow your terminal in **System Settings → Privacy & Security → Microphone** and run it again.

## Test

```bash
python3 test_meetnote.py
```
