# meetnote

Record a meeting on your Mac and get a timestamped transcript and notes. Everything runs locally, so no audio leaves your machine. On Apple Silicon Macs it runs Whisper on the GPU with [MLX](https://github.com/ml-explore/mlx-examples/tree/main/whisper); other Macs use [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on the CPU.

## Install

Needs Python 3.9+ (already on macOS) and, for the menu bar app, Apple's Command Line Tools (`xcode-select --install`). The pip upgrade is needed because the pip bundled with macOS is too old to install this package.

```bash
python3 -m pip install --user --upgrade pip
python3 -m pip install --user git+https://github.com/jatismarsaha/meetnote.git
```

If `meetnote` isn't found after installing, add pip's bin folder to your PATH:

```bash
echo 'export PATH="$HOME/Library/Python/3.9/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

The first run downloads the Whisper model (the default, `large-v3-turbo`, is about 1.6 GB). On Apple Silicon the install itself is about 900 MB, mostly PyTorch (~340 MB), which mlx-whisper brings with it.

## Menu bar app (easiest)

```bash
meetnote app --install
```

A 🎙 icon appears in your menu bar, and comes back after every restart:

- **Start recording**: the icon turns into 🔴 with a timer.
- **Stop & save notes**: shows ⏳ while it transcribes, then opens `notes.md`.
- **Ask when a meeting starts** (on by default): when Zoom, Teams, Meet or any app turns your mic on, a popup asks whether to start taking notes.
- **Record screen video**: also records the whole screen, with the meeting's sound, as `screen.mov` next to the notes. Turn it on by default with `meetnote app --install --screen`.
- **Stop when the meeting ends** (on by default): once the meeting app has let go of the mic for 20 seconds, recording stops, the notes are saved and you get a notification. A recording with no meeting app, such as an in-person meeting, keeps going until you stop it.
- **Open notes folder**.
- **Quit meetnote**: if a recording is running, it saves the notes first, then quits.

This puts **meetnote.app** in your Applications folder and starts it at every login. The first time it opens, macOS asks to let meetnote use the microphone: click **Allow**. If no prompt appears and meetnote says it heard no sound, run `tccutil reset Microphone com.meetnote.app`, then `meetnote app --install` again. If the mic is ever blocked, meetnote tells you and opens the Microphone settings page. Remove it with `meetnote app --uninstall`. It replaces `meetnote watch --install`, so install only one of them. If you use a menu bar manager such as Bartender, Ice or the « button, the icon may start out hidden: hold ⌘ and drag 🎙 into the visible part of the menu bar.

## Use from the Terminal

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

### Automatic stop

`meetnote record` stops by itself once the meeting app (Teams, Zoom, Meet, …) has stopped using the mic for 20 seconds. It works out which apps are using the mic, which needs macOS 14.2 or newer. Use `--end-after 60` to wait longer, or `--no-auto-stop` to stop only with Ctrl+C. Teams and Zoom let go of the mic when you leave the call. With Google Meet, press Leave or close the tab.

### Options

| Option | What it does |
|---|---|
| `-t "Title"` | meeting name |
| `-m large-v3-turbo` | model: `tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`, `large-v3-turbo` (default), `distil-large-v3`, or any Hugging Face repo such as `mlx-community/whisper-large-v3-mlx` |
| `--engine auto` | `auto` (MLX on the GPU if available), `mlx`, or `faster` (CPU) |
| `-l en` | language code (`en`, `hi`, `bn`, `ta`, …) or `hinglish`; auto-detected if omitted |
| `-c "Priya, Q3 roadmap, K8s"` | names and jargon to help spelling |
| `-s` | add summary, decisions, action items and open questions (needs [Ollama](https://ollama.com)) |
| `-d 3` | record from input device 3 (`meetnote devices` lists them) |
| `--no-live` | skip the live transcript while recording |
| `--chunk 15` | seconds of audio per live transcript line (at least 5) |
| `--ollama-model llama3.2` | Ollama model for `-s` |
| `--end-after 20` | seconds the meeting app must be off the mic before recording stops |
| `--screen` | also record the full screen with sound as `screen.mov` |
| `--no-auto-stop` | record until Ctrl+C, even after the meeting app leaves the mic |
| `--interval 2` | `watch` only: seconds between mic checks |

`app --install` and `watch --install` keep the options you give them.

### Languages

Whisper understands about 100 languages. Leave `-l` out and it detects the language. On the GPU (MLX) it detects it once, from the first 30 seconds; with `--engine faster` it detects it for each stretch of speech, so a meeting that switches between English and Hindi keeps each part as spoken.

- **Hinglish in Roman letters:** `-l hinglish` gives *"Aaj ki meeting mein hum project deadline ke baare mein baat karenge"*.
- **Bengali, Tamil and other languages that look alike:** auto-detect can mistake one for another (Bengali as Hindi, for example). Set the language, such as `-l bn`, to be sure.

### Speed

Tested with `large-v3-turbo` on an M-series MacBook Air, on one minute of audio:

| Engine | Time |
|---|---|
| MLX, Apple GPU (default) | ~11 s |
| faster-whisper, CPU (`--engine faster`) | ~41 s |

A one-hour meeting takes roughly 10–15 minutes to transcribe on the GPU. For faster results, use `-m small` (quicker, but less accurate for Indian languages).

### Summaries (optional)

Install [Ollama](https://ollama.com), then:

```bash
ollama pull llama3.2
meetnote record -t "Standup" -s
```

### Screen video

Add `--screen` (or tick **Record screen video** in the menu bar app) to also record the full screen as `screen.mov` in the meeting's folder. The video's sound includes both your mic and the Mac's own audio, so it has everyone's voices even on headphones (the notes still come from the mic). The first time, macOS asks to allow meetnote in **System Settings → Privacy & Security → Screen & System Audio Recording**; after allowing it, quit and reopen meetnote. Videos are shrunk to HEVC 1080p after the meeting, which takes a little while, and are still about 2–7 GB per hour depending on how much the screen moves, so watch your disk space.

### Recording Zoom / Meet / Teams audio

The mic only hears you (and the other side if you're on speakers). To capture both sides on headphones:

1. Install [BlackHole 2ch](https://existential.audio/blackhole/).
2. In **Audio MIDI Setup**, create a **Multi-Output Device** (your headphones + BlackHole) and set it as the system output.
3. Also create an **Aggregate Device** (your mic + BlackHole).
4. Run `meetnote devices` and record from the Aggregate Device: `meetnote record -d <number>`.

The first recording asks for microphone permission for your Terminal app. If it sits at "Recording…" with no live text, allow your terminal in **System Settings → Privacy & Security → Microphone** and run it again.

## Update

Run the same install command again, then `meetnote app --install` (or `meetnote watch --install`) so the background app uses the new version.

## Uninstall

```bash
meetnote app --uninstall        # or: meetnote watch --uninstall
python3 -m pip uninstall meetnote
```

Your notes stay in `~/MeetNotes`.

## Develop

Bump `version` in `pyproject.toml` whenever you change the code, or pip won't see an update. Run the tests with:

```bash
python3 test_meetnote.py
```
