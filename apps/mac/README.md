# Murmur for Mac: live meeting transcription

Live meeting transcription that runs entirely on your Mac. Text appears while people talk, with
speakers labelled. When you end a session, the whole recording is transcribed again for a more
accurate final copy.

The live mode and Mac app are built on Murmur's MLX backend. MOSS-Transcribe-Diarize does the
transcription, streaming Nemotron tracks speakers live, and the final pass is Murmur's normal offline
pipeline. See [docs/design.md](docs/design.md) for the design and the AMI evaluation.

## Requirements

- A Mac with Apple Silicon (M1 or newer), macOS 14+
- About 6 GB of free disk space (models plus the Python environment)
- Apple's command line tools. If you don't have them, run `xcode-select --install`

## Install (once)

```bash
git clone https://github.com/uw-syfi/Murmur.git
Murmur/apps/mac/install.sh
```

The first install takes about 5–10 minutes, mostly downloading. The installer:

1. installs `uv` if it's missing
2. creates a Python 3.12 environment in `~/Library/Application Support/Murmur` and installs Murmur from this
   checkout (`murmur-asr[mlx-live]`) plus the MOSS MLX runtime
3. downloads the models (about 2 GB)
4. builds **Murmur.app** into `~/Applications`, using only the Command Line Tools (no Xcode project)

Then open **Murmur** from Spotlight. The app is built on your Mac, so Gatekeeper's "unidentified developer"
warning doesn't apply.

## Use

1. Pick an input and press **Record**. The default settings are Murmur's: live text every 30 s, then a final
   pass over the whole recording when you end. The ⚙︎ menu has **Experimental** options (chunk length, cutting
   at speaker turns, turning off the final pass). An orange *Experimental* tag shows when you're using them.
   The first time, allow microphone access.
2. **Pause** / **Continue** at any time. Paused time isn't recorded.
3. Press **End**. Murmur re-checks the whole recording, and the transcript you were reading updates in place
   to the final version. You can keep working while it runs, since the session is already saved in History.
4. Click a speaker's name to rename them. Use **Copy** or **Save…** to export.

Past sessions are listed under **History** in the sidebar. Every session is saved in `~/Documents/Murmur/<date-time>/`: `live.txt`, `final.txt` and `recording.wav`.

### Recording the other people in a call

A Mac's microphone input only hears you. To capture the other people in a Zoom, Meet or Chime
call, install [BlackHole](https://github.com/ExistentialAudio/BlackHole) (`brew install blackhole-2ch`):

1. In **Audio MIDI Setup**, create a **Multi-Output Device** with your speakers and BlackHole,
   and select it as the call app's speaker.
2. Create an **Aggregate Device** with your microphone and BlackHole.
3. In Murmur, choose the Aggregate Device as the input.

Zoom Audio Device isn't what you want here: it only carries audio while you share your screen
with sound.

## Updating

- **Murmur → Check for Updates…** in the menu bar pulls the latest Murmur into the checkout you installed
  from (`git pull --ff-only`) and reinstalls the engine. It prints the previous commit if you want to go back.
- To update everything, including the app window, run `apps/mac/install.sh --update`.

## Privacy

- Audio and transcripts never leave your Mac.
- The only network access is downloading code and models during install and update.
- The app talks to its engine through local pipes and doesn't open any network port.
- Ask everyone's permission before you record a meeting.

## How it works

```
mic ─► streaming Nemotron (keeps track of who's speaking)
    └► every 30 s: MOSS transcribes the chunk, using those speaker labels ─► Live tab
End ─► offline Murmur over the whole recording (5.5-min chunks, pyannote speakers) ─► Final tab
```

On two AMI meeting recordings, the live view scored about 21% tcpWER and the final pass about 15%
(lower is better).

## Files

| Path | What |
|---|---|
| `install.sh` | Setup and update |
| `engine/engine.py` | Recording, live chunking, final pass (Python, MLX) |
| `engine/engine_server.py` | Engine process the app launches (JSON over stdin/stdout) |
| `engine/chunker.py` | Experimental: cut at speaker turns (Silero VAD + Smart Turn v3) |
| `MurmurApp/` | SwiftUI app (Swift package) |
| `docs/design.md` | Design and evaluation |
| `docs/demo/` | Scripts that render the demo video from a recorded engine run |

## Uninstall

```bash
rm -rf ~/Applications/Murmur.app ~/"Library/Application Support/Murmur"
```

Your transcripts in `~/Documents/Murmur` are kept.
