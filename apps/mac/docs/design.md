# Murmur Live: design

Status: prototype, working on Apple Silicon (M3 Pro, 36 GB) · December 2026

## 1. Goal

Murmur transcribes a finished recording: long-context ASR over ~5-minute chunks, with drafts from
hierarchical chunking. This project adds a **live mode** for meetings in progress, plus a Mac app that
installs once, with optional updates from GitHub.

Requirements:

- **Live text with stable speakers.** Text appears within about one chunk of being spoken, and a
  speaker keeps the same label for the whole session.
- **Same final quality as offline Murmur.** After the session, the user gets the normal offline transcript.
- **Local only.** Audio, transcripts and models stay on the Mac. There's no network listener;
  the only network access is installing and updating.
- **Easy install.** One command, no Xcode project, no App Store, and no separate Python setup for the user.

Non-goals (for now): real-time captions at under 1 s latency, iOS, more than 8 speakers in the live view,
and cloud sync.

## 2. What it looks like

**Live session.** Text appears per chunk with session-wide speaker labels, which you can rename by clicking them.
The red bar is the input level. The status line shows chunk decode time and lag.

![Live recording](images/live-recording.png)

**History.** Every session is saved. Final-pass text shows by default, with title and speaker names editable.

![Saved session in History](images/history-session.png)

**Settings.** The default is Murmur's setup. Other options are grouped under *Experimental*, and an orange tag
appears next to Record when any of them is in use.

<img src="images/settings.png" width="420" alt="Settings popover">

<sub>Rendered from the app's SwiftUI views with sample data. The sidebar is omitted.</sub>

## 3. Architecture

```
                         ┌──────────────── Murmur.app (SwiftUI) ────────────────┐
                         │ Record / Pause / End / Restart · Live|Final · History │
                         └───────────────▲──────────────────────┬───────────────┘
                              JSON events │ stdout     stdin     │ JSON commands
                         ┌───────────────┴──────────────────────▼───────────────┐
                         │ engine_server.py → Engine thread (owns every MLX model)│
 mic / BlackHole ──0.1 s─►  ┌─ streaming Nemotron (Sortformer, "low" preset) ──┐  │
                         │  │   session-wide speaker timeline, ~1 s lookahead  │  │
                         │  ├─ chunk cutter: Silero VAD + Smart Turn v3 ───────┤  │
                         │  │   cut points at ends of turns (or fixed length)  │  │
                         │  └─ MOSS (Murmur MLX): transcribe(chunk,            │  │
                         │        timeline = Nemotron labels clipped to chunk)─┘  │
                         │  End → offline Murmur: 330 s chunks + pyannote         │
                         └───────────────────────────────────────────────────────┘
```

### 3.1 Live path

1. Audio arrives in 0.1 s blocks at 16 kHz mono (`sounddevice`).
2. Each block is fed to **streaming Nemotron** (`mlx-audio` `feed()`), which keeps a speaker cache.
   Its fragments are kept as one timeline in session time.
3. The **chunk cutter** decides where each chunk ends:
   - `fixed` (Murmur default): cut every T = 30 s.
   - `turns` (experimental): never before 0.5·T. After that, cut in a pause ≥ 0.3 s if Smart Turn predicts
     the turn is complete, or in any pause ≥ 0.8 s. After T, cut in any pause ≥ 0.2 s. At 1.5·T,
     force a cut at the least speech-like frame of the last 5 s. Each cut goes in the middle of the pause.
4. Once audio has reached `cut + 1.5 s`, so Nemotron's lookahead has caught up, the chunk is passed to
   `Murmur.transcribe(chunk, timeline=…)` along with Nemotron's segments clipped to the chunk.
   Murmur's `stitch` maps MOSS's speaker turns within the chunk onto the timeline speakers.
   Labels are therefore session-wide, even though MOSS never sees other chunks.
5. **Pause** transcribes whatever has been recorded since the last cut, stops the input stream so the
   mic is released, and restarts the cutter. Paused time isn't part of the recording or the timestamps.

### 3.2 Final pass

On **End**, the whole recording is transcribed by unmodified offline Murmur: 330 s chunks, the
pyannote MLX diarizer and Murmur's own stitching. This is the reference-quality output.

### 3.3 Process model

- **One Python process, one engine thread.** MLX streams are tied to the thread that created the
  model, so model loading, Nemotron, the cutter, MOSS and the final pass all run on the Engine thread.
  Other threads only move audio or set flags (pause, stop, discard).
- **The app talks to the engine over pipes, not sockets.** `engine_server.py` reads JSON commands on
  stdin and writes JSON events to its original stdout. Library prints are redirected to stderr, which
  goes to `app.log`.
- **The SwiftUI app is a thin client:** state, transcript rendering, history, copy/save and the update flow.

### 3.4 Storage

`~/Documents/Murmur/<yyyyMMdd-HHmmss>/` holds `recording.wav`, `live.txt`, `final.txt` and
`session.json`. `session.json` records the creation time, chunk settings, live and final segments,
duration and a discarded flag. History reads `session.json`, and falls back to parsing the text files
for older sessions.

## 4. Evaluation

AMI-IHM full-corpus-ASR test split (16 meetings, 9.1 h; references from Murmur's `build_ami_sessions.py`). MOSS BF16 on MLX, M3 Pro. Scoring is
`murmur.metrics.evaluate`: tcpWER with a 5 s collar, and DER with a 0.25 s collar, overlap scored.
For the live systems, each chunk is labelled using only the diarization output available at
`cut + 1.5 s`, which simulates a real session (causal).

### 4.1 Diarizers alone

| Diarizer | DER (mean) | RTF |
|---|---|---|
| pyannote offline (Murmur default) | **13.0%** | 0.032 |
| Nemotron offline | 18.8% | 0.003 |
| Nemotron streaming, `low` | 19.0% | 0.070 (feed p95 31 ms per 0.1 s) |

Streaming costs Nemotron nothing. The gap between pyannote and Nemotron is the biggest error source left in the live path.

### 4.2 Full transcripts (AMI-IHM test, 16 meetings)

| System | WER | cpWER | **tcpWER** | DER | RTF |
|---|---|---|---|---|---|
| Offline Murmur + pyannote (final pass) | 17.4 | 16.8 | **17.3** | 18.2 | 0.21 |
| Live, fixed 30 s, streaming Nemotron | 18.5 | 17.7 | **18.3** | 18.9 | 0.17 |
| Live, VAD + Smart Turn, streaming Nemotron | 18.8 | 17.6 | **18.3** | 19.4 | 0.18 |

The final-pass tcpWER (17.3) matches the paper's Murmur + MOSS AMI-IHM result, now on MLX on an M3 Pro
instead of vLLM on an H100.

Per-meeting tcpWER (final / live fixed / live turns):

| Meeting | Final | Fixed | Turns | Meeting | Final | Fixed | Turns |
|---|---|---|---|---|---|---|---|
| EN2002a | 27.5 | 29.3 | 27.2 | IS1009a | 19.2 | 28.1 | 27.5 |
| EN2002b | 29.2 | 25.3 | 24.9 | IS1009b | 12.0 | 17.5 | 17.1 |
| EN2002c | 20.7 | 20.5 | 20.7 | IS1009c | 13.1 | 13.6 | 14.9 |
| EN2002d | 26.7 | 27.2 | 25.3 | IS1009d | 18.0 | 17.0 | 15.8 |
| ES2004a | 11.3 | 13.4 | 13.9 | TS3003a | 20.7 | 17.8 | 17.9 |
| ES2004b | 13.8 | 12.3 | 14.0 | TS3003b | 11.4 | 11.8 | 12.4 |
| ES2004c | 10.5 | 13.1 | 11.7 | TS3003c | 13.4 | 12.9 | 12.5 |
| ES2004d | 13.6 | 16.4 | 18.3 | TS3003d | 15.7 | 16.8 | 17.9 |

Ablations on ES2004a and IS1009a (2 meetings):

| System | Mean tcpWER |
|---|---|
| Offline Murmur + Nemotron | 18.9 |
| Offline Murmur + streaming Nemotron | 18.7 |
| Live, VAD-only cuts | 21.9 |
| Live, 30 s, pyannote per chunk (labels reset) | 110.8 |

Findings:

- **On the full test set, live is 1.0 tcpWER point behind the final pass** (18.3 vs 17.3). Each wins on 8 of the 16
  meetings. The final pass's lead comes from a few meetings (IS1009a/b, ES2004c/d), by 3–9 points each.
- **Words are nearly the same quality; the differences are about speakers.** Mean WER is within 0.8 points.
- **Pyannote is the better diarizer on average (13.0% vs 19.0% DER), but its speaker count is less reliable.** It
  found the wrong number of speakers on 5 of 16 meetings: 2 of 4 on TS3003a, and 5 of 4 on four others. When it
  undercounts, the final pass merges people (TS3003a final DER 23.0 vs 18.9 live). Possible mitigation: pass
  the live speaker count as `min_speakers`.
- **Streaming costs Nemotron nothing.**
- **Session-wide speaker IDs are essential.** With per-chunk diarization, labels reset and tcpWER goes past 100.
- **Turn-aware cutting ties with fixed cuts** (18.3 vs 18.3). It's offered as an experimental option, since
  it doesn't split sentences, while the default stays Murmur's fixed 30 s. The current thresholds make short chunks (mean 14–20 s instead of 30 s), so tuning is still open.
- **Live compute:** about 0.09 RTF on a cool machine. The final pass measured 0.12 RTF on short meetings and
  0.24 on the 36–39 min meetings late in a long run, which is probably thermal throttling and needs re-measuring.

## 5. Install and update

- `install.sh`: installs uv, creates the venv in `~/Library/Application Support/Murmur` and installs Murmur from
  this checkout (`murmur-asr[mlx-live]`), installs the engine, pre-downloads the models (about 2 GB), and builds the app with
  SwiftPM (Command Line Tools only) into `~/Applications/Murmur.app` with an ad-hoc signature.
- `--update`: `git pull --ff-only` on the checkout, then reinstalls. It prints the previous commit so you can go back.
- In-app **Check for Updates…** runs the installed copy of `install.sh --update --backend-only`, then
  restarts the engine.
- The app is built on the user's own machine, so there's no Gatekeeper quarantine and no notarization.

## 6. Privacy and security

- No listening sockets: the app and engine communicate only over the child process's stdin/stdout.
- Audio is captured only while recording. Pause and End stop the input stream, so the macOS mic
  indicator turns off.
- The microphone permission prompt comes from `NSMicrophoneUsageDescription` in the app's Info.plist.
- Network access is limited to the installer and updater (GitHub, PyPI, Hugging Face).

## 7. Limitations and next steps

1. **Online pyannote-quality diarization**, the biggest remaining gain in the live view. Planned approach:
   diart-style incremental clustering on Murmur's MLX pyannote segmentation and WeSpeaker embeddings
   (rolling 10 s windows at a 0.5 s step), compared against streaming Nemotron with the same harness.
2. **Cutter tuning:** raise `min_s` toward about 0.8·T so mean chunk length is close to T, then re-evaluate on all 16 AMI meetings and both mic setups.
3. **Boundary context:** carry the last few seconds of the previous chunk as an audio prefix, or overlap chunks
   and de-duplicate, to recover boundary words.
4. **Live and final speaker mapping:** map final-pass speakers to the labels the user saw live, so names stay consistent.
5. **Speaker naming:** let users rename "Speaker 1" in the UI and save it in `session.json`.
6. **Evaluation scope:** AMI-IHM complete (16 meetings). Next: AMI-SDM, AliMeeting and AISHELL-4. Mandarin
   matters because a real Mandarin and English session showed about 3 times more dropped content live than English did.
7. **Live transcript as drafts:** with VibeVoice-ASR as the final-pass model, use the live transcript in place of
   Whisper drafts, and compare acceptance.

## Appendix: files

| Path | Role |
|---|---|
| `engine/engine.py` | Engine thread: capture, Nemotron streaming, cutter, live decode, final pass, session files |
| `engine/engine_server.py` | stdin/stdout JSON bridge for the app |
| `engine/chunker.py` | Experimental cut policy: Silero VAD + Smart Turn v3 |
| `MurmurApp/` | SwiftUI app: `EngineClient` (engine process + state), `History` (sessions, edits, speaker mapping), `Settings` (default vs experimental), one file per screen (`RootView`, `SessionView`, `ProcessingView`, `HistoryDetail`) and shared `Components` |
| `install.sh` | Install and update |
