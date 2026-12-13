"""Live transcription engine (MOSS + streaming Nemotron + offline Murmur final pass), MLX on Apple Silicon.

Shared by the Tk window (live_ui.py) and the SwiftUI app (via engine_server.py).
All MLX work happens on the Engine thread; other threads only set flags / queue commands.
"""
import datetime as dt
import json
import queue
from collections import deque
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SR = 16000
BLOCK = 1600  # 0.1 s
WAIT_S = 1.5  # wait for streaming diarization lookahead before labelling a chunk


def fmt(t):
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


# --------------------------------------------------------------------------- engine
class Engine(threading.Thread):
    """Owns every MLX model; all GPU work happens on this thread."""

    def __init__(self, events, out_root, quantization="bf16"):
        super().__init__(daemon=True)
        self.ev, self.out_root, self.quant = events, Path(out_root), quantization
        self.cmds = queue.Queue()
        self.stop_flag = threading.Event()
        self.pause_flag = threading.Event()
        self.discard_flag = threading.Event()
        self.skip_final_flag = threading.Event()  # End without the final pass (e.g. quitting the app)

    def emit(self, *e):
        self.ev.put(e)

    # -- model loading
    def run(self):
        try:
            import mlx.core as mx
            from mlx_audio.vad import load
            from murmur import Murmur
            from murmur.diarization.nemotron_mlx import MLXNemotronDiarizer as M
            self.mx = mx
            self.emit("status", "Loading MOSS + pyannote…")
            self.model = Murmur.load("moss", backend="mlx", quantization=self.quant)
            self.pyannote = self.model.diarizer
            self.emit("status", "Loading streaming Nemotron…")
            with mx.stream(mx.gpu):
                self.nemo = load(M.MODEL, revision=M.REVISION, strict=True)
                self.nemo.set_streaming_config("low")
            self.emit("status", "Loading turn detection…")
            from chunker import ChunkCutter
            self.cutter = ChunkCutter(30.0, use_turn=True)  # Silero VAD + Smart Turn v3
            self.emit("ready")
            self.emit("status", "Ready")
            while True:
                cmd = self.cmds.get()
                if cmd is None:
                    return
                self.session(**cmd)
        except Exception as e:  # surface in the window
            import traceback
            traceback.print_exc()
            self.emit("error", f"{type(e).__name__}: {e}")

    # -- one recording session
    def session(self, device=None, chunk_s=30.0, simulate=None, final_pass=True, cut_mode="fixed"):
        from murmur.audio import merge_same_speaker
        mx = self.mx
        cutter = None
        if cut_mode == "turns":
            cutter = self.cutter
            cutter.configure(chunk_s); cutter.reset()
        cuts = deque()
        meta = {"created": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "chunk_s": chunk_s,
                "cut_mode": cut_mode, "live": [], "final": None, "discarded": False}
        self.stop_flag.clear(); self.pause_flag.clear(); self.discard_flag.clear(); self.skip_final_flag.clear()
        out = self.out_root / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        live_txt = open(out / "live.txt", "w", buffering=1)
        # Audio goes to disk as it arrives (flushed every few seconds), so a crash or forced quit
        # keeps everything recorded so far.
        wav_f = sf.SoundFile(out / "recording.wav", "w", SR, 1, subtype="PCM_16")
        last_flush = [time.monotonic()]
        meta["incomplete"] = True

        def write_meta(duration):
            meta["duration_s"] = round(duration, 2)
            tmp = out / "session.json.tmp"
            tmp.write_text(json.dumps(meta, indent=1))
            tmp.replace(out / "session.json")  # atomic: never a half-written file

        write_meta(0)
        frames = queue.Queue()

        def on_audio(indata, *_):
            frames.put(indata[:, 0].copy())

        stream = None
        if simulate:
            sim, sim_sr = sf.read(simulate, dtype="float32", always_2d=True)
            if sim_sr != SR:
                self.emit("error", "simulate file must be 16 kHz"); return

            def feeder():
                i = 0
                while i < len(sim) and not self.stop_flag.is_set():
                    if self.pause_flag.is_set():
                        time.sleep(0.05); continue
                    on_audio(sim[i:i + BLOCK]); i += BLOCK; time.sleep(BLOCK / SR)
                self.stop_flag.set()
            threading.Thread(target=feeder, daemon=True).start()
        else:
            stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=device,
                                    blocksize=BLOCK, callback=on_audio)
            stream.start()

        chunk_n, wait_n = int(chunk_s * SR), int(WAIT_S * SR)
        recorded, frags = [], []
        state = {"n": 0, "start": 0, "chunks": 0}
        with mx.stream(mx.gpu):
            st = self.nemo.init_streaming_state()
        self.emit("status", f"Recording → {out}")
        self.emit("started", str(out))

        def decode(a, b):
            """Transcribe samples [a, b) of the session audio (paused time is not recorded)."""
            wav = np.concatenate(recorded)[a:b]
            state["start"] = b
            if len(wav) < SR or np.abs(wav).max() < 1e-3:
                return
            t0, t1 = a / SR, b / SR
            tl = [(max(s, t0) - t0, min(e, t1) - t0, spk)
                  for s, e, spk in merge_same_speaker(sorted(frags), 0.5) if e > t0 and s < t1]
            self.model.diarizer = None  # labels come from the streaming timeline
            t = time.perf_counter()
            tr = self.model.transcribe(wav, sr=SR, timeline=tl or None)
            took = time.perf_counter() - t
            for s in tr.segments:
                self.emit("line", t0 + s.start, s.speaker, s.text)
                live_txt.write(f"[{fmt(t0 + s.start)}] {s.speaker}: {s.text}\n")
                meta["live"].append({"start": round(t0 + s.start, 2), "end": round(t0 + s.end, 2),
                                     "speaker": s.speaker, "text": s.text})
            state["chunks"] += 1
            write_meta(state["n"] / SR)  # live transcript survives a crash too
            if not self.pause_flag.is_set():
                lag = state["n"] / SR - t1
                self.emit("status", f"Recording · chunk {state['chunks']} took {took:.1f}s · {lag:.0f}s behind live")

        def take(f):
            nonlocal st
            recorded.append(f); state["n"] += len(f)
            wav_f.write(f)
            if time.monotonic() - last_flush[0] > 5:
                wav_f.flush(); last_flush[0] = time.monotonic()
            self.emit("level", float(np.sqrt(np.mean(f ** 2))), state["n"] / SR)
            with mx.stream(mx.gpu):
                res, st = self.nemo.feed(f, st)
            frags.extend((x.start, x.end, f"SPEAKER_{x.speaker:02d}") for x in res.segments)
            if cutter is not None:
                with mx.stream(mx.gpu):
                    cuts.extend(cutter.feed(f))

        paused = False
        try:
            while True:
                stopping = self.stop_flag.is_set()
                if self.pause_flag.is_set() and not paused and not stopping:
                    if stream is not None:
                        stream.stop()  # releases the mic while paused
                    while not frames.empty():
                        take(frames.get())
                    if state["n"] - state["start"] > 0:
                        self.emit("status", "Pausing · transcribing the last few seconds…")
                        decode(state["start"], state["n"])
                    if cutter is not None:
                        cuts.clear(); cutter.restart_chunk()
                    paused = True
                    self.emit("paused")
                    self.emit("status", "Paused")
                if paused and not self.pause_flag.is_set():
                    if stream is not None:
                        stream.start()
                    paused = False
                    self.emit("resumed")
                    self.emit("status", "Recording")
                try:
                    f = frames.get(timeout=0.1)
                except queue.Empty:
                    f = None
                    if not stopping:
                        continue
                if f is not None:
                    take(f)
                if cutter is None:
                    while state["n"] - state["start"] >= chunk_n + wait_n:
                        decode(state["start"], state["start"] + chunk_n)
                else:  # cut at pauses / ends of turns, once diarization has caught up
                    while cuts and state["n"] >= cuts[0] + wait_n:
                        c = cuts.popleft()
                        if c > state["start"]:
                            decode(state["start"], c)
                if stopping and frames.empty():
                    break
        finally:
            if stream is not None:
                if not paused:
                    stream.stop()
                stream.close()

        if self.discard_flag.is_set():
            live_txt.close(); wav_f.close()
            meta["discarded"] = True; meta["incomplete"] = False
            write_meta(state["n"] / SR)
            self.emit("status", f"Discarded (audio kept in {out})")
            self.emit("stopped")
            return

        with mx.stream(mx.gpu):
            res, st = self.nemo.feed([], st, final=True)
        frags += [(x.start, x.end, f"SPEAKER_{x.speaker:02d}") for x in res.segments]
        for c in list(cuts):
            if c > state["start"]:
                decode(state["start"], c)
        if state["n"] > state["start"]:
            decode(state["start"], state["n"])
        live_txt.close(); wav_f.close()
        dur = state["n"] / SR
        meta["incomplete"] = False
        write_meta(dur)
        if final_pass and dur > 1 and not self.skip_final_flag.is_set():
            self.emit("status", f"Final pass over {dur / 60:.1f} min…")
            self.model.diarizer = self.pyannote  # Murmur default
            t = time.perf_counter()
            tr = self.model.transcribe(str(out / "recording.wav"))
            (out / "final.txt").write_text(str(tr) + "\n")
            meta["final"] = [{"start": round(x.start, 2), "end": round(x.end, 2), "speaker": x.speaker, "text": x.text}
                             for x in tr.segments]
            write_meta(dur)
            self.emit("final", [(x.start, x.speaker, x.text) for x in tr.segments])
            self.emit("status", f"Done in {time.perf_counter() - t:.0f}s · saved to {out}")
        else:
            self.emit("status", f"Saved to {out}")
        self.emit("stopped")


