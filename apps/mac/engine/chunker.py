"""Causal chunk cutter for live transcription: Silero VAD + Smart Turn v3 (both MLX, via mlx-audio).

Feed audio in any block size; get back cut points (sample indices) as soon as they are decided.
Call only from the thread that owns the MLX models.

Policy for a target T (default 30 s):
  - never cut before min_s (0.5 T)
  - after min_s: cut in a pause >= turn_pause_s if Smart Turn says the turn is complete,
                 or in any pause >= long_pause_s
  - after T:     cut in any pause >= short_pause_s
  - at max_s (1.5 T): forced cut at the least speech-like frame of the last 5 s
Cut position = middle of the pause.
"""
import mlx.core as mx
import numpy as np

SR = 16000
FRAME = 512  # Silero frame at 16 kHz (32 ms)


class ChunkCutter:
    def __init__(self, target_s=30.0, use_turn=True, vad_threshold=0.5, turn_threshold=0.5,
                 short_pause_s=0.2, turn_pause_s=0.3, long_pause_s=0.8):
        from mlx_audio.vad import load
        with mx.stream(mx.gpu):
            self.vad = load("mlx-community/silero-vad")
            self.turn = load("mlx-community/smart-turn-v3") if use_turn else None
        self.configure(target_s)
        self.vth, self.tth = vad_threshold, turn_threshold
        self.short, self.turn_pause, self.long = short_pause_s, turn_pause_s, long_pause_s
        self.reset()

    def configure(self, target_s):
        self.T, self.min_s, self.max_s = target_s, 0.5 * target_s, 1.5 * target_s

    def restart_chunk(self):
        """Start a new chunk at the current position (e.g. after an external cut such as pause)."""
        self.start = self.n
        self.probs, self.pause_frames, self.turn_checked, self.turn_done = [], 0, False, False

    def reset(self):
        self.state = None
        self.pending = np.zeros(0, np.float32)
        self.audio = []          # all audio (for Smart Turn context)
        self.n = 0               # samples consumed by VAD
        self.start = 0           # current chunk start (samples)
        self.probs = []          # speech prob per frame in current chunk
        self.pause_frames = 0    # current silence run length
        self.turn_checked = False
        self.turn_done = False
        self.stats = {"turn": 0, "long": 0, "after_T": 0, "forced": 0, "turn_calls": 0}

    def _turn_complete(self):
        if self.turn is None:
            return False
        self.stats["turn_calls"] += 1
        tail = np.concatenate(self.audio)[-8 * SR:] if self.audio else np.zeros(0, np.float32)
        with mx.stream(mx.gpu):
            out = self.turn.predict_endpoint(tail, sample_rate=SR, threshold=self.tth)
        return out.prediction == 1

    def feed(self, block):
        """Returns a list of cut points (absolute sample index) decided by this block."""
        block = np.asarray(block, np.float32)
        self.audio.append(block)
        if sum(len(a) for a in self.audio) > 10 * SR:  # keep ~10 s of context
            keep = np.concatenate(self.audio)[-10 * SR:]
            self.audio = [keep]
        self.pending = np.concatenate([self.pending, block])
        cuts = []
        while len(self.pending) >= FRAME:
            frame, self.pending = self.pending[:FRAME], self.pending[FRAME:]
            with mx.stream(mx.gpu):
                p, self.state = self.vad.feed(frame, self.state, sample_rate=SR)
                p = float(np.array(p).reshape(-1)[0])
            self.n += FRAME
            self.probs.append(p)
            if p < self.vth:
                self.pause_frames += 1
            else:
                self.pause_frames, self.turn_checked, self.turn_done = 0, False, False
            cut = self._decide()
            if cut is not None:
                cuts.append(cut)
                kept = (self.n - cut) // FRAME
                self.probs = self.probs[len(self.probs) - kept:] if kept else []
                self.start = cut
        return cuts

    def _decide(self):
        length = (self.n - self.start) / SR
        pause = self.pause_frames * FRAME / SR
        mid = self.n - self.pause_frames * FRAME // 2  # middle of the current pause
        if length >= self.min_s and self.pause_frames:
            if pause >= self.turn_pause and not self.turn_checked:
                self.turn_checked = True
                self.turn_done = self._turn_complete()
            if self.turn_done and pause >= self.turn_pause:
                self.stats["turn"] += 1; return self._reset_pause(mid)
            if pause >= self.long:
                self.stats["long"] += 1; return self._reset_pause(mid)
            if length >= self.T and pause >= self.short:
                self.stats["after_T"] += 1; return self._reset_pause(mid)
        if length >= self.max_s:
            look = min(len(self.probs), int(5 * SR / FRAME))
            i = int(np.argmin(self.probs[-look:]))
            self.stats["forced"] += 1
            return self._reset_pause(self.n - (look - i) * FRAME)
        return None

    def _reset_pause(self, cut):
        self.pause_frames, self.turn_checked, self.turn_done = 0, False, False
        return int(cut)

    def flush(self):
        return [self.n] if self.n > self.start else []
