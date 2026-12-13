"""Synthetic 4-speaker demo meeting (macOS `say`), 16 kHz mono. No real people or recordings.

Usage: python make_demo_audio.py OUT.wav
"""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
VOICES = {"A": "Samantha", "B": "Daniel", "C": "Karen", "D": "Rishi"}
SCRIPT = [
    ("A", "Okay, let's get started. Today we're finalising the remote control design."),
    ("B", "I put together the survey results. Most people lose their remote at least once a week."),
    ("C", "That's a strong case for a locator beep. How much would it add to the cost?"),
    ("B", "About forty cents per unit, if we reuse the chip from the voice button."),
    ("D", "From the design side, a curved case fits the hand better, but it's harder to pack."),
    ("A", "Let's keep the curved case and look at packaging separately."),
    ("C", "Agreed. What about the battery?"),
    ("D", "Kinetic charging is fun, but it doubles the price. I'd go with a standard rechargeable."),
    ("B", "Sounds good to me. Rechargeable it is."),
    ("A", "Great. Next, the buttons. The survey says people mostly use power, volume and channel."),
    ("C", "Then everything else could go behind a small menu button on the side."),
    ("D", "I can mock up two versions for Thursday."),
    ("A", "Perfect. Thanks everyone, let's wrap up there."),
]


def tts(voice, text, tmp):
    p = Path(tmp) / "x.wav"
    subprocess.run(["say", "-v", voice, "-r", "185", "-o", str(p), "--data-format=LEF32@16000", text], check=True)
    x, sr = sf.read(p, dtype="float32")
    e = np.convolve(np.abs(x), np.ones(160) / 160, mode="same")
    idx = np.flatnonzero(e > 0.01)
    return x[idx[0]:idx[-1] + 1] if len(idx) else x


def main(out):
    rnd = random.Random(1)
    parts = [np.zeros(SR // 2, np.float32)]
    with tempfile.TemporaryDirectory() as tmp:
        for spk, line in SCRIPT:
            parts.append(tts(VOICES[spk], line, tmp))
            parts.append(np.zeros(int(rnd.uniform(0.35, 0.8) * SR), np.float32))
    wav = np.concatenate(parts) * 0.9
    sf.write(out, wav, SR)
    print(f"{out}: {len(wav) / SR:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1])
