"""Run the real engine on a WAV (in real time) and log every event with its time since Record.

Usage: python record_events.py AUDIO.wav EVENTS.jsonl SESSIONS_DIR
The resulting log is replayed into the app's views by render_demo.swift to make the demo video.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.home() / "Library/Application Support/Murmur"


def main(audio, out, sessions):
    p = subprocess.Popen([str(ROOT / ".venv/bin/python"), "-u", str(ROOT / "engine/engine_server.py"),
                          "--sessions", sessions],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in p.stdout:  # wait until models are loaded
        if json.loads(line).get("type") == "ready":
            break
    t0 = time.monotonic()
    p.stdin.write(json.dumps({"cmd": "start", "chunk_s": 30, "final_pass": True, "cut_mode": "fixed",
                              "simulate": audio}) + "\n")
    p.stdin.flush()
    with open(out, "w") as f:
        for line in p.stdout:
            e = json.loads(line)
            e["t"] = round(time.monotonic() - t0, 3) if e.get("type") != "level" else e["t"]
            e["wall"] = round(time.monotonic() - t0, 3)
            f.write(json.dumps(e) + "\n")
            if e["type"] == "stopped":
                break
    p.stdin.write('{"cmd": "quit"}\n'); p.stdin.flush()
    p.wait(timeout=30)
    print("events written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
