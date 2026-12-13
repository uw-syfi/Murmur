"""Headless engine for the SwiftUI app: JSON lines on stdin (commands) and stdout (events).

No network: the app launches this as a child process and talks over pipes.

Commands: {"cmd": "devices"} | {"cmd": "start", "device": int|null, "chunk_s": 30, "final_pass": true}
          {"cmd": "pause"} | {"cmd": "resume"} | {"cmd": "end"} | {"cmd": "restart"} | {"cmd": "quit"}
Events:   {"type": "status"|"ready"|"started"|"level"|"line"|"paused"|"resumed"|"final"|"stopped"|"error"|"devices", ...}
"""
import json
import os
import queue
import sys
import threading
from pathlib import Path

# Keep stdout exclusively for events: anything libraries print goes to stderr (the app's log).
_events = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sounddevice as sd  # noqa: E402

from engine import Engine  # noqa: E402

_lock = threading.Lock()


def send(obj):
    with _lock:
        _events.write(json.dumps(obj) + "\n")


def to_json(e):
    kind, args = e[0], e[1:]
    if kind == "status":
        return {"type": "status", "text": args[0]}
    if kind == "error":
        return {"type": "error", "text": args[0]}
    if kind == "started":
        return {"type": "started", "dir": args[0]}
    if kind == "level":
        return {"type": "level", "rms": args[0], "t": args[1]}
    if kind == "line":
        return {"type": "line", "start": args[0], "speaker": args[1], "text": args[2]}
    if kind == "final":
        return {"type": "final", "segments": [{"start": a, "speaker": s, "text": t} for a, s, t in args[0]]}
    return {"type": kind}


def devices():
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append({"id": i, "name": d["name"]})
    default = sd.default.device[0] if sd.default.device else None
    return {"type": "devices", "devices": out, "default": default}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default=str(Path.home() / "Documents" / "Murmur"))
    args = ap.parse_args()
    ev = queue.Queue()
    eng = Engine(ev, Path(args.sessions))
    eng.start()

    def pump():
        while True:
            send(to_json(ev.get()))
    threading.Thread(target=pump, daemon=True).start()

    send(devices())
    for line in sys.stdin:
        try:
            c = json.loads(line)
        except json.JSONDecodeError:
            continue
        cmd = c.get("cmd")
        if cmd == "devices":
            send(devices())
        elif cmd == "start":
            eng.cmds.put(dict(device=c.get("device"), chunk_s=float(c.get("chunk_s", 30)),
                              simulate=c.get("simulate"), final_pass=bool(c.get("final_pass", True)),
                              cut_mode=c.get("cut_mode", "fixed")))
        elif cmd == "pause":
            eng.pause_flag.set()
        elif cmd == "resume":
            eng.pause_flag.clear()
        elif cmd == "end":
            if c.get("skip_final"):
                eng.skip_final_flag.set()
            eng.pause_flag.clear(); eng.stop_flag.set()
        elif cmd == "restart":
            eng.discard_flag.set(); eng.pause_flag.clear(); eng.stop_flag.set()
        elif cmd == "quit":
            break
    eng.stop_flag.set()
    eng.cmds.put(None)
    os._exit(0)  # don't wait on MLX/daemon threads


if __name__ == "__main__":
    main()
