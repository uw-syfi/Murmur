"""Benchmark one model x dataset x system.

Systems (as in the paper):
  single   whole recording in one request, the model's own speaker labels; a recording over
           the model's limit (max_audio_s) is split into the fewest pieces that fit. Plain-text
           models (Voxtral) get speakers and times from diarization and the short-window ASR.
  chunked  330 s target chunks, greedy decoding, diarization-linked speakers
  murmur   Murmur: target chunks + draft windows for VibeVoice-ASR, target chunks only for
           MOSS-Transcribe-Diarize (--draft-windows on|off overrides)
  ngram    target chunks + vLLM's built-in n-gram (prompt-lookup) speculative decoding

Modes:
  latency     recordings one at a time, each recording's chunks in parallel; reports
              end-to-end latency per recording, including diarization
  throughput  all chunks of the dataset through one pool of --batch-size requests;
              reports decoding time for the whole dataset

Backends (--backend): vllm (default; starts or connects to a vLLM server), mlx (Apple Silicon,
in-process), llama.cpp (GGUF on a managed or running llama-server). The same datasets, systems,
modes and metrics apply to all three; summary.json records the hardware the run used.

Examples:
  # start a server here (needs the model's vLLM on PATH or --vllm-bin)
  python benchmarks/run.py --model vibevoice --dataset ami_ihm --system murmur --mode latency
  # or use a running one (`murmur serve vibevoice --draft-dir /tmp/murmur_drafts`)
  python benchmarks/run.py --model vibevoice --dataset ami_ihm --system murmur \\
      --url http://localhost:8000 --draft-dir /tmp/murmur_drafts
  # local inference on a Mac
  python benchmarks/run.py --model moss --backend mlx --dataset ami_ihm --system murmur --mode latency
  python benchmarks/run.py --model vibevoice --backend mlx --quantization int4 --dataset ami_ihm --system chunked
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import meeting_data as D  # noqa: E402
from murmur import Murmur  # noqa: E402
from murmur.audio import load_audio  # noqa: E402
from murmur.metrics import evaluate  # noqa: E402
from murmur.models import get_model  # noqa: E402

log = logging.getLogger("bench")
METRICS = ("wer", "cer", "cpwer", "tcpwer", "der")


def _mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(v) / len(v) if v else float("nan")


BACKENDS = ("vllm", "mlx", "llama.cpp")


def check_args(a) -> None:
    """Refuse option combinations the selected backend cannot honor."""
    def no(flag, why):
        raise SystemExit(f"run.py: {flag} {why}")
    if a.backend == "llama-cpp":
        a.backend = "llama.cpp"
    if a.backend != "vllm":
        if a.system == "ngram":
            no("--system ngram", "uses vLLM's n-gram proposer; it needs --backend vllm")
        if a.vllm_bin or a.gpu is not None:
            no("--vllm-bin/--gpu", "apply to --backend vllm only")
    if a.quantization and a.backend != "mlx":
        no("--quantization", "selects MLX weights; for llama.cpp pass a quantized GGUF with --checkpoint")
    if a.megakernels and a.backend != "mlx":
        no("--megakernels", "needs --backend mlx")
    if a.cpu_only and a.backend != "llama.cpp":
        no("--cpu-only", "needs --backend llama.cpp")
    if (a.mmproj or a.llama_bin) and a.backend != "llama.cpp":
        no("--mmproj/--llama-bin", "need --backend llama.cpp")


def default_output(a) -> Path:
    """results/<model>/<dataset>/<system>_bs<N>_<mode>[_<diarizer>][_<backend>[_<quantization>]]"""
    name = f"{a.system}_bs{a.batch_size}_{a.mode}" + (f"_{a.diarizer}" if a.diarizer != "pyannote" else "")
    if a.backend != "vllm":
        name += "_" + a.backend.replace(".", "") + (f"_{a.quantization}" if a.quantization else "")
        name += "_cpu" if a.cpu_only else ""
    return HERE.parent / "results" / a.model / a.dataset / name


def backend_kwargs(a) -> dict:
    """Murmur.load arguments that select and configure the backend."""
    kw = {"backend": a.backend}
    if a.checkpoint:
        kw["checkpoint"] = a.checkpoint
    if a.backend == "vllm":
        kw.update(gpu=a.gpu, vllm_bin=a.vllm_bin)
    elif a.backend == "mlx":
        kw.update(quantization=a.quantization, megakernels=a.megakernels)
    else:
        kw.update(cpu_only=a.cpu_only, mmproj=a.mmproj, llama_bin=a.llama_bin)
    return kw


def _sh(*cmd) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True).stdout.strip() or None
    except Exception:
        return None


def hardware_info(backend: str) -> dict:
    """Where the run happened: machine, accelerator, memory and package versions."""
    info = {"backend": backend, "platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version()}
    if sys.platform == "darwin":
        info["chip"] = _sh("sysctl", "-n", "machdep.cpu.brand_string")
        mem = _sh("sysctl", "-n", "hw.memsize")
        info["memory_gb"] = round(int(mem) / 2**30, 1) if mem and mem.isdigit() else None
    else:
        info["cpu"] = _sh("sh", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")
        try:
            info["memory_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        except (ValueError, OSError, AttributeError):
            info["memory_gb"] = None
    if backend != "mlx":
        gpus = _sh("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
        info["gpus"] = gpus.splitlines() if gpus else []
    versions = {}
    for pkg in ("murmur-asr", "mlx", "mlx-audio", "vllm", "torch", "transformers"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    info["versions"] = versions
    return info


def _mlx_peak_memory(reset: bool = False) -> float | None:
    """Peak MLX device memory in GB (None without MLX)."""
    try:
        import mlx.core as mx
    except ImportError:
        return None
    get = getattr(mx, "get_peak_memory", None) or getattr(mx.metal, "get_peak_memory", None)
    clear = getattr(mx, "reset_peak_memory", None) or getattr(mx.metal, "reset_peak_memory", None)
    if reset and clear:
        clear()
        return None
    return round(get() / 2**30, 2) if get else None


def diarization_cache(m: Murmur, recs, path: Path) -> list:
    """Diarization timelines for throughput mode, cached on disk (diarization is not timed there)."""
    cache = json.loads(path.read_text()) if path.exists() else {}
    for r in recs:
        if r["id"] not in cache:
            log.info("diarizing %s", r["id"])
            cache[r["id"]] = [list(t) for t in m.diarizer(load_audio(r["wav"]))]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache))
    return [cache[r["id"]] for r in recs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["vibevoice", "moss", "voxtral", "voxtral-small"])
    ap.add_argument("--dataset", required=True, choices=list(D.DATASETS))
    ap.add_argument("--system", required=True, choices=["single", "chunked", "murmur", "ngram"])
    ap.add_argument("--mode", default="latency", choices=["latency", "throughput"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chunk-s", type=float, default=330.0)
    ap.add_argument("--draft-windows", choices=["auto", "on", "off"], default="auto",
                    help="with --system murmur; auto = the model's default")
    ap.add_argument("--meetings", nargs="+", default=None)
    ap.add_argument("--url", default=None, help="running server for this --system; default: start one")
    ap.add_argument("--draft-dir", default=None, help="with --url and --system murmur: the server's draft dir")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--vllm-bin", default=None)
    ap.add_argument("--diarizer", choices=["pyannote", "nemotron"], default="pyannote")
    ap.add_argument("--backend", choices=[*BACKENDS, "llama-cpp"], default="vllm")
    ap.add_argument("--checkpoint", default=None, help="MLX model directory/Hub ID, or a llama.cpp GGUF")
    ap.add_argument("--quantization", default=None, help="MLX weights: bf16, int8, int4, ...")
    ap.add_argument("--megakernels", action="store_true", help="MLX: fused Metal kernels where supported")
    ap.add_argument("--cpu-only", action="store_true", help="llama.cpp: run on CPU")
    ap.add_argument("--mmproj", default=None, help="llama.cpp: audio projector for a local GGUF")
    ap.add_argument("--llama-bin", default=None, help="llama.cpp: llama-server executable")
    ap.add_argument("--output", default=None,
                    help="default: results/<model>/<dataset>/<system>_bs<N>_<mode>[_<backend>...]")
    a = ap.parse_args()
    check_args(a)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("urllib3", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    out = Path(a.output) if a.output else default_output(a)
    out.mkdir(parents=True, exist_ok=True)
    recs = D.load(a.dataset, a.meetings)
    lang = recs[0]["language"]
    single = a.system == "single"
    client_cls = get_model(a.model)
    # single pass over a recording longer than the model's limit: the fewest pieces that fit
    split = ([r["id"] for r in recs if r["duration_s"] > client_cls.max_audio_s]
             if single and client_cls.max_audio_s else [])
    draft_windows = (None if a.draft_windows == "auto" else a.draft_windows == "on") if a.system == "murmur" else False
    m = Murmur.load(a.model, url=a.url, draft_dir=a.draft_dir, batch_size=1 if single and a.mode == "latency" else a.batch_size,
                    chunk_s=a.chunk_s, language=lang,
                    draft_windows=draft_windows, speculative="ngram" if a.system == "ngram" else None,
                    diarize=not single or not client_cls.diarizes or bool(split), diarizer=a.diarizer,
                    single_pass_server=single,
                    keep_failed_output=False, **backend_kwargs(a))
    try:
        # warm-up, not timed
        clip = load_audio(recs[0]["wav"])[: 16_000 * 60]
        m.transcribe(clip, sr=16_000, single_pass=True)
        if m.diarizer is not None:
            m.diarizer(clip)
        if m.drafter is not None:
            m.drafter(clip.numpy())

        _mlx_peak_memory(reset=True)
        rows = []
        if a.mode == "latency":
            for r in recs:
                t0 = time.perf_counter()
                tr = m.transcribe(r["wav"], single_pass=single)
                rows.append((r, tr, time.perf_counter() - t0))
                log.info("%s: %.1f s, %d chunks", r["id"], rows[-1][2], tr.stats["n_chunks"])
            wall = sum(x[2] for x in rows)
        else:
            cache = f"{a.dataset}.json" if a.diarizer == "pyannote" else f"{a.dataset}_{a.diarizer}.json"
            tls = None if single else diarization_cache(m, recs, HERE.parent / "results" / "diarization" / cache)
            t0 = time.perf_counter()
            trs = m.transcribe_batch([r["wav"] for r in recs], single_pass=single, timelines=tls)
            wall = time.perf_counter() - t0
            rows = [(r, tr, None) for r, tr in zip(recs, trs)]

        res = []
        for r, tr, lat in rows:
            sc = evaluate(tr, r["ref_segments"], r["ref_rttm"], meeting_id=r["id"], cjk=r["cjk"])
            res.append({"id": r["id"], "duration_s": tr.duration_s, "latency_s": lat,
                        "n_chunks": tr.stats["n_chunks"], "chunks_failed": tr.stats["chunks_failed"],
                        "stages_s": tr.stats["stages_s"], **sc})
        with open(out / "results.jsonl", "w") as f:
            for x in res:
                f.write(json.dumps(x) + "\n")
        with open(out / "transcripts.jsonl", "w") as f:
            for r, tr, _ in rows:
                f.write(json.dumps({"id": r["id"], **tr.to_dict()}, ensure_ascii=False) + "\n")
        decode_s = rows[0][1].stats["stages_s"].get("decoding") if a.mode == "throughput" else None
        summ = {"model": a.model, "dataset": a.dataset, "system": a.system, "mode": a.mode, "batch_size": a.batch_size,
                "chunk_s": a.chunk_s, "n_recordings": len(res), "audio_s": sum(x["duration_s"] for x in res),
                "wall_s": wall, "decoding_s": decode_s,
                "mean_latency_s": _mean([x["latency_s"] for x in res]) if a.mode == "latency" else None,
                "chunks_failed": sum(x["chunks_failed"] for x in res),
                "split_over_model_limit": split,
                **{k: _mean([x[k] for x in res]) for k in METRICS},
                "backend": a.backend, "quantization": a.quantization,
                "peak_device_memory_gb": _mlx_peak_memory() if a.backend == "mlx" else None,
                "hardware": hardware_info(a.backend)}
        (out / "summary.json").write_text(json.dumps(summ, indent=1))
        log.info("%s", json.dumps(summ))
    finally:
        m.close()


if __name__ == "__main__":
    main()
