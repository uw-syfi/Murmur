"""benchmarks/run.py: backend selection, argument checks, output naming and summary fields."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    spec = importlib.util.spec_from_file_location("bench_run", ROOT / "benchmarks" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def args(**kw):
    base = dict(model="moss", dataset="ami_ihm", system="murmur", mode="latency", batch_size=8, chunk_s=330.0,
                diarizer="pyannote", backend="vllm", checkpoint=None, quantization=None, megakernels=False,
                cpu_only=False, mmproj=None, llama_bin=None, gpu=None, vllm_bin=None)
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("kw", [
    dict(backend="mlx", system="ngram"),
    dict(backend="llama.cpp", gpu=0),
    dict(backend="mlx", vllm_bin="vllm"),
    dict(backend="vllm", quantization="int4"),
    dict(backend="llama.cpp", quantization="int4"),
    dict(backend="vllm", megakernels=True),
    dict(backend="mlx", cpu_only=True),
    dict(backend="mlx", llama_bin="llama-server"),
])
def test_unsupported_combinations_are_refused(run, kw):
    with pytest.raises(SystemExit):
        run.check_args(args(**kw))


def test_supported_combinations_pass(run):
    for kw in (dict(), dict(system="ngram", gpu=0), dict(backend="mlx", quantization="int4", megakernels=True),
               dict(backend="llama.cpp", cpu_only=True, checkpoint="m.gguf")):
        run.check_args(args(**kw))
    a = args(backend="llama-cpp")
    run.check_args(a)
    assert a.backend == "llama.cpp"


def test_output_name_keeps_vllm_paths_and_separates_local_runs(run):
    assert run.default_output(args()).name == "murmur_bs8_latency"  # unchanged for vLLM
    assert run.default_output(args(diarizer="nemotron")).name == "murmur_bs8_latency_nemotron"
    assert run.default_output(args(backend="mlx", quantization="int4")).name == "murmur_bs8_latency_mlx_int4"
    assert run.default_output(args(backend="llama.cpp", cpu_only=True)).name == "murmur_bs8_latency_llamacpp_cpu"


def test_backend_kwargs_only_carry_the_selected_backends_options(run):
    assert run.backend_kwargs(args(gpu=1, vllm_bin="v")) == {"backend": "vllm", "gpu": 1, "vllm_bin": "v"}
    assert run.backend_kwargs(args(backend="mlx", quantization="int8", checkpoint="ckpt")) == {
        "backend": "mlx", "checkpoint": "ckpt", "quantization": "int8", "megakernels": False}
    assert run.backend_kwargs(args(backend="llama.cpp", cpu_only=True)) == {
        "backend": "llama.cpp", "cpu_only": True, "mmproj": None, "llama_bin": None}


def test_hardware_info_names_the_machine(run):
    info = run.hardware_info("vllm")
    assert info["backend"] == "vllm" and info["machine"] and info["python"]
    assert "versions" in info and "memory_gb" in info


def test_main_passes_backend_options_and_records_hardware(run, tmp_path, monkeypatch):
    seen = {}

    class FakeTranscript:
        duration_s, stats = 60.0, {"n_chunks": 1, "chunks_failed": 0, "stages_s": {}}

        def to_dict(self):
            return {"segments": []}

    class FakeMurmur:
        diarizer = drafter = None

        @classmethod
        def load(cls, model, **kw):
            seen.update(kw, model=model)
            return cls()

        def transcribe(self, *a, **kw):
            return FakeTranscript()

        def close(self):
            pass

    rec = {"id": "m1", "wav": "m1.wav", "language": "en", "duration_s": 60.0, "cjk": False,
           "ref_segments": [], "ref_rttm": []}
    monkeypatch.setattr(run, "Murmur", FakeMurmur)
    monkeypatch.setattr(run.D, "load", lambda ds, meetings: [rec])
    monkeypatch.setattr(run, "load_audio", lambda p: np.zeros(16_000, dtype=np.float32))
    monkeypatch.setattr(run, "evaluate", lambda *a, **kw: {k: 0.0 for k in run.METRICS})
    monkeypatch.setattr(sys, "argv", ["run.py", "--model", "moss", "--dataset", "ami_ihm", "--system", "chunked",
                                      "--backend", "mlx", "--quantization", "int4", "--output", str(tmp_path)])
    run.main()
    assert seen["backend"] == "mlx" and seen["quantization"] == "int4" and seen["model"] == "moss"
    assert "gpu" not in seen and "vllm_bin" not in seen
    summ = json.loads((tmp_path / "summary.json").read_text())
    assert summ["backend"] == "mlx" and summ["quantization"] == "int4" and summ["hardware"]["backend"] == "mlx"
    assert summ["n_recordings"] == 1
