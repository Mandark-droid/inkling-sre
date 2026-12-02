"""inkling-sre on Modal: every GPU step of the pipeline on one H200, Halo 1.3.0 from the published image.

The image's Halo at /workspace is the competition base (1.3.0); this repo adds only the `inkling_sre` package, so it is
mounted next to it. Data and checkpoints live on the Modal volume `inkling-sre` at /mnt/halo:
  /mnt/halo/data/{sft.jsonl, grpo.jsonl, train_items/*.jsonl}   uploaded with `modal volume put inkling-sre ...`
  /mnt/halo/checkpoints/...                                       written by the jobs

Steps (each step is a separate, resumable call and bills GPU time):
  modal run inkling_sre/launch/modal_app.py::smoke                 # base model, 10 eval items, transformers backend
  modal run inkling_sre/launch/modal_app.py::evaluate --seed 0 [--adapter /mnt/halo/checkpoints/...]
  modal run inkling_sre/launch/modal_app.py::sft
  modal run inkling_sre/launch/modal_app.py::merge --adapter /mnt/halo/checkpoints/inkling-sre-sft --out /mnt/halo/checkpoints/inkling-sre-sft-merged
  modal run inkling_sre/launch/modal_app.py::sample --model /mnt/halo/checkpoints/inkling-sre-sft-merged --samples 8
  modal run inkling_sre/launch/modal_app.py::grpo
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_INKLING2_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249-1.3.0"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
GPU = "H200"
VOL = "/mnt/halo"
REPO_PKG = Path(__file__).resolve().parents[1]  # .../inkling_sre

ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": f"{VOL}/hf",
    "HF_DATASETS_CACHE": f"{VOL}/hf/datasets",
    "TMPDIR": f"{VOL}/tmp",
    "HALO_DATA_ROOT": VOL,
    "HALO_IN_CONTAINER": "1",
}

app = modal.App("inkling-sre")
volume = modal.Volume.from_name("inkling-sre", create_if_missing=True, version=2)
secrets = [modal.Secret.from_name("huggingface-secret")]

halo = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(ENV)
    .add_local_dir(str(REPO_PKG), "/workspace/inkling_sre", ignore=["**/__pycache__", "tests"])
)
vllm = (
    modal.Image.from_registry(VLLM_INKLING2_IMAGE)
    .entrypoint([])
    .env(ENV)
    .add_local_dir(str(REPO_PKG), "/workspace/inkling_sre", ignore=["**/__pycache__", "tests"])
)


def _prepare() -> None:
    for sub in ("hf/datasets", "tmp", "checkpoints", "data", "results"):
        Path(VOL, sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    link = Path("/workspace/data/inkling-sre")
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(f"{VOL}/data")


def _run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    volume.commit()
    return rc


@app.function(image=halo, gpu=GPU, volumes={VOL: volume}, secrets=secrets, timeout=2 * 3600)
def smoke(limit: int = 8) -> int:
    """Day-1 check of the judged path: Mini loads in the Halo image, the transformers backend answers, and left-padded
    batches generate exactly what single prompts do (greedy, batch 1 vs 8)."""
    _prepare()
    base = ["python", "-m", "inkling_sre.eval.run_eval", "--data", "inkling_sre/data/eval", "--model", BASE_MODEL,
            "--limit", str(limit), "--seed", "0", "--temperature", "0"]
    rc = _run(base + ["--batch_size", "1", "--out", f"{VOL}/results/smoke_b1.json"])
    rc |= _run(base + ["--batch_size", "8", "--out", f"{VOL}/results/smoke_b8.json"])
    return rc | _run(["python", "-m", "inkling_sre.eval.check_batching", f"{VOL}/results/smoke_b1.json",
                      f"{VOL}/results/smoke_b8.json"])


@app.function(image=halo, gpu=GPU, volumes={VOL: volume}, secrets=secrets, timeout=4 * 3600)
def evaluate(seed: int = 0, model: str = BASE_MODEL, adapter: str = "", tag: str = "base") -> int:
    _prepare()
    cmd = ["bash", "inkling_sre/eval/run_eval.sh", model, str(seed)] + ([adapter] if adapter else [])
    cmd += ["--out", f"{VOL}/results/eval_{tag}_seed{seed}.json"]
    return _run(cmd)


@app.function(image=halo, gpu=GPU, volumes={VOL: volume}, secrets=secrets, timeout=6 * 3600)
def sft(output_dir: str = f"{VOL}/checkpoints/inkling-sre-sft") -> int:
    _prepare()
    return _run(["python", "scripts/training/sft.py", "inkling_sre/configs/sft-mini-lora.yaml",
                 f"--output_dir={output_dir}", "--report_to=none"])


@app.function(image=halo, gpu=GPU, volumes={VOL: volume}, secrets=secrets, timeout=2 * 3600)
def merge(adapter: str, out: str) -> int:
    _prepare()
    return _run(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter,
                 "--output_dir", out, "--device_map", "auto"])


@app.function(image=vllm, gpu=GPU, volumes={VOL: volume}, secrets=secrets, timeout=6 * 3600)
def sample(model: str, samples: int = 8, out: str = f"{VOL}/data/policy_samples.jsonl", port: int = 8000) -> int:
    """Stage-2 sampling: serve the merged SFT model with vLLM and draw K answers per train item (resumable)."""
    import time
    import urllib.request

    _prepare()
    server = subprocess.Popen(["vllm", "serve", model, "--port", str(port), "--max-model-len", "8192",
                               "--served-model-name", "policy"])
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
                break
            except Exception:
                time.sleep(10)
        else:
            raise RuntimeError("vLLM did not come up")
        items = sorted(str(p) for p in Path(VOL, "data/train_items").glob("*.jsonl"))
        rc = 0
        for path in items:
            rc |= _run(["python", "-m", "inkling_sre.gen_teacher", "--items", path, "--out", out, "--model", "policy",
                        "--base_url", f"http://localhost:{port}/v1", "--api_key_env", "none", "--provider", "policy",
                        "--samples", str(samples), "--workers", "32", "--temperature", "1.0", "--max_tokens", "4096",
                        "--reasoning_effort", "low", "--raw", "--no_system"])
        return rc
    finally:
        server.terminate()


@app.function(image=halo, gpu=GPU, volumes={VOL: volume}, secrets=secrets, timeout=6 * 3600)
def grpo(model: str = f"{VOL}/checkpoints/inkling-sre-sft-merged",
         output_dir: str = f"{VOL}/checkpoints/inkling-sre-grpo") -> int:
    _prepare()
    return _run(["python", "scripts/training/grpo/offline.py", "inkling_sre/configs/offline-grpo-mini-lora.yaml",
                 f"--model_name_or_path={model}", f"--output_dir={output_dir}", "--report_to=none"])
