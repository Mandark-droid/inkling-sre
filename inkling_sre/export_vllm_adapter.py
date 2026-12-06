"""Write Halo attention LoRA adapters as one adapter vLLM serves on Inkling-2-Mini's release, exactly (no fold).

    python -m inkling_sre.export_vllm_adapter --adapters <sft adapter> [<dpo adapter> ...] --out <dir>

Halo saves an attention adapter under the live module names (`...language_model.layers.N.self_attn.q_proj.linear`);
vLLM's Inkling 2 model reads the release's names (`model.llm.layers.N.attn.wq_du`, packed into its `qkvr` layer, and
`wo_ud`), PEFT-prefixed (`base_model.model.`), as Halo's own engine export writes them for Inkling 2 Small. Each
adapter's alpha/r is folded into B in fp32 and the config sets lora_alpha = r, so the engine's scaling is 1.

Several adapters (stages trained one on top of another) are stacked along the rank: A = [A1; A2], B = [B1 B2], so
B @ A = B1 @ A1 + B2 @ A2 exactly: the release plus every stage's delta, one adapter, rank r1 + r2. Serve with
`--enable-lora --max-lora-rank <rank> --lora-target-modules qkvr wo_ud`. With --format peft the same stack is written
under the training names, so the transformers eval (PeftModel) loads every stage as one adapter. Pure Python + numpy.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from inkling_sre.merge_attention_lora import RELEASE_NAME, adapter_deltas, f32_to_bf16

PREFIX = "base_model.model."


def stack(adapters: list[Path]) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
    """(layer, projection) -> (A [R, in], B [out, R]) with each adapter's scale folded into its B columns."""
    out: dict[tuple[int, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    for a in adapters:
        deltas, scale = adapter_deltas(a)
        for key, (A, B) in deltas.items():
            out.setdefault(key, []).append((A.astype(np.float32), (B * scale).astype(np.float32)))
    stacked = {}
    for key, parts in out.items():
        if len(parts) != len(adapters):
            raise SystemExit(f"{key} is in {len(parts)} of {len(adapters)} adapters: stacking needs the same targets")
        stacked[key] = (np.concatenate([A for A, _ in parts], axis=0), np.concatenate([B for _, B in parts], axis=1))
    return stacked


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """bf16 tensors (given as float32), in the safetensors layout."""
    header, blobs, offset = {}, [], 0
    for name in sorted(tensors):
        raw = f32_to_bf16(tensors[name]).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(tensors[name].shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def export(adapters: list[Path], out: Path, fmt: str = "vllm") -> dict:
    """fmt vllm: release tensor names, for vLLM. fmt peft: the Halo/transformers names the adapters were trained under,
    for PeftModel.from_pretrained (the transformers eval path); the first adapter's config is kept, r and alpha set."""
    stacked = stack(adapters)
    tensors = {}
    for (layer, proj), (A, B) in stacked.items():
        if fmt == "peft":
            base = f"{PREFIX}model.language_model.layers.{layer}.self_attn.{proj}.linear"
        else:
            base = f"{PREFIX}model.llm.layers.{layer}.attn.{RELEASE_NAME[proj]}"
        tensors[f"{base}.lora_A.weight"] = A
        tensors[f"{base}.lora_B.weight"] = B
    rank = {A.shape[0] for A, _ in stacked.values()}
    if len(rank) != 1:
        raise SystemExit(f"ranks differ across modules: {sorted(rank)}")
    r = rank.pop()
    out.mkdir(parents=True, exist_ok=False)
    write_safetensors(out / "adapter_model.safetensors", tensors)
    if fmt == "peft":
        config = json.loads((adapters[0] / "adapter_config.json").read_text(encoding="utf-8"))
        config.update({"r": r, "lora_alpha": r, "rank_pattern": {}, "alpha_pattern": {}, "inference_mode": True})
    else:
        config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": r, "lora_alpha": r,
                  "target_modules": sorted({RELEASE_NAME[p] for _, p in stacked}), "use_dora": False,
                  "use_rslora": False, "lora_dropout": 0.0, "bias": "none",
                  "base_model_name_or_path": "thinkingmachines/Inkling-2-Mini"}
    (out / "adapter_config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    report = {"rank": r, "modules": len(stacked), "adapters": [str(a) for a in adapters]}
    (out / "export_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--adapters", nargs="+", required=True, help="Halo attention adapters, in training order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--format", default="vllm", choices=("vllm", "peft"),
                    help="vllm: release tensor names; peft: the training names, for PeftModel.from_pretrained")
    args = ap.parse_args(argv)
    print(json.dumps(export([Path(a) for a in args.adapters], Path(args.out), args.format)))


if __name__ == "__main__":
    main()
