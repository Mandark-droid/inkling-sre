"""Merge an attention-only LoRA adapter into Inkling-2-Mini's release checkpoint, for engines that serve the release.

    python -m inkling_sre.merge_attention_lora --base <release dir> --adapter <adapter dir> --out <new dir>

The release (`thinkingmachines/Inkling-2-Mini`) stores its routed experts packed (NVFP4) and every attention projection
in bf16, `[out, in]`. Halo's LoRA SFT on the text attention (`q/k/v_proj`, `relative_position_bias`, `o_proj`, each
`.linear`) trains deltas `B @ A` of exactly those shapes, so the merged checkpoint is the release file with only the
attention projections' bytes rewritten: W' = W + (alpha / r) * B @ A, computed in fp32, rounded to bf16. Sizes and
offsets do not change, so every other tensor (packed experts, scales, convolutions, message gates) stays byte-identical
and the engine loads it as it loads the release. Pure Python + numpy: no torch needed.

Names follow transformers' conversion for this family: `model.llm.layers.N.attn.wq_du` <- `...layers.N.self_attn.
q_proj.linear`, `wk_dv` <- `k_proj`, `wv_dv` <- `v_proj`, `wr_du` <- `relative_position_bias`, `wo_ud` <- `o_proj`.
Refused: adapters with other targets (experts, vision tower), rsLoRA or DoRA, a delta whose shape does not match.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np

RELEASE_NAME = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "relative_position_bias": "wr_du",
                "o_proj": "wo_ud"}
LORA_KEY = re.compile(r"language_model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)"
                      r"\.linear\.lora_(A|B)(?:\.default)?\.weight$")
DTYPES = {"BF16": (np.uint16, 2), "F32": (np.float32, 4), "F16": (np.float16, 2)}


def read_header(path: Path) -> tuple[dict, int]:
    """The safetensors header and the offset where tensor data starts."""
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n)), 8 + n


def read_tensor(path: Path, header: dict, start: int, name: str) -> np.ndarray:
    """A tensor as float32 (bf16, f16 and f32 only)."""
    meta = header[name]
    dtype, _ = DTYPES[meta["dtype"]]
    lo, hi = meta["data_offsets"]
    with path.open("rb") as f:
        f.seek(start + lo)
        raw = np.frombuffer(f.read(hi - lo), dtype=dtype).reshape(meta["shape"])
    return bf16_to_f32(raw) if meta["dtype"] == "BF16" else raw.astype(np.float32)


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(a: np.ndarray) -> np.ndarray:
    """Round to nearest even, as torch's .to(torch.bfloat16) does for finite values."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def adapter_deltas(adapter_dir: Path) -> tuple[dict[tuple[int, str], tuple[np.ndarray, np.ndarray]], float]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        raise SystemExit("rsLoRA/DoRA adapters are not handled")
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    path = adapter_dir / "adapter_model.safetensors"
    header, start = read_header(path)
    pairs: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for name in header:
        if name == "__metadata__":
            continue
        m = LORA_KEY.search(name)
        if not m:
            raise SystemExit(f"adapter tensor {name} is not an attention projection this merge handles")
        pairs.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = read_tensor(path, header, start, name)
    if not pairs or any(set(p) != {"A", "B"} for p in pairs.values()):
        raise SystemExit("adapter has no complete lora_A/lora_B pairs")
    return {k: (p["A"], p["B"]) for k, p in pairs.items()}, scale


def merge(base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict:
    files = sorted(base_dir.glob("*.safetensors"))
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists")
    deltas, scale = adapter_deltas(adapter_dir)
    out_dir.mkdir(parents=True)
    for p in base_dir.iterdir():  # config, tokenizer, chat template, generation config, index
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy2(p, out_dir / p.name)
    done = set()
    for path in files:
        header, start = read_header(path)
        target = out_dir / path.name
        shutil.copyfile(path, target)
        with target.open("r+b") as f:
            for (layer, proj), (a, b) in sorted(deltas.items()):
                name = f"model.llm.layers.{layer}.attn.{RELEASE_NAME[proj]}.weight"
                if name not in header:
                    continue
                meta = header[name]
                if meta["dtype"] != "BF16":
                    raise SystemExit(f"{name} is {meta['dtype']}, expected BF16")
                w = read_tensor(path, header, start, name)
                delta = scale * (b @ a)
                if delta.shape != w.shape:
                    raise SystemExit(f"{name}: delta {delta.shape} vs weight {w.shape}")
                lo, hi = meta["data_offsets"]
                new = f32_to_bf16(w + delta).tobytes()
                assert len(new) == hi - lo
                f.seek(start + lo)
                f.write(new)
                done.add((layer, proj))
    missing = set(deltas) - done
    if missing:
        raise SystemExit(f"no release tensor for {sorted(missing)[:5]}")
    report = {"merged_projections": len(done), "layers": len({l for l, _ in done}), "scale": scale,
              "adapter": str(adapter_dir), "base": str(base_dir)}
    (out_dir / "merge_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="release directory (safetensors + config files)")
    ap.add_argument("--adapter", required=True, help="adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    print(json.dumps(merge(Path(args.base), Path(args.adapter), Path(args.out))))


if __name__ == "__main__":
    main()
