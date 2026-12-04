import json
from pathlib import Path

import numpy as np
import pytest

from inkling_sre.merge_attention_lora import bf16_to_f32, f32_to_bf16, merge, read_header, read_tensor


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header, blobs, off = {"__metadata__": {"format": "pt"}}, [], 0
    for name, (dtype, arr) in tensors.items():
        raw = arr.tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(len(h).to_bytes(8, "little") + h + b"".join(blobs))


def make(tmp: Path, adapter_keys: dict[str, np.ndarray], alpha=32, r=16):
    rng = np.random.default_rng(0)
    base, adapter = tmp / "base", tmp / "adapter"
    base.mkdir(), adapter.mkdir()
    wq = f32_to_bf16(rng.normal(size=(6, 4)).astype(np.float32))
    experts = rng.integers(0, 255, size=(3, 5), dtype=np.uint8)
    write_safetensors(base / "model-00001-of-00001.safetensors", {
        "model.llm.layers.2.attn.wq_du.weight": ("BF16", wq),
        "model.llm.layers.2.mlp.experts.w13_weight": ("U8", experts),
        "model.llm.layers.2.attn.wo_ud.weight": ("BF16", f32_to_bf16(rng.normal(size=(4, 6)).astype(np.float32))),
    })
    (base / "config.json").write_text("{}")
    write_safetensors(adapter / "adapter_model.safetensors", {k: ("F32", v) for k, v in adapter_keys.items()})
    (adapter / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha}))
    return base, adapter, wq, experts


def test_merge_adds_scaled_delta_and_leaves_every_other_byte(tmp_path):
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 4)).astype(np.float32), rng.normal(size=(6, 2)).astype(np.float32)
    pre = "base_model.model.model.language_model.layers.2.self_attn.q_proj.linear"
    base, adapter, wq, experts = make(tmp_path, {f"{pre}.lora_A.weight": a, f"{pre}.lora_B.weight": b})
    report = merge(base, adapter, tmp_path / "out")
    assert report["merged_projections"] == 1 and report["scale"] == 2.0
    out = tmp_path / "out" / "model-00001-of-00001.safetensors"
    src = base / "model-00001-of-00001.safetensors"
    h, start = read_header(out)
    got = read_tensor(out, h, start, "model.llm.layers.2.attn.wq_du.weight")
    want = bf16_to_f32(f32_to_bf16(bf16_to_f32(wq) + 2.0 * (b @ a)))
    assert np.array_equal(got, want)
    # only the merged tensor's bytes differ
    lo, hi = h["model.llm.layers.2.attn.wq_du.weight"]["data_offsets"]
    x, y = src.read_bytes(), out.read_bytes()
    assert len(x) == len(y) and x[: start + lo] == y[: start + lo] and x[start + hi:] == y[start + hi:]
    assert (tmp_path / "out" / "config.json").exists()


def test_merge_refuses_expert_adapters(tmp_path):
    base, adapter, _, _ = make(tmp_path, {"base_model.model.model.language_model.layers.2.mlp.experts.gate_up_proj"
                                          ".lora_A.weight": np.zeros((2, 4), np.float32)})
    with pytest.raises(SystemExit):
        merge(base, adapter, tmp_path / "out")


def test_bf16_round_trip_rounds_to_nearest_even():
    x = np.array([1.0, 1.00390625, 1.01171875, -3.5, 0.0], dtype=np.float32)  # 1+2^-8 ties to 1.0; 1+3*2^-8 to up
    assert bf16_to_f32(f32_to_bf16(x)).tolist() == [1.0, 1.0, 1.015625, -3.5, 0.0]
