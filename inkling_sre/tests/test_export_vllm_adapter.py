import json

import numpy as np
import pytest

from inkling_sre.export_vllm_adapter import export
from inkling_sre.merge_attention_lora import read_header, read_tensor
from inkling_sre.tests.test_merge_attention_lora import write_safetensors

PRE = "base_model.model.model.language_model.layers.{}.self_attn.{}.linear"


def adapter(path, r, alpha, seed, layers=(2,), projs=("q_proj", "o_proj")):
    rng = np.random.default_rng(seed)
    path.mkdir()
    t = {}
    for layer in layers:
        for p in projs:
            out_dim, in_dim = (6, 4) if p == "q_proj" else (4, 6)
            t[PRE.format(layer, p) + ".lora_A.weight"] = ("F32", rng.normal(size=(r, in_dim)).astype(np.float32))
            t[PRE.format(layer, p) + ".lora_B.weight"] = ("F32", rng.normal(size=(out_dim, r)).astype(np.float32))
    write_safetensors(path / "adapter_model.safetensors", t)
    (path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha}))
    return {k: v for k, (_, v) in t.items()}


def test_stacked_adapter_is_the_sum_of_the_scaled_deltas_under_release_names(tmp_path):
    a1 = adapter(tmp_path / "sft", r=2, alpha=4, seed=0)   # scale 2
    a2 = adapter(tmp_path / "dpo", r=3, alpha=3, seed=1)   # scale 1
    report = export([tmp_path / "sft", tmp_path / "dpo"], tmp_path / "out")
    assert report == {"rank": 5, "modules": 2, "adapters": [str(tmp_path / "sft"), str(tmp_path / "dpo")]}
    cfg = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    assert cfg["r"] == cfg["lora_alpha"] == 5 and cfg["target_modules"] == ["wo_ud", "wq_du"]
    path = tmp_path / "out" / "adapter_model.safetensors"
    header, start = read_header(path)
    name = "base_model.model.model.llm.layers.2.attn.wq_du"
    A, B = read_tensor(path, header, start, f"{name}.lora_A.weight"), read_tensor(path, header, start, f"{name}.lora_B.weight")
    k = PRE.format(2, "q_proj")
    want = 2 * a1[k + ".lora_B.weight"] @ a1[k + ".lora_A.weight"] + a2[k + ".lora_B.weight"] @ a2[k + ".lora_A.weight"]
    assert A.shape == (5, 4) and B.shape == (6, 5)
    np.testing.assert_allclose(B @ A, want, rtol=0.03, atol=0.05)  # bf16 storage


def test_stacking_refuses_adapters_with_different_targets(tmp_path):
    adapter(tmp_path / "a", r=2, alpha=2, seed=0)
    adapter(tmp_path / "b", r=2, alpha=2, seed=1, projs=("q_proj",))
    with pytest.raises(SystemExit):
        export([tmp_path / "a", tmp_path / "b"], tmp_path / "out")


def test_peft_format_keeps_training_names_and_the_first_config(tmp_path):
    a1 = adapter(tmp_path / "sft", r=2, alpha=4, seed=0)
    a2 = adapter(tmp_path / "grpo", r=3, alpha=6, seed=1)
    cfg0 = json.loads((tmp_path / "sft" / "adapter_config.json").read_text())
    cfg0["target_modules"] = "pattern"
    (tmp_path / "sft" / "adapter_config.json").write_text(json.dumps(cfg0))
    export([tmp_path / "sft", tmp_path / "grpo"], tmp_path / "out", fmt="peft")
    cfg = json.loads((tmp_path / "out" / "adapter_config.json").read_text())
    assert cfg["r"] == cfg["lora_alpha"] == 5 and cfg["target_modules"] == "pattern"
    path = tmp_path / "out" / "adapter_model.safetensors"
    header, start = read_header(path)
    k = PRE.format(2, "o_proj")
    A, B = read_tensor(path, header, start, f"{k}.lora_A.weight"), read_tensor(path, header, start, f"{k}.lora_B.weight")
    want = 2 * a1[k + ".lora_B.weight"] @ a1[k + ".lora_A.weight"] + 2 * a2[k + ".lora_B.weight"] @ a2[k + ".lora_A.weight"]
    np.testing.assert_allclose(B @ A, want, rtol=0.03, atol=0.05)
