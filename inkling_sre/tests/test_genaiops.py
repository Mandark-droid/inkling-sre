import json
import re

import pytest

from inkling_sre.genaiops import apps, build, catalog as cat
from inkling_sre.reward import score

# Metric names the instrumentation package actually creates (a subset is used here).
SDK_METRICS = {
    "gen_ai.requests", "gen_ai.client.errors", "gen_ai.client.operation.duration", "gen_ai.usage.cost",
    "gen_ai.client.inference.usage.input_tokens", "gen_ai.client.inference.usage.output_tokens",
    "gen_ai.client.inference.usage.cache_read.input_tokens", "gen_ai.server.time_to_first_token",
    "gen_ai.server.time_per_output_token", "gen_ai.invoke_agent.token_budget.utilization",
    "gen_ai.server.kv_cache.usage", "gen_ai.server.requests.waiting", "gen_ai.server.requests.running",
    "gen_ai.gpu.utilization", "gen_ai.gpu.memory.used", "gen_ai.gpu.memory.total", "gen_ai.gpu.temperature",
    "gen_ai.gpu.clock.sm", "gen_ai.gpu.throttle.thermal", "gen_ai.gpu.power",
} | {f"genai.evaluation.{d}.blocked" for d in cat.GUARDRAIL_DETECTORS}
# Declared in the package's semantic conventions but never emitted: must not appear.
NEVER_EMITTED = {"mcp.errors", "mcp.tool_calls", "db.client.operation.duration", "db.requests",
                 "mcp.operation.success_rate"}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("genaiops")
    build.main(["--out", str(out), "--seed", "test", "--train", "60", "--eval_in_dist", "12",
                "--eval_heldout_family", "16"])
    read = lambda name: [json.loads(l) for l in (out / name).read_text(encoding="utf-8").splitlines()]
    return out, {s: (read(f"genaiops_{s}.jsonl"), read(f"genaiops_{s}_key.jsonl")) for s in build.SPLITS}


def _body(prompt):
    return prompt.split("You are an SRE on call", 1)[0]


def test_every_split_is_built_and_gold_scores_full(built):
    _, splits = built
    for split, (items, keys) in splits.items():
        assert items and len(items) == len(keys)
        for it in items:
            g = it["gold"][0]
            assert g["component"] in it["candidates"]
            answer = f"ROOT_CAUSE_COMPONENT: {g['component']}\nFAULT_TYPE: {g['reason']}"
            assert score(it, answer)["score"] == 1.0


def test_answer_never_named_in_the_telemetry(built):
    _, splits = built
    for items, keys in splits.values():
        for it in items:
            body = _body(it["prompt"]).lower()
            for label in cat.FAULTS:
                assert label not in body, (it["id"], label)
            for word in ("chaos", "decoy", "severity", "fault", "planted"):
                assert word not in body, (it["id"], word)


def test_only_emitted_metric_names(built):
    _, splits = built
    for items, _ in splits.values():
        for it in items:
            body = _body(it["prompt"])
            metrics = body.split("## Metrics", 1)[1].split("\n## ", 1)[0]
            for name in re.findall(r"^- ([a-z_.]+)\{", metrics, re.M):
                assert name in SDK_METRICS, name
            for name in NEVER_EMITTED:
                assert name not in body


def test_held_out_families_only_in_their_split(built):
    _, splits = built
    for split, (items, _) in splits.items():
        fams = {it["system"] for it in items}
        if split == "eval_heldout_family":
            assert fams <= set(apps.HELD_OUT_FAMILIES)
        else:
            assert not fams & set(apps.HELD_OUT_FAMILIES)


def test_ids_unique_across_splits(built):
    _, splits = built
    ids = [it["id"] for items, _ in splits.values() for it in items]
    prompts = [it["prompt"] for items, _ in splits.values() for it in items]
    assert len(set(ids)) == len(ids) and len(set(prompts)) == len(prompts)


def test_same_seed_same_bytes(built, tmp_path):
    out, _ = built
    build.main(["--out", str(tmp_path), "--seed", "test", "--train", "60", "--eval_in_dist", "12",
                "--eval_heldout_family", "16"])
    assert (tmp_path / "manifest.json").read_bytes() == (out / "manifest.json").read_bytes()


def test_clean_items_present(built):
    _, splits = built
    items, keys = splits["train"]
    assert any(k["fault"] == cat.NONE for k in keys)
    assert all(k["root"] is None for k in keys if k["fault"] == cat.NONE)
