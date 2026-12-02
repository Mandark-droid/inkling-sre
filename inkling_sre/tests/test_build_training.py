import pytest

from inkling_sre.build_training import build_grpo, build_sft, merge_whitecircle

ITEMS = [
    {"id": "a", "split": "train", "source": "RCAEval RE1-OB", "prompt": "PA"},
    {"id": "b", "split": "train", "source": "RCAEval RE1-OB", "prompt": "PB"},
    {"id": "e", "split": "eval_in_dist", "source": "RCAEval RE1-OB", "prompt": "PE"},
]


def s(item, i, score, text=None, finish="stop"):
    return {"item_id": item, "sample": i, "score": score, "strict": score == 1.0, "finish_reason": finish,
            "completion": text or f"{item}-{i}", "provider": "p", "model": "m"}


def test_sft_keeps_strict_distinct_capped_and_never_eval():
    samples = [s("a", 0, 1.0, "same"), s("a", 1, 1.0, "same"), s("a", 2, 1.0), s("a", 3, 1.0),
               s("b", 0, 0.5), s("b", 1, 1.0, finish="length"), s("e", 0, 1.0)]
    rows = build_sft(ITEMS, samples, [], per_item=2)
    assert [r["item_id"] for r in rows] == ["a", "a"]
    assert rows[0]["messages"] == [{"role": "user", "content": "PA"}, {"role": "assistant", "content": "same"}]
    assert rows[1]["messages"][1]["content"] == "a-2"


def test_sft_appends_itbench():
    it = [{"id": "itbench-x", "messages": [{"role": "user", "content": "q"}], "source": "IBM/ITBench"}]
    rows = build_sft(ITEMS, [], it, per_item=2)
    assert rows[0]["item_id"] == "itbench-x" and rows[0]["source"].startswith("ITBench")


def test_grpo_groups_drop_flat_and_eval():
    samples = [s("a", 1, 0.5), s("a", 0, 1.0), s("b", 0, 0.0), s("b", 1, 0.0), s("e", 0, 1.0), s("e", 1, 0.0)]
    rows = build_grpo(ITEMS, samples, keep_flat=False)
    assert [r["id"] for r in rows] == ["a"]
    assert rows[0]["rewards"] == [1.0, 0.5]
    assert rows[0]["completions"][0] == [{"role": "assistant", "content": "a-0"}]
    assert rows[0]["prompt"] == [{"role": "user", "content": "PA"}]
    assert len(build_grpo(ITEMS, samples, keep_flat=True)) == 2


def test_merge_whitecircle():
    rows = build_grpo(ITEMS, [s("a", 0, 1.0), s("a", 1, 0.0)], keep_flat=False)
    scored = [{"completions": rows[0]["completions"], "rewards": [0.0, 1.0]}]
    merged = merge_whitecircle(rows, scored, 0.25)
    assert merged[0]["rewards"] == [1.0, 0.25] and merged[0]["task_rewards"] == [1.0, 0.0]


def test_merge_rejects_mismatch():
    rows = build_grpo(ITEMS, [s("a", 0, 1.0), s("a", 1, 0.0)], keep_flat=False)
    with pytest.raises(ValueError):
        merge_whitecircle(rows, [{"completions": [], "rewards": [0, 0]}], 0.25)
