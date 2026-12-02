import json

from inkling_sre.gen_teacher import run

ITEMS = [{"id": "a", "benchmark": "rcaeval", "split": "train", "prompt": "p",
          "gold": [{"component": "x", "reason": "cpu"}]}]


def fake_call(prompt, seed):
    content = "ROOT_CAUSE_COMPONENT: x\nFAULT_TYPE: cpu" if seed % 2 == 0 else "ROOT_CAUSE_COMPONENT: y\nFAULT_TYPE: cpu"
    return {"content": content, "reasoning": "", "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "finish_reason": "stop"}


def test_scores_and_resumes(tmp_path):
    out = tmp_path / "s.jsonl"
    stats = run(ITEMS, out, fake_call, samples=4, workers=2, meta={"provider": "t", "model": "m"})
    assert stats["ok"] == 4 and stats["strict"] == 2 and stats["prompt_tokens"] == 40
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert {r["sample"] for r in rows} == {0, 1, 2, 3} and all(r["provider"] == "t" for r in rows)
    again = run(ITEMS, out, fake_call, samples=4, workers=2, meta={"provider": "t", "model": "m"})
    assert again["jobs"] == 0


def test_errors_are_counted_not_written(tmp_path):
    out = tmp_path / "s.jsonl"
    stats = run(ITEMS, out, lambda p, s: {"error": "boom"}, samples=2, workers=1, meta={})
    assert stats["errors"] == 2 and not out.exists()


def test_budget_caps_total_across_runs(tmp_path):
    from inkling_sre.gen_teacher import Budget
    ledger = tmp_path / "ledger.json"
    # worst case per call: (1/2 + 200) prompt tokens at $1/M + 100 completion at $10/M ~= $0.0012; actual $0.00006
    b1 = Budget(1.0, 10.0, cap=0.0030, max_tokens=100, ledger=ledger)
    s1 = run(ITEMS, tmp_path / "a.jsonl", fake_call, samples=4, workers=1, meta={}, budget=b1)
    assert s1["ok"] == 4 and abs(s1["spent_usd"] - 4 * 6e-5) < 1e-6
    rows = [json.loads(l) for l in (tmp_path / "a.jsonl").read_text().splitlines()]
    assert all(abs(r["cost_usd"] - 6e-5) < 1e-12 for r in rows)
    b2 = Budget(1.0, 10.0, cap=0.0030, max_tokens=100, ledger=ledger)  # a second model, same ledger
    assert abs(b2.spent - 4 * 6e-5) < 1e-9
    tight = Budget(1.0, 10.0, cap=b2.spent + 0.001, max_tokens=100, ledger=ledger)
    s2 = run(ITEMS, tmp_path / "b.jsonl", fake_call, samples=4, workers=1, meta={}, budget=tight)
    assert s2["skipped_for_budget"] == 4 and s2["ok"] == 0  # one worst case would pass the cap


def test_split_chunks_reads_mistral_thinking():
    from inkling_sre.gen_teacher import split_chunks
    c = [{"type": "thinking", "thinking": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
         {"type": "text", "text": "ANSWER"}]
    assert split_chunks(c) == ("ANSWER", "ab") and split_chunks("plain") == ("plain", "") and split_chunks(None) == ("", "")
