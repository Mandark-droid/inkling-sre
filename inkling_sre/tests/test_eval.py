import json

from inkling_sre.eval.run_eval import evaluate, load_items

ITEMS = [
    {"id": "a", "benchmark": "rcaeval", "split": "eval_in_dist", "prompt": "p1",
     "gold": [{"component": "x", "reason": "cpu"}]},
    {"id": "b", "benchmark": "rcaeval", "split": "eval_in_dist", "prompt": "p2",
     "gold": [{"component": "y", "reason": "mem"}]},
    {"id": "c", "benchmark": "rcaeval", "split": "eval_heldout_system", "prompt": "p3",
     "gold": [{"component": "z", "reason": "loss"}]},
]

ANSWERS = {
    "p1": "ROOT_CAUSE_COMPONENT: x\nFAULT_TYPE: cpu",
    "p2": "ROOT_CAUSE_COMPONENT: y\nFAULT_TYPE: cpu",
    "p3": "no idea",
}


def fake_generate(prompts):
    return [ANSWERS[p] for p in prompts]


def test_report_per_split_and_headline():
    report, rows = evaluate(ITEMS, fake_generate)
    ind = report["rcaeval/eval_in_dist"]
    assert ind == {"n": 2, "mean_score": 0.75, "strict": 0.5, "format_ok": 1.0, "truncated": 0.0}
    held = report["rcaeval/eval_heldout_system"]
    assert held["format_ok"] == 0.0 and held["mean_score"] == -0.2
    assert abs(report["headline_strict"] - 1 / 3) < 1e-9
    assert [r["id"] for r in rows] == ["a", "b", "c"]


def test_load_items_from_dir(tmp_path):
    (tmp_path / "x.jsonl").write_text("\n".join(json.dumps(i) for i in ITEMS) + "\n")
    assert [i["id"] for i in load_items([str(tmp_path)])] == ["a", "b", "c"]


def test_truncation_is_reported_and_rescore_reapplies_scorer():
    from inkling_sre.eval.run_eval import rescore

    def gen(prompts):
        cut = {"completion": "", "truncated": True, "completion_tokens": 4096}
        done = {"completion": "ROOT_CAUSE_COMPONENT: x\nFAULT_TYPE: cpu", "truncated": False,
                "completion_tokens": 50}
        return [cut] + [done] * (len(prompts) - 1)

    report, rows = evaluate(ITEMS, gen)
    assert report["rcaeval/eval_in_dist"]["truncated"] == 0.5
    assert rows[0]["completion_tokens"] == 4096 and rows[0]["format_ok"] is False
    report2, rows2 = rescore(ITEMS, rows)
    assert report2 == report and [r["score"] for r in rows2] == [r["score"] for r in rows]
