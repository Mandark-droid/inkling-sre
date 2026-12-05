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


def test_length_batches_cover_every_prompt_once_and_keep_long_prompts_small():
    from inkling_sre.eval.run_eval import length_batches
    lengths = [100, 3000, 200, 100, 6000, 150, 3000]
    batches = length_batches(lengths, batch_size=3, max_prefill=2 * 3000 ** 2)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    assert all(len(b) <= 3 and len(b) * max(lengths[i] for i in b) ** 2 <= 2 * 3000 ** 2 or len(b) == 1
               for b in batches)
    assert [lengths[b[0]] for b in batches] == sorted((lengths[b[0]] for b in batches), reverse=True)
    assert [len(b) for b in batches] == [1, 2, 3, 1]


def test_ids_selects_a_fixed_subset(tmp_path):
    from pathlib import Path
    from inkling_sre.eval import run_eval as re_
    ids = Path("inkling_sre/data/eval_subsets/stratified100.txt").read_text(encoding="utf-8").split()
    items = re_.load_items(["inkling_sre/data/eval"])
    assert len(ids) == len(set(ids)) == 100 and set(ids) <= {it["id"] for it in items}
    bad = tmp_path / "bad.txt"
    bad.write_text("no-such-item\n", encoding="utf-8")
    import pytest as _pytest
    with _pytest.raises(SystemExit):
        re_.main(["--data", "inkling_sre/data/eval", "--model", "x", "--ids", str(bad), "--rescore", "unused.json"])


def test_compare_is_paired_by_item_and_averages_seeds(tmp_path):
    import json

    from inkling_sre.eval.compare import compare

    def write(name, strict):
        rows = [{"id": f"rcaeval-{i}", "strict": s, "truncated": False} for i, s in enumerate(strict)]
        p = tmp_path / name
        p.write_text(json.dumps({"rows": rows}), encoding="utf-8")
        return str(p)
    base = [write("b0", [1, 0, 0, 0]), write("b1", [1, 0, 0, 0])]
    ours = [write("o0", [1, 1, 0, 0]), write("o1", [1, 0, 0, 0])]
    r = compare(ours, base, resamples=200)
    assert r["diff_points"] == 12.5 and r["base"] == 0.25
    assert r["ci95_points"][0] <= 12.5 <= r["ci95_points"][1]
    assert r["by_benchmark"]["rcaeval"]["items"] == 4
