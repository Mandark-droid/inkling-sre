import json

import pytest

from inkling_sre import publish


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def item(i, text, **kw):
    return {"id": i, "benchmark": "rcaeval", "prompt": text, **kw}


WORDS = " ".join(f"w{i}" for i in range(40))


def test_dataset_stages_card_and_files(tmp_path):
    tr = write(tmp_path / "tr.jsonl", [item("a", "alpha " + WORDS), item("b", "beta " + WORDS[::-1])])
    ev = write(tmp_path / "ev.jsonl", [item("c", "something else entirely about cart latency")])
    it = write(tmp_path / "it.jsonl", [{"id": "x", "messages": [{"role": "user", "content": "q"}],
                                       "license": "apache-2.0", "task_type": "fault_classification"}])
    stage = tmp_path / "stage"
    publish.main(["dataset", "--stage", str(stage), "--code_url", "https://example.org/code",
                  "--add", f"train_items={tr}", f"itbench_sft={it}", f"eval_in_dist={ev}"])
    assert sorted(p.name for p in (stage / "data").iterdir()) == ["eval_in_dist.jsonl", "itbench_sft.jsonl",
                                                                  "train_items.jsonl"]
    card = (stage / "README.md").read_text(encoding="utf-8")
    assert "config_name: eval_in_dist" in card and "| `train_items` | train | 2 |" in card
    assert "| `eval_in_dist` | eval | 1 |" in card


def test_dataset_refuses_leak_and_bad_license(tmp_path):
    tr = write(tmp_path / "tr.jsonl", [item("a", WORDS), {"id": "x", "messages": [], "license": "cc-by-nc-4.0"}])
    ev = write(tmp_path / "ev.jsonl", [item("e", WORDS)])
    with pytest.raises(SystemExit) as e:
        publish.main(["dataset", "--stage", str(tmp_path / "s"), "--code_url", "u",
                      "--add", f"train={tr}", f"eval={ev}"])
    assert e.value.code == 1
    assert not (tmp_path / "s").exists()
    problems = publish.dataset_checks({"train": publish.read_jsonl(tmp_path / "tr.jsonl"),
                                       "eval": publish.read_jsonl(tmp_path / "ev.jsonl")}, {"apache-2.0"}, 0.6)
    assert any("license" in p for p in problems) and any("jaccard" in p for p in problems)


def test_dataset_derived_rows_extra_files_and_notes(tmp_path):
    tr = write(tmp_path / "tr.jsonl", [item("a", "alpha " + WORDS)])
    ev = write(tmp_path / "ev.jsonl", [item("c", "something else entirely about cart latency")])
    sft = write(tmp_path / "sft.jsonl", [{"item_id": "a", "messages": [{"role": "user", "content": "alpha " + WORDS}]}])
    lab = tmp_path / "lab.jsonl"
    lab.write_text("{}\n", encoding="utf-8")
    notes = tmp_path / "n.md"
    notes.write_text("## Teacher rows\nsix teachers\n", encoding="utf-8")
    stage = tmp_path / "stage"
    publish.main(["dataset", "--stage", str(stage), "--code_url", "u", "--add", f"train_items={tr}",
                  f"sft_teacher={sft}", f"eval_x={ev}", "--extra", f"labels/l.jsonl={lab}", "--notes", str(notes)])
    assert (stage / "labels" / "l.jsonl").exists() and "## Teacher rows" in (stage / "README.md").read_text("utf-8")
    bad = [{"item_id": "c", "messages": [{"role": "user", "content": "zz"}]}]
    assert any("eval item c" in p for p in publish.dataset_checks(
        {"sft": bad, "eval_x": publish.read_jsonl(tmp_path / "ev.jsonl")}, {"mit"}, 0.6))


def test_both_cards_say_which_competition_they_are_for():
    results = {"model": "m/base", "headline_strict": (0.5, 0.0), "groups": {}, "n_items": 2, "seeds": [0],
               "params": {}}
    said = "for the White Circle Halo Competition"
    assert said in publish.dataset_card({}, "c")
    assert said in publish.model_card(results, results, "https://huggingface.co/datasets/u/d", "c")


def report(tmp_path, name, backend, seed, strict):
    rep = {"backend": backend, "seed": seed, "model": "m/base", "adapter": None, "n_items": 2,
           "params": {"max_new_tokens": 4096, "temperature": 0.6}, "headline_strict": strict,
           "rcaeval/eval_in_dist": {"n": 2, "strict": strict, "mean_score": strict, "format_ok": 1.0,
                                    "truncated": 0.0}}
    p = tmp_path / name
    p.write_text(json.dumps({"report": rep, "rows": []}), encoding="utf-8")
    return str(p)


def test_model_card_from_results(tmp_path):
    (tmp_path / "ad").mkdir()
    (tmp_path / "ad" / "adapter_config.json").write_text("{}")
    base = [report(tmp_path, f"b{s}.json", "transformers", s, 0.25) for s in range(3)]
    ours = [report(tmp_path, f"o{s}.json", "transformers", s, x) for s, x in enumerate((0.5, 0.5, 1.0))]
    stage = tmp_path / "stage"
    publish.main(["model", "--stage", str(stage), "--adapter", str(tmp_path / "ad"), "--code_url", "c",
                  "--dataset_url", "https://huggingface.co/datasets/u/d", "--base", *base, "--ours", *ours])
    card = (stage / "README.md").read_text(encoding="utf-8")
    assert (stage / "adapter_config.json").exists()
    assert "| 25.0 ± 0.0 | 66.7 ± 23.6 |" in card
    assert "| rcaeval/eval_in_dist | 2 | 25.0 | 66.7 |" in card and "- u/d" in card


def test_model_card_refuses_other_backend(tmp_path):
    (tmp_path / "ad").mkdir()
    b = report(tmp_path, "b.json", "openai", 0, 0.3)
    with pytest.raises(SystemExit, match="backend"):
        publish.main(["model", "--stage", str(tmp_path / "s"), "--adapter", str(tmp_path / "ad"), "--code_url", "c",
                      "--dataset_url", "d", "--base", b, "--ours", b])
