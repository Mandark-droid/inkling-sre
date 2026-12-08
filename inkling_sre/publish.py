"""Stage the dataset and model repos for the Hugging Face Hub: files, a card, and checks. Uploads only with --push.

    python -m inkling_sre.publish dataset --stage <dir> --add <subset>=<jsonl>... [--extra <dest>=<file>...]
                                          [--notes <markdown>] [--push --repo <user>/<name> [--public_ok]]
    python -m inkling_sre.publish model --stage <dir> --adapter <dir> --base <results.json>... --ours <results.json>...
                                        [--push --repo <user>/<name>]

Subsets whose name starts with `eval` are eval data, every other subset is training data. The dataset command
refuses to stage when:
- a training row has an eval id, or a near-duplicate eval prompt (`dedupe.check`);
- a row carries a `license` field outside --licenses (ITBench-derived rows are kept only under apache-2.0);
- two subsets share a row `id` (derived rows, such as SFT rows, point at their item by `item_id`, which may repeat).
--extra copies further files (e.g. labels) into the repo without making them subsets; --notes appends a section to
the card.
The model command takes eval result files written by `run_eval.py`, all from one backend (--backend: transformers, the
judged path, by default; vllm for runs served with the adapter as an exact LoRA on one server), and states the backend
on the card. It reports mean and spread over seeds; nothing is typed in by hand. --notes appends a section.

--push creates the repo private (never public) and uploads the staged folder. Scan the staged folder before
making anything public. Uploading into a repo that is already public needs --public_ok (an explicit opt-in).
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path

from .dedupe import check

SOURCES = """\
| Source | Used for | Licence and credit |
|---|---|---|
| [RCAEval](https://huggingface.co/datasets/phamquiluan/RCAEval) (Pham et al., WWW 2025 companion) | train + eval items | MIT |
| [OpenRCA](https://github.com/microsoft/OpenRCA) (Xu et al., ICLR 2025) | train + eval items | code MIT; data as published by its authors |
| [ORCA-bench](https://github.com/ORCA-bench/ORCA-bench) (arXiv 2607.28545) | training items only | code Apache-2.0; data as published by its authors |
| [ITBench](https://github.com/IBM/ITBench) (IBM) derived rows | SFT only | rows under apache-2.0 only, per-row `license` field |

The ITBench-derived rows were regenerated with open-weight models; each row's `generator` field names the model.
"""


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def is_eval(subset: str) -> bool:
    return subset.startswith("eval")


def dataset_checks(subsets: dict[str, list[dict]], licenses: set[str], threshold: float) -> list[str]:
    problems = []
    seen: dict[str, str] = {}
    for name, rows in subsets.items():
        for r in rows:
            rid = r.get("id")
            if rid is not None:
                if rid in seen and seen[rid] != name:
                    problems.append(f"id {rid} in both {seen[rid]} and {name}")
                seen.setdefault(rid, name)
            lic = r.get("license")
            if lic is not None and str(lic).lower() not in licenses:
                problems.append(f"{name}: row {rid} has license {lic!r}")
    ev = [r for n, rows in subsets.items() if is_eval(n) for r in rows]
    tr = [r for n, rows in subsets.items() if not is_eval(n) for r in rows]
    ev_ids = {r.get("id") for r in ev} - {None}
    problems += [f"training row points at eval item {r['item_id']}" for r in tr if r.get("item_id") in ev_ids]
    if ev and tr:
        problems += check(ev, tr, threshold)
    return problems


def describe(rows: list[dict]) -> str:
    keys = ("benchmark", "system", "task_type")
    for key in keys:
        if any(key in r for r in rows):
            c = Counter(str(r.get(key, "-")) for r in rows)
            return f"{key}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
    return ""


def dataset_card(subsets: dict[str, list[dict]], code_url: str, notes: str = "") -> str:
    configs = "\n".join(f"- config_name: {n}\n  data_files: data/{n}.jsonl" for n in subsets)
    table = "\n".join(f"| `{n}` | {'eval' if is_eval(n) else 'train'} | {len(rows)} | {describe(rows)} |"
                      for n, rows in subsets.items())
    return f"""---
license: other
license_name: per-source
task_categories:
- text-generation
language:
- en
tags:
- sre
- root-cause-analysis
- aiops
- reinforcement-learning
configs:
{configs}
---

# inkling-sre data

This dataset is for the White Circle Halo Competition (track `ft-inkling`).

Root-cause analysis of microservice incidents, built to post-train Inkling-2-Mini with Halo. Each item is one
incident: a compact, deterministic digest of the telemetry around it, the candidate components and the allowed
fault labels. The answer is a fixed block (`ROOT_CAUSE_COMPONENT`, `FAULT_TYPE`, and `ROOT_CAUSE_TIME` where the
OpenRCA task asks for it), scored exactly by `reward.py` in the code repository: no judge.

Code, splits and the generating scripts: {code_url}

## Subsets

| Subset | Role | Rows | Breakdown |
|---|---|---|---|
{table}

Train and eval never share an incident: RCAEval splits by (system, service, fault) group, OpenRCA by failures that
share a record, and whole systems are held out for eval (RCAEval Train Ticket, OpenRCA Market). Every training
subset was checked against every eval subset (ids, and word 8-gram Jaccard below 0.6) before upload.

## Sources

{SOURCES}
Each source keeps its own licence; cite the original work when you use its part of this data.
{notes}"""


def summarize(paths: list[str], backend: str = "transformers") -> dict:
    reports = []
    for p in paths:
        rep = json.loads(Path(p).read_text(encoding="utf-8"))["report"]
        got = "vllm" if rep.get("backend") == "openai" else rep.get("backend")
        if got != backend:
            raise SystemExit(f"{p}: backend {rep.get('backend')!r}; this card reports {backend} runs only")
        reports.append(rep)
    keys = sorted({k for r in reports for k, v in r.items() if isinstance(v, dict) and "strict" in v})
    out = {"seeds": [r.get("seed") for r in reports], "model": reports[0].get("model"),
           "adapter": reports[0].get("adapter"), "params": reports[0].get("params")}
    vals = [r["headline_strict"] for r in reports]
    out["headline_strict"] = (statistics.mean(vals), statistics.pstdev(vals))
    out["n_items"] = reports[0]["n_items"]
    out["groups"] = {k: (statistics.mean(r[k]["strict"] for r in reports), reports[0][k]["n"]) for k in keys}
    return out


def model_card(base: dict, ours: dict, dataset_url: str, code_url: str, backend: str = "transformers",
               notes: str = "") -> str:
    def pct(x: float) -> str:
        return f"{100 * x:.1f}"

    rows = "\n".join(f"| {k} | {n} | {pct(base['groups'].get(k, (float('nan'),))[0])} | {pct(v)} |"
                     for k, (v, n) in ours["groups"].items())
    bm, bs = base["headline_strict"]
    om, os_ = ours["headline_strict"]
    return f"""---
base_model: {base['model']}
library_name: peft
tags:
- sre
- root-cause-analysis
- halo
datasets:
- {dataset_url.rsplit('/datasets/', 1)[-1]}
---

# inkling-sre: Inkling-2-Mini post-trained for incident root-cause analysis

This model is for the White Circle Halo Competition (track `ft-inkling`).

A LoRA adapter (attention projections) for `{base['model']}`, trained with Halo by self-distillation SFT: the base
model's own correct answers, sampled with a fault-signature guide in the prompt and trained without it.
Code: {code_url}. Data: {dataset_url}.

## Results

Strict accuracy: an item counts only when every field it asks for is right (RCAEval: service and fault type;
OpenRCA: every scoring point, as OpenRCA's own `evaluate.py` counts them). This is this project's metric, not
RCAEval's AC@k. {ours['n_items']} eval items, seeds {ours['seeds']}, `reasoning_effort=low`, up to
{ours['params'].get('max_new_tokens')} new tokens, temperature {ours['params'].get('temperature')}, backend {backend}
(base and adapter served by the same engine).

| | Base | This adapter |
|---|---|---|
| Headline strict accuracy (%) | {pct(bm)} ± {pct(bs)} | {pct(om)} ± {pct(os_)} |

| Benchmark/split | Items | Base strict (%) | Adapter strict (%) |
|---|---|---|---|
{rows}

`heldout_system` splits are systems never seen in training (RCAEval Train Ticket, OpenRCA Market).

Reproduce: `bash inkling_sre/eval/run_eval.sh {base['model']} <seed> [adapter]` from the code repository.

## Training data sources

{SOURCES}
{notes}"""


def push(stage: Path, repo: str, repo_type: str, public_ok: bool = False) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    info = api.repo_info(repo, repo_type=repo_type)
    if not info.private and not public_ok:
        raise SystemExit(f"{repo} already exists and is public; pass --public_ok to upload into it")
    api.upload_folder(folder_path=str(stage), repo_id=repo, repo_type=repo_type)
    print(f"uploaded {stage} to {repo_type} {repo} ({'private' if info.private else 'PUBLIC'})")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="kind", required=True)
    d = sub.add_parser("dataset")
    d.add_argument("--add", nargs="+", required=True, metavar="SUBSET=JSONL")
    d.add_argument("--licenses", default="apache-2.0,mit")
    d.add_argument("--threshold", type=float, default=0.6)
    d.add_argument("--extra", nargs="*", default=[], metavar="DEST=FILE", help="more files, not subsets")
    d.add_argument("--notes", help="markdown file appended to the card")
    m = sub.add_parser("model")
    m.add_argument("--adapter", required=True)
    m.add_argument("--base", nargs="+", required=True, help="run_eval result files of the base model")
    m.add_argument("--ours", nargs="+", required=True, help="run_eval result files of the adapter")
    m.add_argument("--dataset_url", required=True)
    m.add_argument("--backend", default="transformers", choices=("transformers", "vllm"))
    m.add_argument("--base_model", default="thinkingmachines/Inkling-2-Mini")
    m.add_argument("--notes", help="markdown file appended to the card")
    for p in (d, m):
        p.add_argument("--stage", required=True)
        p.add_argument("--code_url", required=True)
        p.add_argument("--repo")
        p.add_argument("--push", action="store_true", help="upload the staged folder (private repo)")
        p.add_argument("--public_ok", action="store_true", help="allow uploading into a repo that is already public")
    args = ap.parse_args(argv)

    stage = Path(args.stage)
    if stage.exists():
        shutil.rmtree(stage)
    if args.kind == "dataset":
        subsets = {}
        for spec in args.add:
            name, _, path = spec.partition("=")
            if not path or name in subsets:
                raise SystemExit(f"bad or repeated --add {spec!r}")
            subsets[name] = read_jsonl(Path(path))
        problems = dataset_checks(subsets, set(args.licenses.lower().split(",")), args.threshold)
        if problems:
            print(f"{len(problems)} problems, nothing staged:")
            for p in problems[:50]:
                print(" ", p)
            sys.exit(1)
        (stage / "data").mkdir(parents=True)
        for name, spec in zip(subsets, args.add):
            shutil.copyfile(spec.partition("=")[2], stage / "data" / f"{name}.jsonl")
        for spec in args.extra:
            dest, _, src = spec.partition("=")
            if not src or dest.startswith(("/", "..")) or dest == "README.md":
                raise SystemExit(f"bad --extra {spec!r}")
            (stage / dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, stage / dest)
        notes = "\n" + Path(args.notes).read_text(encoding="utf-8") if args.notes else ""
        (stage / "README.md").write_text(dataset_card(subsets, args.code_url, notes), encoding="utf-8", newline="\n")
        repo_type = "dataset"
        print(f"staged {sum(map(len, subsets.values()))} rows in {len(subsets)} subsets at {stage}")
    else:
        base, ours = summarize(args.base, args.backend), summarize(args.ours, args.backend)
        base["model"] = args.base_model  # a served run records its served name, not the Hub id
        if base["n_items"] != ours["n_items"]:
            raise SystemExit(f"base scored {base['n_items']} items, ours {ours['n_items']}: not comparable")
        shutil.copytree(args.adapter, stage)
        notes = "\n" + Path(args.notes).read_text(encoding="utf-8") if args.notes else ""
        (stage / "README.md").write_text(model_card(base, ours, args.dataset_url, args.code_url, args.backend, notes),
                                         encoding="utf-8", newline="\n")
        repo_type = "model"
        print(f"staged adapter and card at {stage}")
    if args.push:
        if not args.repo:
            raise SystemExit("--push needs --repo")
        push(stage, args.repo, repo_type, args.public_ok)
    else:
        print("dry run: nothing uploaded")


if __name__ == "__main__":
    main()
