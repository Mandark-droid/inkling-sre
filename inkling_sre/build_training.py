"""Turn scored samples into Halo training files.

SFT (`sft`): one conversation per kept teacher sample, plus the filtered ITBench rows.
    python -m inkling_sre.build_training sft --items <train items jsonl>... --samples <samples jsonl>...
        [--itbench <itbench jsonl>] --out <sft jsonl> [--per_item 2]
  Keeps samples that score strict (1.0) and finished normally, at most --per_item distinct ones per item. The user
  turn is the item prompt exactly as the eval sends it (no system turn), the assistant turn the teacher's answer.

Offline GRPO (`grpo`): one row per item, every sample of the item as a completion, our score as its reward.
    python -m inkling_sre.build_training grpo --items ... --samples ... --out <grpo jsonl>
        [--whitecircle <Halo-scored jsonl> --wc_weight 0.25] [--keep_flat]
  `prompt`/`completions`/`rewards` as scripts/training/grpo/offline.py reads them. Each completion is the whole model
  turn the policy sampled, its thinking as `reasoning_content` beside the answer, so the template renders back exactly
  the sampled tokens: samples must come from `gen_teacher.py --raw --no_system`. A sample whose turn does not split
  exactly (`turn_ok` false) or that hit the token limit is dropped, as no rendering reproduces it. Groups whose
  rewards are all equal carry no signal and are dropped unless --keep_flat. With --whitecircle, the White Circle score that
  scripts/before_training/score_offline_grpo.py wrote for the same rows is added: reward = task + wc_weight * wc.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REASONING_EFFORT = "low"  # the level the eval runs at (inkling_sre/eval/run_eval.py); Halo's reasoning_effort_field


def read_jsonl(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def build_sft(items: list[dict], samples: list[dict], itbench: list[dict], per_item: int) -> list[dict]:
    by_id = {it["id"]: it for it in items}
    rows, seen, count = [], set(), {}
    for s in sorted(samples, key=lambda s: (s["item_id"], s["sample"])):
        it = by_id.get(s["item_id"])
        if it is None or it["split"] != "train" or not s["strict"] or s.get("finish_reason") not in (None, "stop"):
            continue
        text = s["completion"].strip()
        if (s["item_id"], text) in seen or count.get(s["item_id"], 0) >= per_item:
            continue
        seen.add((s["item_id"], text))
        count[s["item_id"]] = count.get(s["item_id"], 0) + 1
        rows.append({
            "messages": [{"role": "user", "content": it["prompt"]}, {"role": "assistant", "content": text}],
            "reasoning_effort": REASONING_EFFORT,
            "source": f"{it['source']} / teacher {s.get('provider')}: {s.get('model')}",
            "item_id": s["item_id"],
        })
    for r in itbench:
        rows.append({"messages": r["messages"], "reasoning_effort": REASONING_EFFORT,
                     "source": f"ITBench ({r['source']})", "item_id": r["id"]})
    return rows


def build_grpo(items: list[dict], samples: list[dict], keep_flat: bool) -> list[dict]:
    by_id = {it["id"]: it for it in items}
    groups: dict[str, list[dict]] = {}
    for s in samples:
        if "raw" not in s:
            raise ValueError(f"sample {s['item_id']}/{s['sample']} has no raw turn: sample the policy with --raw")
        if not s["turn_ok"] or s.get("finish_reason") not in (None, "stop"):
            continue
        if s["item_id"] in by_id and by_id[s["item_id"]]["split"] == "train":
            groups.setdefault(s["item_id"], []).append(s)
    rows = []
    for item_id, ss in sorted(groups.items()):
        ss.sort(key=lambda s: s["sample"])
        rewards = [float(s["score"]) for s in ss]
        if len(ss) < 2 or (not keep_flat and len(set(rewards)) == 1):
            continue
        rows.append({
            "id": item_id,
            "prompt": [{"role": "user", "content": by_id[item_id]["prompt"]}],
            "completions": [[{"role": "assistant", "content": s["completion"],
                              **({"reasoning_content": s["reasoning"]} if s["reasoning"] else {})}] for s in ss],
            "rewards": rewards,
            "task_rewards": rewards,
            "reasoning_effort": REASONING_EFFORT,
        })
    return rows


def merge_whitecircle(rows: list[dict], scored: list[dict], weight: float) -> list[dict]:
    """`scored` is score_offline_grpo.py's output for the same rows (same order), whose `rewards` are White Circle
    scores in [0, 1]."""
    if len(scored) != len(rows):
        raise ValueError(f"{len(scored)} White Circle rows for {len(rows)} GRPO rows")
    out = []
    for r, w in zip(rows, scored):
        if w["completions"] != r["completions"]:
            raise ValueError(f"row {r['id']}: White Circle row has different completions")
        wc = [float(x) for x in w["rewards"]]
        out.append({**r, "wc_rewards": wc, "rewards": [t + weight * c for t, c in zip(r["task_rewards"], wc)]})
    return out


def write_jsonl(rows: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("sft", "grpo"))
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--itbench")
    ap.add_argument("--per_item", type=int, default=2)
    ap.add_argument("--whitecircle")
    ap.add_argument("--wc_weight", type=float, default=0.25)
    ap.add_argument("--keep_flat", action="store_true")
    args = ap.parse_args(argv)
    items, samples = read_jsonl(args.items), read_jsonl(args.samples)
    if args.kind == "sft":
        rows = build_sft(items, samples, read_jsonl([args.itbench]) if args.itbench else [], args.per_item)
    else:
        rows = build_grpo(items, samples, args.keep_flat)
        if args.whitecircle:
            rows = merge_whitecircle(rows, read_jsonl([args.whitecircle]), args.wc_weight)
    write_jsonl(rows, args.out)
    print(args.kind, len(rows), "rows ->", args.out)


if __name__ == "__main__":
    main()
