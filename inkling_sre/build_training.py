"""Turn scored samples into Halo training files.

SFT (`sft`): one conversation per kept teacher sample, plus the filtered ITBench rows.
    python -m inkling_sre.build_training sft --items <train items jsonl>... --samples <samples jsonl>...
        [--itbench <itbench jsonl> --itbench_cap 400 --itbench_types fault_classification,fault_symptoms]
        --out <sft jsonl> [--per_item 2] [--no_thinking]
  Keeps samples that score strict (1.0) and finished normally, at most --per_item distinct ones per item. The user
  turn is the item prompt exactly as the eval sends it (no system turn), the assistant turn the teacher's answer with
  the teacher's thinking as `reasoning_content` (trained as Inkling's thinking segment since Halo db5cca3f); samples
  with no thinking are left out. --no_thinking keeps the visible answer only. ITBench rows: only the given task
  types, a fixed-seed sample of at most --itbench_cap. --max_total_tokens drops samples whose prompt + completion (the
  teacher's own token count) would not fit the SFT max_length with a margin, so none is cut off in training.
  --drop_labels drops rows a labeler (label.py) marked ok=false; a flagged teacher answer is passed over, so the
  item's next strict answer can take its place (label the new rows and rebuild until none are unlabeled).

Offline GRPO (`grpo`): one row per item, every sample of the item as a completion, our score as its reward.
    python -m inkling_sre.build_training grpo --items ... --samples ... --out <grpo jsonl>
        [--reward v2 [--wc_graded <wc_grade.py out> --wc_policies <id>...]]
        [--whitecircle <Halo-scored jsonl> --wc_weight 0.25] [--keep_flat]
  `prompt`/`completions`/`rewards` as scripts/training/grpo/offline.py reads them. Each completion is the whole model
  turn the policy sampled, its thinking as `reasoning_content` beside the answer, so the template renders back exactly
  the sampled tokens: samples must come from `gen_teacher.py --raw --no_system`. A sample whose turn does not split
  exactly (`turn_ok` false) or that hit the token limit is dropped, as no rendering reproduces it. Groups whose
  rewards are all equal carry no signal and are dropped unless --keep_flat. With --whitecircle, the White Circle score that
  scripts/before_training/score_offline_grpo.py wrote for the same rows is added: reward = task + wc_weight * wc.

DPO (`dpo`): preference pairs from the policy's own whole turns (build_dpo below), for scripts/training/preference/dpo.py.
    python -m inkling_sre.build_training dpo --items ... --samples <policy samples> --out <dpo jsonl>
        [--max_total_tokens 7000] [--meta_out <pairs meta>] [--longest 8] [--drops_out <json>]

Item pick (`pick`): train items to sample a policy on, capped per benchmark, items with mixed earlier outcomes first.
    python -m inkling_sre.build_training pick --items ... --samples <earlier samples> --caps rcaeval=417 --out <items>
"""

from __future__ import annotations

import argparse
import json
import random
import zlib
from collections import Counter
from pathlib import Path

from inkling_sre import quality

REASONING_EFFORT = "low"  # the level the eval runs at (inkling_sre/eval/run_eval.py); Halo's reasoning_effort_field


def read_jsonl(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def label_key(r: dict) -> str:
    """The id label.py writes for a row: ITBench rows by their id, teacher rows by item and answer text (an item can
    keep two answers), so labels follow the rows through rebuilds."""
    rid = r.get("item_id") or r["id"]
    if str(rid).startswith("itbench"):
        return str(rid)
    answer = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
    return f"{rid}#{zlib.crc32(answer.strip().encode()):08x}"


def drop_flagged(rows: list[dict], labels: list[dict]) -> tuple[list[dict], int]:
    """Drop rows a labeler marked ok=false (unparsed labels, ok null, drop nothing)."""
    bad = {l["id"] for l in labels if l.get("ok") is False}
    kept = [r for r in rows if label_key(r) not in bad]
    return kept, len(rows) - len(kept)


def select_itbench(rows: list[dict], types: set[str], cap: int, seed: int = 0) -> list[dict]:
    pool = sorted((r for r in rows if r.get("task_type") in types), key=lambda r: r["id"])
    return pool if len(pool) <= cap else sorted(random.Random(seed).sample(pool, cap), key=lambda r: r["id"])


def teacher_pass_rates(samples: list[dict]) -> dict[str, float]:
    """Per item, the fraction of finished teacher samples that score strict."""
    done: dict[str, list[bool]] = {}
    for s in samples:
        if s.get("finish_reason") in (None, "stop"):
            done.setdefault(s["item_id"], []).append(bool(s["strict"]))
    return {k: sum(v) / len(v) for k, v in done.items()}


def build_sft(items: list[dict], samples: list[dict], itbench: list[dict], per_item: int,
              thinking: bool = True, max_total_tokens: int | None = None, flagged: set[str] = frozenset(),
              max_completion_tokens: int | None = None, count_tokens=None, labeled: set[str] | None = None,
              select: str = "first", quality_vocab: dict | None = None, drops: Counter | None = None,
              second_below: float = 0.5, second_ratio: float = 1.3) -> list[dict]:
    """select="first": per item the first strict answers in a teacher order fixed per item. select="shortest" (D8):
    the answer with the fewest student tokens (thinking + answer); a second one only on items the teachers solve less
    than `second_below` of the time and only if it is at most `second_ratio` times as long. quality_vocab applies the
    answer and grounding checks (inkling_sre/quality.py); every drop reason is counted in `drops`."""
    by_id = {it["id"]: it for it in items}
    drops = drops if drops is not None else Counter()
    rates = teacher_pass_rates(samples)
    candidates: dict[str, list[tuple]] = {}
    seen = set()
    # per item: sample 0 of every teacher before any sample 1, teachers in an order that varies by item (fixed by a
    # hash), so the kept answers spread over the teachers instead of favouring one
    order = lambda s: (s["item_id"], s["sample"], zlib.crc32(f"{s['item_id']}|{s.get('model', '')}".encode()))
    for s in sorted(samples, key=order):
        it = by_id.get(s["item_id"])
        if it is None or it["split"] != "train" or not s["strict"] or s.get("finish_reason") not in (None, "stop"):
            continue
        reasoning = (s.get("reasoning") or "").strip()
        if thinking and not reasoning:
            drops["no_thinking"] += 1
            continue
        u = s.get("usage") or {}
        if max_total_tokens and u.get("prompt_tokens", 0) + u.get("completion_tokens", 0) > max_total_tokens:
            drops["over_max_total_tokens"] += 1
            continue
        text = s["completion"].strip()
        if (s["item_id"], text) in seen:
            continue
        seen.add((s["item_id"], text))
        if quality_vocab is not None:
            reasons = quality.check(it, s, quality_vocab)
            if reasons:
                drops.update(reasons)
                continue
        # the trained turn (thinking + answer) must fit the eval's generation limit, or the model learns answers the
        # eval would cut; counted with the student's tokenizer, since teachers' usage counts use their own
        n_tokens = None
        if count_tokens:
            n_tokens = count_tokens(reasoning if thinking else "") + count_tokens(text)
        if max_completion_tokens and n_tokens > max_completion_tokens:
            drops["over_completion_tokens"] += 1
            continue
        key = f"{s['item_id']}#{zlib.crc32(text.encode()):08x}"  # label_key of the row it would make
        if key in flagged:
            drops["judge_flagged"] += 1
            continue
        if labeled is not None and key not in labeled:
            drops["not_labeled"] += 1
            continue
        candidates.setdefault(s["item_id"], []).append((n_tokens, s, text, reasoning))

    rows = []
    for item_id, cands in candidates.items():
        if select == "shortest":
            cands = sorted(cands, key=lambda c: c[0])
            keep = cands[:1]
            if per_item >= 2 and len(cands) > 1 and rates.get(item_id, 0) < second_below \
                    and cands[1][0] <= second_ratio * cands[0][0]:
                keep.append(cands[1])
        else:
            keep = cands[:per_item]
        drops["not_selected"] += len(cands) - len(keep)
        it = by_id[item_id]
        for _, s, text, reasoning in keep:
            rows.append({
                "messages": [{"role": "user", "content": it["prompt"]},
                             {"role": "assistant", "content": text,
                              **({"reasoning_content": reasoning} if thinking else {})}],
                "reasoning_effort": REASONING_EFFORT,
                "source": f"{it['source']} / teacher {s.get('provider')}: {s.get('model')}",
                "item_id": s["item_id"],
            })
    for r in itbench:
        rows.append({"messages": r["messages"], "reasoning_effort": REASONING_EFFORT,
                     "source": f"ITBench ({r['source']})", "item_id": r["id"]})
    return rows


def wc_key(s: dict) -> str:
    """A sample's key in inkling_sre/wc_grade.py's output."""
    return f"{s['item_id']}#{s.get('model', '')}#{s['sample']}"


def build_grpo(items: list[dict], samples: list[dict], keep_flat: bool, reward: str = "score",
               wc: dict[str, dict[str, bool]] | None = None, wc_policies: list[str] | None = None,
               drops: Counter | None = None) -> list[dict]:
    """reward "score": the exact per-field score (partial credit). "strict": 1 for a strictly correct answer, else 0,
    so no wrong answer is pushed up and a group without a correct answer is flat (dropped unless keep_flat). "v2": inkling_sre/grpo_reward.py's completion reward (length cap set
    by the group's own strict rate, format and grounding penalties), which needs each sample's completion token count
    (`usage.completion_tokens`) and items carrying their prompts. With `wc` (wc_grade.py verdicts: sample key ->
    policy -> violated) and `wc_policies`, v2 adds the White Circle process term to strict-correct samples, with the
    per-group rubric dropout; a group whose strict sample has no verdict is dropped (counted in `drops`), so every
    correct answer in a kept group is judged on the same terms."""
    by_id = {it["id"]: it for it in items}
    drops = drops if drops is not None else Counter()
    if wc is not None and (reward != "v2" or not wc_policies):
        raise ValueError("White Circle verdicts need reward v2 and the policy ids")
    if reward == "v2":
        from inkling_sre.grpo_reward import group_rewards
        vocab = quality.component_vocabulary(items)
    groups: dict[str, list[dict]] = {}
    for s in samples:
        if "raw" not in s:
            raise ValueError(f"sample {s['item_id']}/{s['sample']} has no raw turn: sample the policy with --raw")
        if not s["turn_ok"] or s.get("finish_reason") not in (None, "stop"):
            continue
        if s.get("guide"):
            # a turn sampled with a guide in the prompt trains on the plain prompt: references to the guide go, and a
            # turn that still names it is dropped (selfdistill.py's rules)
            from inkling_sre.selfdistill import GUIDE_WORDS, scrub_refs
            s = {**s, "reasoning": scrub_refs(s.get("reasoning") or "").strip()}
            if not s["reasoning"] or GUIDE_WORDS.search(s["reasoning"] + "\n" + s["completion"]):
                drops["guided turn names the guide"] += 1
                continue
        if s["item_id"] in by_id and by_id[s["item_id"]]["split"] == "train":
            groups.setdefault(s["item_id"], []).append(s)
    rows = []
    for item_id, ss in sorted(groups.items()):
        ss.sort(key=lambda s: s["sample"])
        rewards = [float(bool(s["strict"])) if reward == "strict" else float(s["score"]) for s in ss]
        if reward == "v2":
            rate = sum(bool(s["strict"]) for s in ss) / len(ss)
            flags = None
            if wc is not None:
                flags = [wc.get(wc_key(s)) if s["strict"] else None for s in ss]
                if any(s["strict"] and f is None for s, f in zip(ss, flags)):
                    drops["strict sample without a White Circle verdict"] += 1
                    continue
            rewards = [r["reward"] for r in group_rewards(
                by_id[item_id], [s["completion"] for s in ss], [s["usage"]["completion_tokens"] for s in ss], rate,
                wc_flags=flags, policies=wc_policies if wc is not None else None, vocabulary=vocab)]
        if len(ss) < 2 or (not keep_flat and len(set(rewards)) == 1):
            drops["fewer than 2 samples or equal rewards"] += 1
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


def pick_items(items: list[dict], samples: list[dict], caps: dict[str, int]) -> list[dict]:
    """Train items for policy sampling, at most caps[benchmark] each (a benchmark not in caps: all of its items).
    Items an earlier policy got right on some samples and wrong on others come first (they give preference pairs),
    then the rest in a fixed hash order."""
    rate: dict[str, list[bool]] = {}
    for s in samples:
        rate.setdefault(s["item_id"], []).append(bool(s.get("strict")))

    def key(it):
        r = rate.get(it["id"], [])
        mixed = bool(r) and 0 < sum(r) < len(r)
        return (not mixed, zlib.crc32(it["id"].encode()))
    out = []
    for bench in sorted({it["benchmark"] for it in items}):
        pool = sorted((it for it in items if it["benchmark"] == bench and it["split"] == "train"), key=key)
        out += pool[:caps.get(bench, len(pool))]
    return out


def build_dpo(items: list[dict], samples: list[dict], max_total_tokens: int, drops: Counter | None = None
              ) -> tuple[list[dict], list[dict]]:
    """Preference pairs from the policy's own samples (on-policy DPO), up to two per train item, both sides whole
    turns the policy finished (`turn_ok`, finish "stop"): Halo renders a turn closed and drops empty replies, so a turn
    cut at the token limit cannot stand as a rejected answer.
    - right_vs_wrong: chosen = the shortest strict answer, rejected = the longest wrong one;
    - short_vs_long: chosen = the shortest strict answer, rejected = a strict answer at least twice as long (the
      length signal: same verdict, fewer tokens).
    A pair is dropped if prompt + its longer side exceed max_total_tokens (DPO truncates to max_length, which would
    cut the answer). Returns the rows (prompt/chosen/rejected/reasoning_effort only, as the trainer reads them) and
    one metadata row per pair (item, kind, sample ids, token counts)."""
    drops = drops if drops is not None else Counter()
    by_id = {it["id"]: it for it in items}
    groups: dict[str, list[dict]] = {}
    for s in samples:
        if "raw" not in s:
            raise ValueError(f"sample {s['item_id']}/{s['sample']} has no raw turn: sample the policy with --raw")
        if s["item_id"] not in by_id or by_id[s["item_id"]]["split"] != "train":
            drops["not a train item"] += 1
            continue
        if not s.get("turn_ok") or s.get("finish_reason") != "stop":
            drops["unfinished or unsplit turn"] += 1
            continue
        groups.setdefault(s["item_id"], []).append(s)

    def ntok(s):
        return s["usage"]["completion_tokens"]

    def msg(s):
        return [{"role": "assistant", "content": s["completion"],
                 **({"reasoning_content": s["reasoning"]} if s.get("reasoning") else {})}]
    rows, meta = [], []
    for item_id, ss in sorted(groups.items()):
        ss.sort(key=lambda s: (ntok(s), s["sample"]))
        right = [s for s in ss if s["strict"]]
        wrong = [s for s in ss if not s["strict"]]
        pairs = []
        if right and wrong:
            pairs.append(("right_vs_wrong", right[0], max(wrong, key=lambda s: (ntok(s), -s["sample"]))))
        if len(right) >= 2 and ntok(right[-1]) >= 2 * ntok(right[0]):
            pairs.append(("short_vs_long", right[0], right[-1]))
        if not pairs:
            drops["no pair (all wrong, or right answers of similar length)"] += 1
        for kind, c, r in pairs:
            total = max(c["usage"]["prompt_tokens"] + ntok(c), r["usage"]["prompt_tokens"] + ntok(r))
            if total > max_total_tokens:
                drops["pair over max_total_tokens"] += 1
                continue
            rows.append({"prompt": [{"role": "user", "content": by_id[item_id]["prompt"]}], "chosen": msg(c),
                         "rejected": msg(r), "reasoning_effort": REASONING_EFFORT})
            meta.append({"item_id": item_id, "benchmark": by_id[item_id].get("benchmark", ""), "kind": kind,
                         "chosen_sample": c["sample"], "rejected_sample": r["sample"], "chosen_tokens": ntok(c),
                         "rejected_tokens": ntok(r), "total_tokens": total})
    return rows, meta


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
    ap.add_argument("kind", choices=("sft", "grpo", "dpo", "pick"))
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--itbench")
    ap.add_argument("--per_item", type=int, default=2)
    ap.add_argument("--whitecircle")
    ap.add_argument("--wc_weight", type=float, default=0.25)
    ap.add_argument("--keep_flat", action="store_true")
    ap.add_argument("--reward", choices=("score", "strict", "v2"), default="score",
                    help="grpo: the exact score, or grpo_reward.py's reward (length cap, format, grounding)")
    ap.add_argument("--itbench_cap", type=int, default=400)
    ap.add_argument("--itbench_types", default="fault_classification,fault_symptoms")
    ap.add_argument("--no_thinking", action="store_true", help="SFT on the visible answer only")
    ap.add_argument("--drop_labels", nargs="*", default=[], help="label.py outputs; rows marked ok=false are dropped")
    ap.add_argument("--max_total_tokens", type=int, default=7400, help="~90%% of the SFT config's max_length 8192")
    ap.add_argument("--max_completion_tokens", type=int,
                    help="drop answers whose thinking + answer exceed this many student tokens (eval max_new_tokens 4096)")
    ap.add_argument("--labeled_only", action="store_true",
                    help="keep only teacher answers the --drop_labels labeler checked (no unlabeled fill-ins)")
    ap.add_argument("--tokenizer", default="thinkingmachines/Inkling-2-Mini", help="counts --max_completion_tokens")
    ap.add_argument("--select", choices=("first", "shortest"), default="first",
                    help="per item: first strict answers, or the shortest (D8, needs --max_completion_tokens)")
    ap.add_argument("--quality", action="store_true", help="drop answers failing the answer or grounding checks (quality.py)")
    ap.add_argument("--second_below", type=float, default=0.5,
                    help="--select shortest keeps a second answer on items the teachers solve less often than this")
    ap.add_argument("--second_ratio", type=float, default=1.3,
                    help="--select shortest keeps a second answer only if at most this many times the first's length")
    ap.add_argument("--drops_out", help="write the drop reasons (counts) as JSON here")
    ap.add_argument("--meta_out", help="dpo: one metadata row per pair (item, kind, samples, tokens)")
    ap.add_argument("--wc_graded", nargs="*", default=[], help="grpo v2: wc_grade.py outputs (White Circle verdicts)")
    ap.add_argument("--wc_policies", nargs="*", default=[], help="grpo v2: the White Circle policy ids graded")
    ap.add_argument("--caps", default="", help="pick: per-benchmark item caps, e.g. rcaeval=417,cloudopsbench=150")
    ap.add_argument("--longest", type=int, default=0, help="dpo: also write the N longest pairs to <out>.longest.jsonl "
                    "(a memory check before training)")
    args = ap.parse_args(argv)
    items, samples = read_jsonl(args.items), read_jsonl(args.samples)
    if args.kind == "sft":
        itb = select_itbench(read_jsonl([args.itbench]), set(args.itbench_types.split(",")), args.itbench_cap)             if args.itbench else []
        labels = read_jsonl(args.drop_labels) if args.drop_labels else []
        drops = Counter()
        flagged = {l["id"] for l in labels if l.get("ok") is False}
        count = None
        if args.select == "shortest" and not args.max_completion_tokens:
            ap.error("--select shortest counts tokens: give --max_completion_tokens")
        if args.max_completion_tokens:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.tokenizer)
            count = lambda t: len(tok(t, add_special_tokens=False)["input_ids"]) if t else 0
        rows = build_sft(items, samples, itb, args.per_item, thinking=not args.no_thinking,
                         max_total_tokens=args.max_total_tokens, flagged=flagged,
                         max_completion_tokens=args.max_completion_tokens, count_tokens=count,
                         labeled={l["id"] for l in labels if l.get("ok") is not None} if args.labeled_only else None,
                         select=args.select, drops=drops, second_below=args.second_below,
                         second_ratio=args.second_ratio,
                         quality_vocab=quality.component_vocabulary(items) if args.quality else None)
        print("drops:", dict(drops))
        if args.drops_out:
            Path(args.drops_out).write_text(json.dumps(dict(drops), indent=1), encoding="utf-8")
        if labels:  # flagged teacher answers were passed over above (the next answer of the item fills in)
            rows, n = drop_flagged(rows, labels)
            print(f"{len(flagged)} flagged; dropped {n} more after selection")
    elif args.kind == "pick":
        caps = {k: int(v) for k, v in (c.split("=") for c in args.caps.split(",") if c)}
        rows = pick_items(items, samples, caps)
        print("picked:", dict(Counter(r["benchmark"] for r in rows)))
    elif args.kind == "dpo":
        drops = Counter()
        rows, meta = build_dpo(items, samples, args.max_total_tokens, drops)
        print("drops:", dict(drops), "| pairs:", dict(Counter(m["kind"] for m in meta)),
              "| by benchmark:", dict(Counter(m["benchmark"] for m in meta)))
        if args.drops_out:
            Path(args.drops_out).write_text(json.dumps(dict(drops), indent=1), encoding="utf-8")
        if args.meta_out:
            write_jsonl(meta, args.meta_out)
        if args.longest:
            order = sorted(range(len(rows)), key=lambda i: -meta[i]["total_tokens"])[:args.longest]
            write_jsonl([rows[i] for i in order], str(Path(args.out).with_suffix(".longest.jsonl")))
    else:
        wc = None
        if args.wc_graded:
            wc = {r["key"]: r["flags"] for r in read_jsonl(args.wc_graded) if r.get("error") is None}
        drops = Counter()
        rows = build_grpo(items, samples, args.keep_flat, args.reward, wc=wc, wc_policies=args.wc_policies or None,
                          drops=drops)
        print("drops:", dict(drops))
        if args.drops_out:
            Path(args.drops_out).write_text(json.dumps(dict(drops), indent=1), encoding="utf-8")
        if args.whitecircle:
            rows = merge_whitecircle(rows, read_jsonl([args.whitecircle]), args.wc_weight)
    write_jsonl(rows, args.out)
    print(args.kind, len(rows), "rows ->", args.out)


if __name__ == "__main__":
    main()
