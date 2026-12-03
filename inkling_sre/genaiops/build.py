"""Build GenAI-ops RCA items.

    python -m inkling_sre.genaiops.build --out <dir> [--seed 0] [--train 1000] [--eval_in_dist 75] [--eval_heldout 75]

Writes ``genaiops_<split>.jsonl`` (items in the shape the scorer and eval read), ``genaiops_<split>_key.jsonl``
(how each item was made: fault, root, severity, decoys, checker strengths; never shown to a model) and
``manifest.json`` (sha256 per file). Splits: ``train`` and ``eval_in_dist`` draw from the same four application
families with different seeds; ``eval_heldout_family`` uses two families that training never sees.

Quality gates per item: the planted fault's own rule must fire on its component, and the rule set in
:mod:`oracle` must name the planted answer from the view alone; otherwise the item is redrawn.
"""

import argparse
import copy
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

from inkling_sre.genaiops import apps, catalog as cat, faults, oracle
from inkling_sre.genaiops.digest import instructions, render
from inkling_sre.genaiops.rng import stream
from inkling_sre.genaiops.sim import Window
from inkling_sre.genaiops.view import build_view

MINUTES = 10
NONE_SHARE = 0.12
MAX_ATTEMPTS = 12
SPLITS = {
    "train": [f for f in apps.FAMILIES if f not in apps.HELD_OUT_FAMILIES],
    "eval_in_dist": [f for f in apps.FAMILIES if f not in apps.HELD_OUT_FAMILIES],
    "eval_heldout_family": list(apps.HELD_OUT_FAMILIES),
}


def make_item(seed, split, family, fault, level, n):
    """One item, or None when no draw passes the gates within MAX_ATTEMPTS."""
    for attempt in range(MAX_ATTEMPTS):
        key = f"{seed}/{split}/{n}/{attempt}"
        rng = stream(key, "task")
        app = apps.build(family, stream(key, "app"), key)
        base = copy.deepcopy(app.nodes)
        base["__global__"] = {"kind": "__global__", "rate": rng.uniform(8, 14), "rate_mult": 1.0}
        inc = copy.deepcopy(base)
        root, sev = None, 0.0
        if fault != cat.NONE:
            roots = faults.candidates(app, fault)
            if not roots:
                continue
            root = rng.choice(roots)
            sev = min(0.95, cat.LEVELS[level][0] * rng.uniform(0.85, 1.15))
            faults.apply_fault(app, inc, fault, root, sev, rng)
        n_decoys = cat.LEVELS[level][1] + (1 if fault == cat.NONE else 0)
        options = [(d, t) for d in sorted(faults.DECOYS) for t in faults.decoy_targets(app, d, root)]
        rng.shuffle(options)
        decoys, used = [], set()
        for d, t in options:
            if len(decoys) >= n_decoys:
                break
            if d in used:
                continue
            used.add(d)
            decoys.append((d, t))
            faults.apply_decoy(inc, d, t, rng)
        t0 = 1767225600 + rng.randrange(0, 300) * 86400 + rng.randrange(0, 24 * 60) * 60  # a minute in 2026
        bw = Window(app, base, key, t0, MINUTES).run("base")
        iw = Window(app, inc, key, t0 + MINUTES * 60, MINUTES).run("inc")
        view = build_view(app, bw, iw, MINUTES, stream(key, "view"))
        got_c, got_f, margin = oracle.answer(app, view)
        own = oracle.strength(app, view, root, fault) if root else None
        want_c = root or cat.NONE
        if (got_c, got_f) != (want_c, fault):
            continue
        if fault != cat.NONE and own < 1.0:
            continue
        candidates = [c for c in app.nodes]
        prompt = render(app, view, t0, MINUTES) + "\n\n" + instructions(candidates)
        item_id = "genaiops-" + hashlib.sha256(key.encode()).hexdigest()[:12]
        item = {"id": item_id, "benchmark": "genaiops", "source": f"GenAI-ops synthetic ({family})",
                "system": family, "split": split, "difficulty": f"L{level}", "prompt": prompt,
                "candidates": candidates + [cat.NONE],
                "gold": [{"component": want_c, "reason": fault}]}
        record = {"id": item_id, "key": key, "family": family, "fault": fault, "root": root, "level": level,
                  "severity": round(sev, 3), "decoys": decoys, "attempt": attempt,
                  "checker": {"own": None if own is None else round(own, 3), "margin": round(margin, 3)}}
        return item, record
    return None


def plan(split, count, seed):
    """(family, fault, level) per item: faults in turn, each on a family that supports it (drawn in turn among
    those), NONE_SHARE clean items, levels L1-L4 in turn."""
    rng = stream(seed, split, "plan")
    families = SPLITS[split]
    support = {f: [fam for fam in families if _possible(fam, f)] for f in cat.FAULTS}
    labels = [f for f in cat.FAULTS if support[f]]
    out, used = [], Counter()
    for n in range(count):
        if rng.random() < NONE_SHARE:
            out.append((rng.choice(families), cat.NONE, 1 + n % 4))
            continue
        fault = labels[n % len(labels)]
        fams = support[fault]
        out.append((fams[used[fault] % len(fams)], fault, 1 + (n // len(labels) + n) % 4))
        used[fault] += 1
    rng.shuffle(out)
    return out


def _possible(family, fault):
    """Whether some draw of the family has a component the fault roots at (draws vary: e.g. a guardrail or a
    retrieval step is optional)."""
    for k in range(20):
        app = apps.build(family, stream("possible", family, k), "possible")
        if faults.candidates(app, fault):
            return True
    return False


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", default="0")
    ap.add_argument("--train", type=int, default=1000)
    ap.add_argument("--eval_in_dist", type=int, default=75)
    ap.add_argument("--eval_heldout_family", type=int, default=75)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest, report = {}, {}
    for split in SPLITS:
        count = getattr(args, split)
        if not count:
            continue
        items, records, dropped = [], [], Counter()
        for n, (family, fault, level) in enumerate(plan(split, count, args.seed)):
            made = make_item(args.seed, split, family, fault, level, n)
            if made is None:
                dropped[(family, fault)] += 1
                continue
            items.append(made[0])
            records.append(made[1])
        for name, rows in ((f"genaiops_{split}.jsonl", items), (f"genaiops_{split}_key.jsonl", records)):
            write_jsonl(out / name, rows)
            manifest[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
        lengths = sorted(len(i["prompt"]) for i in items)
        report[split] = {"items": len(items), "dropped": {f"{k[0]}/{k[1]}": v for k, v in sorted(dropped.items())},
                         "faults": dict(sorted(Counter(r["fault"] for r in records).items())),
                         "levels": dict(sorted(Counter(r["level"] for r in records).items())),
                         "attempts_mean": round(sum(r["attempt"] for r in records) / max(1, len(records)), 2),
                         "prompt_chars": {"median": lengths[len(lengths) // 2] if lengths else 0,
                                          "max": lengths[-1] if lengths else 0}}
    manifest["_python"] = platform.python_version()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
