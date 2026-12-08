"""Training rows with short targets: one quoted evidence line from the incident, then the answer lines.

    python -m inkling_sre.short_targets --rcaeval <items jsonl> --openrca <turns jsonl> --out <train jsonl>
        [--ids inkling_sre/data/splits/short_targets.json]

- RCAEval train incidents (build_rcaeval.py): the labelled component's largest shifts quoted from the incident itself,
  then the benchmark's own label. Small fault classes are repeated, at most three copies of an incident.
- GenAI-ops incidents from this repository's generator (a fixed seed): the label lines alone. Half have no fault.
- OpenRCA: worked turns a model wrote and that score as correct (selfdistill.py), kept as given.

`--ids` names the incidents used, so the same file comes out again; none of them is in the dev or eval sets.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from inkling_sre.genaiops import apps
from inkling_sre.genaiops import catalog as cat
from inkling_sre.genaiops.build import _possible, make_item

MAIN_CLASSES = ("cpu", "delay", "disk", "loss", "mem", "socket")
LINE = re.compile(r"^- (?P<series>\S+): (?P<change>.+ -> .+ \(z [^)]+\))$")
SEED = "v11-qwen"
IDS = Path(__file__).parent / "data" / "splits" / "short_targets.json"


def evidence(prompt: str, component: str, k: int = 3) -> str:
    """The component's first k lines of the metrics list (the digest lists them by size of shift), quoted."""
    found = []
    for line in prompt.split("\n"):
        m = LINE.match(line)
        if m and m["series"].startswith(component + "_"):
            found.append(f"{m['series'][len(component) + 1:]} {m['change']}")
    if not found:
        return f"None of {component}'s metrics is among the largest shifts."
    return f"Largest shifts on {component}: {'; '.join(found[:k])}."


def _lines(gold: dict) -> str:
    return f"ROOT_CAUSE_COMPONENT: {gold['component']}\nFAULT_TYPE: {gold['reason']}"


def _chat(prompt: str, answer: str) -> dict:
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}


def label_row(item: dict) -> dict:
    gold = item["gold"][0]
    return _chat(item["prompt"], evidence(item["prompt"], gold["component"]) + "\n\n" + _lines(gold))


def balance(items: list[dict], target: int, classes=MAIN_CLASSES, copies: int = 3) -> list[dict]:
    """Every item once; items of the named classes cycle until the class reaches target or each has `copies`."""
    groups = collections.defaultdict(list)
    for item in items:
        groups[item["gold"][0]["reason"]].append(item)
    out = list(items)
    for name in classes:
        group = groups.get(name, [])
        extra = max(0, min(target, copies * len(group)) - len(group))
        out += [group[i % len(group)] for i in range(extra)]
    return out


def genaiops_items(healthy: int = 2500, faulty: int = 600, seed: str = SEED) -> list[dict]:
    """Healthy and then faulty train incidents, app families, fault types and levels in turn."""
    families = [f for f in apps.FAMILIES if f not in apps.HELD_OUT_FAMILIES]
    support = {f: [fam for fam in families if _possible(fam, f)] for f in cat.FAULTS}
    labels = [f for f in cat.FAULTS if support[f]]
    items = []
    for want, is_fault, key in ((healthy, False, seed), (faulty, True, seed + "-f")):
        got, tries = 0, 0
        while got < want:
            if tries > 5 * want + 100:
                raise RuntimeError(f"generator gave {got} of {want} incidents (faulty={is_fault})")
            if is_fault:
                fault = labels[tries % len(labels)]
                family = support[fault][(tries // len(labels)) % len(support[fault])]
                level = 1 + (tries // len(labels) + tries) % 4
            else:
                fault = cat.NONE
                family = families[tries % len(families)]
                level = 1 + (tries // len(families)) % 4
            made = make_item(key, "train", family, fault, level, tries)
            tries += 1
            if made is not None:
                items.append(made[0])
                got += 1
    return items


def build(rcaeval: list[dict], generated: dict[str, dict], ids: dict, turns: list[dict], target: int = 56) -> list[dict]:
    by_id = {i["id"]: i for i in rcaeval}
    rows = [label_row(i) for i in balance([by_id[x] for x in ids["rcaeval"]], target)]
    rows += [_chat(generated[x]["prompt"], _lines(generated[x]["gold"][0])) for x in ids["genaiops"]]
    for turn in turns:
        user, bot = turn["messages"]
        thinking = bot.get("reasoning_content")
        rows.append(_chat(user["content"], f"{thinking}\n\n{bot['content']}" if thinking else bot["content"]))
    return rows


def _read(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rcaeval", required=True)
    ap.add_argument("--openrca", required=True)
    ap.add_argument("--ids", default=str(IDS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    ids = json.loads(Path(args.ids).read_text(encoding="utf-8"))
    generated = {i["id"]: i for i in genaiops_items()}
    rows = build(_read(args.rcaeval), generated, ids, _read(args.openrca))
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
