"""ITBench rows with a teacher's thinking. The ITBench SFT rows carry IBM's reference answer and no thinking, and many
questions were paraphrased by a small model. A teacher answers each question with thinking; a sample counts as
correct only if its visible answer names every key term of the reference answer (entities in backticks or quotes,
bold values such as the fault category, alert names). The row then keeps its question and takes the teacher's
thinking and answer.

    python -m inkling_sre.itbench_teacher items --rows <sft jsonl> --out <items jsonl>
    python -m inkling_sre.gen_teacher --items <items jsonl> --no_system ...      (benchmark "itbench")
    python -m inkling_sre.itbench_teacher rows --items <items jsonl> --samples <samples jsonl> --out <itbench jsonl>

`rows` writes rows in the shape of build_itbench.py output plus `reasoning_content`, so build_training.py --itbench
takes them as they are. Rows with no correct sample are left out and counted.

Two-pass selection (the default):
1. The teacher answers each question unaided. `candidates` turns every finished sample into a row, and a labeler
   grades each against the reference (label.py --kind match): same root cause, any wording. Per item the shortest
   matching answer is kept.
2. Items with none get the hinted answer below, kept only if the labeler (label.py --kind teacher) finds that its
   thinking supports it. `assemble` writes both passes, each row marked `pass`.

Items no teacher answers correctly unaided can be retried with the reference as a hint (rationalization):

    python -m inkling_sre.itbench_teacher hinted --items <items jsonl> --samples <samples jsonl> --out <hinted items>

The hinted prompt shows the confirmed answer and asks for reasoning from the question's evidence to it, never
mentioning the hint; the training row keeps the original question. A sample whose thinking or answer refers to the
hint (`HINT_LEAK`) is dropped, and a labeler (label.py --kind teacher) then checks that the thinking supports the
answer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from inkling_sre.answer import final_content

_LABEL_VALUE = re.compile(r"\*\*[^*]+?:\*\*\s*([^.*\n]+)")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_TICK = re.compile(r"`([^`]+)`")
_QUOTE = re.compile(r"'([A-Za-z0-9][\w./()-]*[\w)])'")


def key_terms(reference: str) -> list[str]:
    terms: set[str] = set()
    for m in _TICK.findall(reference) + _QUOTE.findall(reference):
        terms.add(m.strip())
    for m in _BOLD.findall(reference):
        if not m.rstrip().endswith(":"):
            terms.add(m.strip())
    for m in _LABEL_VALUE.findall(reference):
        if "`" in m or "'" in m:
            continue
        terms.update(p.strip() for p in m.split(",") if p.strip() and not p.strip().startswith("the "))
    return sorted(t for t in terms if len(t) >= 3)


HINT = ("\n\n---\nFor this exercise, a senior SRE has confirmed the correct answer:\n{reference}\n\n"
        "Think the problem through from the evidence in the question as if solving it yourself, so that your "
        "reasoning arrives at this answer on its own merits. Never mention that an answer was given, confirmed or "
        "provided. Then write the final answer concisely, using the same terms.")
HINT_LEAK = re.compile(r"senior SRE|confirmed (?:the |correct )?answer|(?:given|provided|expected|reference|target) "
                       r"answer|answer (?:was|is) (?:given|provided|confirmed)|the hint|been told|I was told|exercise",
                       re.I)


def _norm(s: str) -> str:
    return re.sub(r"[\s_-]+", " ", s.lower())


def score_itbench(gold: list[str], completion: str) -> dict:
    """Share of the reference's key terms the visible answer names; strict when it names all of them."""
    text = _norm(final_content(completion))
    if not text.strip():
        return {"score": -0.2, "strict": False, "parsed": False}
    hit = sum(_norm(t) in text for t in gold)
    return {"score": hit / len(gold), "strict": hit == len(gold), "parsed": True}


def make_items(rows: list[dict]) -> tuple[list[dict], int]:
    items, skipped = [], 0
    for r in rows:
        if not r["source"].startswith("ITBench"):
            continue
        system, user, answer = r["messages"][0], r["messages"][-2], r["messages"][-1]
        gold = key_terms(answer["content"])
        if not gold:
            skipped += 1
            continue
        prompt = (system["content"] + "\n\n" if system["role"] == "system" else "") + user["content"]
        items.append({"id": r["item_id"], "benchmark": "itbench", "split": "train", "prompt": prompt, "gold": gold,
                      "messages": r["messages"][:-1], "reference": answer["content"], "source": r["source"]})
    return items, skipped


def hinted_items(items: list[dict], samples: list[dict]) -> list[dict]:
    """The items with no correct unaided sample, their prompt followed by the reference as a hint."""
    solved = {s["item_id"] for s in samples if s.get("strict")}
    return [{**it, "prompt": it["prompt"] + HINT.format(reference=it["reference"]), "hinted": True}
            for it in items if it["id"] not in solved]


def make_rows(items: list[dict], samples: list[dict]) -> tuple[list[dict], dict]:
    best: dict[str, dict] = {}
    hinted = {it["id"] for it in items if it.get("hinted")}
    for s in samples:
        if not s.get("strict") or s.get("finish_reason") != "stop" or not s.get("reasoning"):
            continue
        if s["item_id"] in hinted and HINT_LEAK.search(s["reasoning"] + "\n" + s["completion"]):
            continue
        n = s.get("usage", {}).get("completion_tokens", 10 ** 9)
        if s["item_id"] not in best or n < best[s["item_id"]]["usage"]["completion_tokens"]:
            best[s["item_id"]] = s
    rows = [_row(it, best[it["id"]], it["id"]) for it in items if it["id"] in best]
    return rows, {"items": len(items), "with_correct_sample": len(rows), "without": len(items) - len(rows)}


def _row(it: dict, s: dict, key: str) -> dict:
    src = it["source"].removeprefix("ITBench (").removesuffix(")")
    return {"id": it["id"], "item_id": key, "messages": it["messages"] + [{
        "role": "assistant", "content": final_content(s["completion"]).strip(), "reasoning_content": s["reasoning"]}],
        "source": f"{src} / teacher {s.get('provider')}: {s.get('model')}", "generator": s.get("model"),
        "reference": it["reference"], "hinted": bool(it.get("hinted")), "license": "apache-2.0",
        "completion_tokens": s.get("usage", {}).get("completion_tokens")}


def candidate_rows(items: list[dict], samples: list[dict]) -> list[dict]:
    """Every finished unaided sample with thinking, one row each (`item_id` = item#sample), for a labeler to grade
    against the reference (label.py --kind match)."""
    by_id = {it["id"]: it for it in items}
    return [_row(by_id[s["item_id"]], s, f"{s['item_id']}#s{s['sample']}") for s in samples
            if s["item_id"] in by_id and s.get("finish_reason") == "stop" and s.get("reasoning")]


def assemble(candidates: list[dict], match_labels: list[dict], hinted: list[dict],
             teacher_labels: list[dict]) -> tuple[list[dict], dict]:
    """Pass 1: per item, the shortest unaided answer the labeler graded as matching the reference. Pass 2, for items
    with none: the hinted answer, only if the labeler found that its thinking supports it."""
    match_ok = {l["id"] for l in match_labels if l.get("ok") is True}
    teacher_ok = {l["id"] for l in teacher_labels if l.get("ok") is True}
    best: dict[str, dict] = {}
    for r in candidates:
        if r["item_id"] in match_ok and (r["id"] not in best or r["completion_tokens"] < best[r["id"]]["completion_tokens"]):
            best[r["id"]] = {**r, "pass": 1}
    filled = 0
    for r in hinted:
        if r["id"] not in best and r["item_id"] in teacher_ok:
            best[r["id"]] = {**r, "pass": 2}
            filled += 1
    rows = [{**r, "item_id": r["id"]} for r in best.values()]
    return rows, {"pass1": len(rows) - filled, "pass2": filled}


def _read(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "rows", "hinted", "candidates", "assemble"])
    ap.add_argument("--rows")
    ap.add_argument("--items")
    ap.add_argument("--samples")
    ap.add_argument("--match_labels")
    ap.add_argument("--hinted_rows")
    ap.add_argument("--teacher_labels")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "candidates":
        out = candidate_rows(_read(a.items), _read(a.samples))
        info = {"candidates": len(out)}
    elif a.cmd == "assemble":
        out, info = assemble(_read(a.rows), _read(a.match_labels), _read(a.hinted_rows), _read(a.teacher_labels))
    elif a.cmd == "items":
        out, info = make_items(_read(a.rows))
        info = {"items": len(out), "no_key_terms": info}
    elif a.cmd == "hinted":
        out = hinted_items(_read(a.items), _read(a.samples))
        info = {"hinted_items": len(out)}
    else:
        out, info = make_rows(_read(a.items), _read(a.samples))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(json.dumps(info))


if __name__ == "__main__":
    main(sys.argv[1:])
