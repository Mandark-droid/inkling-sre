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


def make_rows(items: list[dict], samples: list[dict]) -> tuple[list[dict], dict]:
    best: dict[str, dict] = {}
    for s in samples:
        if not s.get("strict") or s.get("finish_reason") != "stop" or not s.get("reasoning"):
            continue
        n = s.get("usage", {}).get("completion_tokens", 10 ** 9)
        if s["item_id"] not in best or n < best[s["item_id"]]["usage"]["completion_tokens"]:
            best[s["item_id"]] = s
    rows = []
    for it in items:
        s = best.get(it["id"])
        if not s:
            continue
        src = it["source"].removeprefix("ITBench (").removesuffix(")")
        rows.append({"id": it["id"], "messages": it["messages"] + [{
            "role": "assistant", "content": final_content(s["completion"]).strip(), "reasoning_content": s["reasoning"]}],
            "source": f"{src} / teacher {s.get('provider')}: {s.get('model')}", "generator": s.get("model"),
            "reference": it["reference"], "license": "apache-2.0"})
    return rows, {"items": len(items), "with_correct_sample": len(rows), "without": len(items) - len(rows)}


def _read(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "rows"])
    ap.add_argument("--rows")
    ap.add_argument("--items")
    ap.add_argument("--samples")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "items":
        out, info = make_items(_read(a.rows))
        info = {"items": len(out), "no_key_terms": info}
    else:
        out, info = make_rows(_read(a.items), _read(a.samples))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(json.dumps(info))


if __name__ == "__main__":
    main(sys.argv[1:])
