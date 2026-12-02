"""Compare two greedy (--temperature 0) eval runs of the same items, one at --batch_size 1 and one batched.

    python -m inkling_sre.eval.check_batching <results batch 1> <results batched>

Left padding must not change what the model generates. Exits 1 if any completion or score differs; run it in the
smoke step before trusting batched eval numbers.
"""

import json
import sys


def main(argv: list[str]) -> int:
    a, b = (json.load(open(p, encoding="utf-8"))["rows"] for p in argv)
    if [r["id"] for r in a] != [r["id"] for r in b]:
        print("different items")
        return 1
    diff = [(x["id"], x["score"], y["score"]) for x, y in zip(a, b) if x["completion"] != y["completion"]]
    print(f"{len(a) - len(diff)}/{len(a)} completions identical")
    for item_id, s1, s2 in diff:
        print(f"  {item_id}: score {s1} (batch 1) vs {s2} (batched)")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
