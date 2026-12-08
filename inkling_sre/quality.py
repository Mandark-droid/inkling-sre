"""Answer-quality filters for teacher and policy samples, before any LLM judge: named answer rules and a deterministic
grounding check. Standard library only. Each check returns the reasons a sample fails, so every drop is logged
with why.

Answer rules (visible answer):
- `no_answer_block`: no answer line (OpenRCA tasks may ask for the time or the fault only).
- `answer_block_not_last`: prose after the answer block (the prompt asks for the block last).
- `multiple_answer_blocks`: more answer blocks than the task has root causes.
- `repetition_loop`: a line, or a 12-word span, repeated 4 times or more (thinking or answer).

Grounding (thinking and answer): evidence the text cites must be in the prompt.
- `unknown_component`: names a component of the same benchmark that is neither a candidate nor in the prompt.
- `unsupported_number`: a number with 4+ significant digits that matches no number in the prompt within 2%, also
  after a unit change (x/÷ 1e3, 1e6, 1024), or as the difference, sum or ratio of two prompt numbers; counted, and
  the sample fails
  only from MAX_UNSUPPORTED_NUMBERS on, so a single slip does not drop an answer.
- `unknown_time`: an HH:MM clock time in the visible answer outside the span of HH:MM times the prompt shows, with
  5 minutes' slack (OpenRCA windows).
"""

from __future__ import annotations

import re
from collections import Counter

from inkling_sre.answer import final_content, parse_answer

MAX_UNSUPPORTED_NUMBERS = 3
REPEAT_LIMIT = 4
SPAN_WORDS = 12

_BLOCK_LINE = re.compile(r"^[\s>*_`#-]*(root_cause_component|fault_type|root_cause_time)[\s*_`]*:", re.I | re.M)
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.]*\d)")
_CLOCK = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?\b")


def answer_rules(completion: str, reasoning: str = "", expected_blocks: int = 1) -> list[str]:
    text = final_content(completion)
    reasons = []
    blocks = parse_answer(completion)
    if not blocks:
        reasons.append("no_answer_block")
    else:
        last = list(_BLOCK_LINE.finditer(text))[-1]
        tail = text[text.index("\n", last.end()) if "\n" in text[last.end():] else len(text):]
        if re.sub(r"[`\s*_]", "", tail):
            reasons.append("answer_block_not_last")
        if len(blocks) > expected_blocks:
            reasons.append("multiple_answer_blocks")
    if _repeats(reasoning) or _repeats(text):
        reasons.append("repetition_loop")
    return reasons


def _repeats(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) > 20]
    if lines and Counter(lines).most_common(1)[0][1] >= REPEAT_LIMIT:
        return True
    words = text.split()
    spans = Counter(" ".join(words[i:i + SPAN_WORDS]) for i in range(0, max(len(words) - SPAN_WORDS + 1, 0)))
    return bool(spans) and spans.most_common(1)[0][1] >= REPEAT_LIMIT


def _value(token: str) -> float | None:
    try:
        return float(token.replace(",", ""))
    except ValueError:
        return None


def _significant(token: str) -> int:
    token = re.sub(r"[eE][-+]?\d+$", "", token).replace(",", "").lstrip("+-")
    if "." not in token:
        token = token.rstrip("0")  # 10000 is a round figure, not a measured value
    return len(token.replace(".", "").lstrip("0"))


def prompt_numbers(prompt: str) -> list[float]:
    return [v for v in (_value(t) for t in _NUMBER.findall(prompt)) if v is not None]


def unsupported_numbers(text: str, numbers: list[float], prompt: str) -> list[str]:
    """Numbers of 4+ significant digits in `text` that match no prompt number within 2%."""
    out = []
    for token in _NUMBER.findall(text):
        if _significant(token) < 4 or token in prompt:
            continue
        v = _value(token)
        if v is None or (1900 <= v <= 2100 and "." not in token):  # a year
            continue
        # unit changes (us -> ms -> s, bytes -> KB -> MB) are not invented values
        if not any(abs(v * k - p) <= 0.02 * max(abs(p), 1e-12) for p in numbers for k in _SCALES)                 and not _derived(abs(v), numbers):
            out.append(token)
    return out


def _derived(v: float, numbers: list[float]) -> bool:
    """v is the difference, sum or ratio of two prompt numbers (a delta or a fold change the answer computed)."""
    near = lambda x: abs(x - v) <= 0.02 * max(v, 1e-12)
    nums = sorted(set(abs(n) for n in numbers))[:400]
    return any(near(a - b) or near(a + b) or (b and near(a / b)) for a in nums for b in nums if a >= b)


_SCALES = (1, 1e3, 1e-3, 1e6, 1e-6, 1024, 1 / 1024, 1024 ** 2, 1 / 1024 ** 2)


def _clock_ranges(prompt: str) -> list[tuple[int, int]]:
    minutes = sorted({int(h) * 60 + int(m) for h, m in _CLOCK.findall(prompt)})
    return [(minutes[0], minutes[-1])] if minutes else []


def grounding_failures(item: dict, completion: str, reasoning: str, vocabulary: set[str]) -> list[str]:
    prompt = item["prompt"]
    text = final_content(completion) + "\n" + (reasoning or "")
    reasons = []
    allowed = {c.lower() for c in item.get("candidates", [])}
    lowered_prompt = prompt.lower()
    for word in set(re.findall(r"[A-Za-z][\w./-]*[\w]", text)):
        w = word.lower()
        if w in vocabulary and w not in allowed and w not in lowered_prompt and _distinctive(w):
            reasons.append("unknown_component")
            break
    if len(unsupported_numbers(text, prompt_numbers(prompt), prompt)) >= MAX_UNSUPPORTED_NUMBERS:
        reasons.append("unsupported_number")
    ranges = _clock_ranges(prompt)
    if ranges and item.get("benchmark") == "openrca":
        lo, hi = ranges[0]
        # the visible answer only: thinking may reason about times outside the window (a baseline hour)
        for h, m in _CLOCK.findall(final_content(completion)):
            t = int(h) * 60 + int(m)
            if not lo - 5 <= t <= hi + 5:
                reasons.append("unknown_time")
                break
    return reasons


def _distinctive(name: str) -> bool:
    """Component names that are also plain words (user, orders, main, redis, frontend) are not evidence of a made-up
    component; names with a digit or `service`, or long ones, are."""
    return bool(re.search(r"\d|service", name)) or len(name) >= 10


def component_vocabulary(items: list[dict]) -> dict[str, set[str]]:
    """Per benchmark, every candidate component of any item, lower-cased (what `unknown_component` can recognise)."""
    vocab: dict[str, set[str]] = {}
    for it in items:
        vocab.setdefault(it["benchmark"], set()).update(c.lower() for c in it.get("candidates", []))
    return vocab


def check(item: dict, sample: dict, vocabulary: dict[str, set[str]]) -> list[str]:
    reasoning = sample.get("reasoning") or ""
    return answer_rules(sample["completion"], reasoning, expected_blocks=len(item["gold"])) + \
        grounding_failures(item, sample["completion"], reasoning, vocabulary.get(item["benchmark"], set()))
