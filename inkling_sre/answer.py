"""Parse the fixed answer block that ends every model report.

    ROOT_CAUSE_COMPONENT: <component>
    FAULT_TYPE: <label>
    ROOT_CAUSE_TIME: <YYYY-MM-DD HH:MM:SS>     (OpenRCA only)

Only the final answer text is read (see final_content): reasoning never counts.
A field that repeats starts a new entry, so a report may name several root causes, each as its own block, with the
lines of a block in any order. Standard library only: this runs inside the judges' rerun.
"""

import re

FIELDS = {
    "root_cause_component": "component",
    "fault_type": "reason",
    "root_cause_time": "time",
}

_LINE = re.compile(
    r"^[\s>*_`#-]*(root_cause_component|fault_type|root_cause_time)[\s*_`]*:[\s*_`]*(.*?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def normalize(value: str) -> str:
    """Case, surrounding markup/quotes, a trailing period or comma, and runs of spaces do not count."""
    value = value.strip().strip("`*_\"'").strip().rstrip(".,;").strip().strip("`*_\"'").strip()
    return re.sub(r"\s+", " ", value).lower()


def final_content(text: str) -> str:
    """The final answer text of a completion. Inkling 2 writes `<|content_thinking|>...<|end_message|>` then
    `<|content_text|>...<|end_message|>`; only the last text segment counts. A completion that never left the
    thinking segment has no answer. Other models' `</think>` is handled the same way."""
    if "<|content_text|>" in text:
        text = text.rsplit("<|content_text|>", 1)[1].split("<|end_message|>", 1)[0]
    elif "<|content_thinking|>" in text:
        return ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return re.sub(r"<\|[a-z_0-9]+\|>", "", text)


def parse_answer(text: str) -> list[dict]:
    text = final_content(text)
    entries: list[dict] = []
    for key, value in _LINE.findall(text):
        field = FIELDS[key.lower()]
        value = normalize(value)
        if not entries or field in entries[-1]:
            entries.append({})
        entries[-1][field] = value
    return entries
