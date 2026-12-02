"""Parse the fixed answer block that ends every model report.

    ROOT_CAUSE_COMPONENT: <component>
    FAULT_TYPE: <label>
    ROOT_CAUSE_TIME: <YYYY-MM-DD HH:MM:SS>     (OpenRCA only)

A field that repeats starts a new entry, so a report may name several root causes, each as its own block, with the
lines of a block in any order. Anything before a
closing </think> tag is ignored. Standard library only: this runs inside the judges' rerun.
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
    value = value.strip().strip("`*_\"'").strip()
    return re.sub(r"\s+", " ", value).lower()


def parse_answer(text: str) -> list[dict]:
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    entries: list[dict] = []
    for key, value in _LINE.findall(text):
        field = FIELDS[key.lower()]
        value = normalize(value)
        if not entries or field in entries[-1]:
            entries.append({})
        entries[-1][field] = value
    return entries
