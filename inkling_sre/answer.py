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


END_SAMPLING = "<|content_model_end_sampling|>"


CHATML_END = "<|im_end|>"


def split_chatml_turn(raw: str, thinking_on: bool) -> tuple[str, str] | None:
    """(thinking, answer text) of one ChatML turn (Qwen3.5 family) sampled after the template's generation prompt with
    special tokens kept, or None unless the template renders it back byte-identical: the answer ends with `<|im_end|>`,
    which a server may leave off (vLLM drops the stop token); with thinking on (prompt ends `<think>\\n`) the reply is
    `T\\n</think>\\n\\nC`, with thinking off (prompt ends `<think>\\n\\n</think>\\n\\n`) it is `C`, and a reply that
    writes its own `</think>` there is refused (the template would render that thinking inside a second think block).
    The template trims T and C, so a T or C with surrounding whitespace is refused rather than trained on tokens the
    model did not sample. A reply cut by the token cap also parses; callers drop it by its finish reason."""
    raw = raw.removesuffix(CHATML_END)
    thinking, text = "", raw
    if ("</think>" in raw) != thinking_on:
        return None
    if thinking_on:
        head, text = raw.split("</think>", 1)
        if not head.endswith("\n") or not text.startswith("\n\n"):
            return None
        thinking, text = head[:-1], text[2:]
        if not thinking or thinking != thinking.strip():
            return None
    if text != text.strip() or not text or "<|" in thinking or "<|" in text or "<think>" in thinking + text:
        return None
    return thinking, text


def split_turn(raw: str, chatml: bool = False, thinking_on: bool = False) -> tuple[str, str] | None:
    """(thinking, answer text) of one model turn sampled with its special tokens kept: with `chatml` (the sampled
    model's template is ChatML, e.g. Qwen3.5; `thinking_on` when its generation prompt left thinking open) see
    :func:`split_chatml_turn`. Otherwise one Inkling 2 turn, or None unless the
    turn is exactly what the chat template writes for an assistant message with those two fields:
    `<|message_model|><|content_thinking|>T<|end_message|>` (only when T is not empty), then
    `<|message_model|><|content_text|>C<|end_message|>`, then the end-of-sampling token, which a server may leave off.
    A turn that renders back byte-identical trains on exactly the tokens the model sampled."""
    if chatml:
        return split_chatml_turn(raw, thinking_on)
    raw = raw.removesuffix(END_SAMPLING)
    m = re.fullmatch(r"(?:<\|message_model\|><\|content_thinking\|>(.*?)<\|end_message\|>)?"
                     r"<\|message_model\|><\|content_text\|>(.*?)<\|end_message\|>", raw, re.DOTALL)
    if not m:
        return None
    thinking, text = m.group(1) or "", m.group(2)
    if "<|" in thinking or "<|" in text or (m.group(1) is not None and not thinking):
        return None
    return thinking, text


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
