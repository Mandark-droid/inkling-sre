"""Encoding long texts in pieces cut where the tokenizer's own pre-tokenizer always splits, with the ids of a whole-text
encode.

A fast tokenizer's regex pre-tokenizer slows per character as a text grows: on web documents (FineWeb-Edu),
encoding long ones in pieces of about a thousand characters runs about 1.3x faster with the same ids. The pieces are cut only after a
line break that a letter or digit follows, and only for a tokenizer whose pre-tokenizer is one of
:data:`SPLIT_SAFE_PATTERNS` (split, each piece kept) followed by a byte-level mapping without its own regex, with no
normalizer or only NFC, and no added token that strips the whitespace around it or holds a line break. For those
patterns no alternative can match across such a position: each alternative that can match a line break ends at the
break or continues only with line breaks, slashes or whitespace, none begins with a line break followed by a letter or
digit, the one lookahead (``\\s+(?!\\S)``) is never reached at a break (``\\s*[\\r\\n]+`` matches first), and nothing
looks behind. Every piece therefore splits exactly as the whole text does around it, and the byte-level mapping and the
model work within a piece. NFC does not act across such a position either: a line break is a starter that composes
with nothing, and the canonical decomposition of every letter or digit begins with a starter, so composition and
reordering stop at the break.
"""

import json
import unicodedata
import weakref
from typing import Any

# The o200k-style pattern (Inkling-2), the cl100k-style pattern (Llama-3) and its single-digit variant (Qwen2, Qwen3),
# as tokenizer.json stores them.
SPLIT_SAFE_PATTERNS = frozenset(
    {
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m"
        "|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|"
        "'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+"
        "|\\s+(?!\\S)|\\s+",
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+"
        "|\\s+(?!\\S)|\\s+",
    }
)
SPLIT_SAFE_NORMALIZERS = (None, {"type": "NFC"})

# Texts up to this many characters are encoded whole; longer ones in pieces of about this size.
PIECE_CHARS = 1024

_split_safe_cache: "weakref.WeakKeyDictionary[Any, bool]" = weakref.WeakKeyDictionary()


def _pre_tokenizer_is_split_safe(backend) -> bool:
    if backend.pre_tokenizer is None:
        return False
    normalizer = None if backend.normalizer is None else json.loads(backend.normalizer.__getstate__())
    if normalizer not in SPLIT_SAFE_NORMALIZERS:
        return False
    state = json.loads(backend.pre_tokenizer.__getstate__())
    if state.get("type") != "Sequence" or len(state.get("pretokenizers", [])) != 2:
        return False
    split, byte_level = state["pretokenizers"]
    return (
        split.get("type") == "Split"
        and split.get("pattern", {}).get("Regex") in SPLIT_SAFE_PATTERNS
        and split.get("behavior") == "Isolated"
        and not split.get("invert")
        and byte_level.get("type") == "ByteLevel"
        and not byte_level.get("use_regex")
        and not byte_level.get("add_prefix_space")
    )


def is_split_safe(tokenizer) -> bool:
    """Whether :func:`encode_texts` may encode ``tokenizer``'s long texts in pieces. Cached per tokenizer: changing a
    loaded tokenizer's pre-tokenizer or added tokens afterwards is not seen."""
    try:
        return _split_safe_cache[tokenizer]
    except (KeyError, TypeError):
        pass
    backend = getattr(tokenizer, "backend_tokenizer", None)
    safe = False
    if backend is not None:
        added = getattr(tokenizer, "added_tokens_decoder", {}).values()
        safe = _pre_tokenizer_is_split_safe(backend) and not any(
            token.lstrip or token.rstrip or token.single_word or "\n" in token.content or "\r" in token.content
            for token in added
        )
    try:
        _split_safe_cache[tokenizer] = safe
    except TypeError:
        pass
    return safe


def _starts_word(char: str) -> bool:
    """``[\\p{L}\\p{N}]``."""
    if char.isascii():
        return char.isalnum()
    return unicodedata.category(char)[0] in "LN"


def split_points(text: str, piece_chars: int = PIECE_CHARS) -> list[int]:
    """Where to cut ``text`` into pieces of at least ``piece_chars`` characters: each after a line break that a letter
    or digit follows."""
    cuts, start, size = [], 0, len(text)
    while size - start > piece_chars:
        i = text.find("\n", start + piece_chars - 1)
        while i != -1 and i + 1 < size and not _starts_word(text[i + 1]):
            i = text.find("\n", i + 1)
        if i == -1 or i + 1 >= size:
            break
        cuts.append(i + 1)
        start = i + 1
    return cuts


def encode_texts(tokenizer, texts: list[str], *, add_special_tokens: bool, **tokenizer_kwargs) -> dict[str, list]:
    """``tokenizer(texts, add_special_tokens=..., **tokenizer_kwargs)`` as plain per-text lists, long texts encoded in
    pieces where that gives the same ids (:func:`is_split_safe`, no special tokens added, no truncation or padding)."""
    piecewise = (
        not add_special_tokens
        and not tokenizer_kwargs.get("truncation")
        and not tokenizer_kwargs.get("padding")
        and set(tokenizer_kwargs) <= {"truncation", "padding"}
        and any(len(text) > 2 * PIECE_CHARS for text in texts)
        and is_split_safe(tokenizer)
    )
    if not piecewise:
        encoded = tokenizer(texts, add_special_tokens=add_special_tokens, **tokenizer_kwargs)
        return {key: list(values) for key, values in encoded.items()}
    pieces, owners = _pieces(texts)
    encoded = tokenizer(pieces, add_special_tokens=False, **tokenizer_kwargs)
    out: dict[str, list] = {key: [[] for _ in texts] for key in encoded}
    for key, values in encoded.items():
        rows = out[key]
        for row, value in zip(owners, values, strict=True):
            rows[row].extend(value)
    return out


def _pieces(texts: list[str]) -> tuple[list[str], list[int]]:
    """Every text cut at its :func:`split_points`, and the row each piece belongs to."""
    pieces, owners = [], []
    for row, text in enumerate(texts):
        start = 0
        for cut in (*split_points(text, PIECE_CHARS), len(text)):
            pieces.append(text[start:cut])
            owners.append(row)
            start = cut
    return pieces, owners


def _direct_backend(tokenizer, add_special_tokens: bool, tokenizer_kwargs: dict):
    """The fast tokenizer's Rust backend when ``tokenizer(texts, ...)`` would only pass the texts to its
    ``encode_batch`` (no special tokens, no truncation or padding asked for or configured, special tokens not split),
    else None."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (
        backend is None
        or add_special_tokens
        or tokenizer_kwargs.get("truncation")
        or tokenizer_kwargs.get("padding")
        or not set(tokenizer_kwargs) <= {"truncation", "padding"}
        or backend.truncation is not None
        or backend.padding is not None
        or getattr(tokenizer, "split_special_tokens", False)
    ):
        return None
    return backend


def encode_ids(tokenizer, texts: list[str], *, add_special_tokens: bool, **tokenizer_kwargs) -> list[list[int]]:
    """``encode_texts(...)["input_ids"]`` without building the keys it is not asked for: read from the backend's
    encodings when :func:`_direct_backend` allows, long texts in pieces as :func:`encode_texts` cuts them."""
    backend = _direct_backend(tokenizer, add_special_tokens, tokenizer_kwargs)
    if backend is None:
        return encode_texts(tokenizer, texts, add_special_tokens=add_special_tokens, **tokenizer_kwargs)["input_ids"]
    if not (any(len(text) > 2 * PIECE_CHARS for text in texts) and is_split_safe(tokenizer)):
        return [encoding.ids for encoding in backend.encode_batch(texts, add_special_tokens=False)]
    pieces, owners = _pieces(texts)
    ids: list[list[int]] = [[] for _ in texts]
    for row, encoding in zip(owners, backend.encode_batch(pieces, add_special_tokens=False), strict=True):
        ids[row].extend(encoding.ids)
    return ids
