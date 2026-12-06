"""Encoding in pieces gives the ids of a whole-text encode, for every pre-tokenizer pattern it is allowed on."""

import random

import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data import split_encode
from halo.data.split_encode import SPLIT_SAFE_PATTERNS, encode_ids, encode_texts, is_split_safe, split_points
from tests.common.models import QWEN3_4B_INSTRUCT
from tests.common.tokenizers import load_cached_tokenizer

# Letters (cased, uncased, long s, a combining mark), digits (including a letter-number), spaces, line breaks,
# slashes, apostrophes and punctuation: every character class the patterns branch on.
ALPHABET = list("abcXYZ ſé中́") + ["Ⅻ", "7", "42", " ", "  ", "\t", "\n", "\n\n", "\r\n", " \n", "/", "'s", "'LL"]
ALPHABET += list("{}[]():,.-_=\"") + ["\n/", "}\n", "\n7", "\nAb", "\n ", "\n'", "\nſ"]
# Strings NFC changes or composes across: decomposed accents, Hangul jamo, singletons (Ohm, Angstrom), a combining
# mark and a jamo vowel after a line break, digits of other scripts, CRLF runs and whitespace runs.
ALPHABET += ["é", "Å", "가", "ᆨ", "Ω", "Å", "\ń", "\nᅡ", "٣"]
ALPHABET += ["१", "\r\n\r\n", "   \n", "\t \t", " ", "　", "\nÉ", "\nᄀ"]

PATTERN_NAMES = {
    pattern: name
    for name, needle in (("cl100k", "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|"), ("qwen", "\\p{N}| ?"), ("o200k", "[\\r\\n/]"))
    for pattern in SPLIT_SAFE_PATTERNS
    if needle in pattern
}


def _corpus(seed: int, n: int = 40, size: int = 600) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(ALPHABET) for _ in range(size)) for _ in range(n)]


def _tokenizer(pattern: str, nfc: bool = False) -> PreTrainedTokenizerFast:
    """A byte-level BPE trained under ``pattern``, so ids depend on where the pre-tokenizer splits."""
    backend = Tokenizer(models.BPE())
    if nfc:
        backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=700, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    backend.train_from_iterator(_corpus(0), trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend)


@pytest.fixture(
    params=[(p, nfc) for p in sorted(SPLIT_SAFE_PATTERNS) for nfc in (False, True)],
    ids=lambda param: PATTERN_NAMES[param[0]] + ("-nfc" if param[1] else ""),
)
def tokenizer(request):
    return _tokenizer(*request.param)


def test_every_pattern_is_named():
    assert sorted(PATTERN_NAMES.values()) == ["cl100k", "o200k", "qwen"]


def test_pieces_cut_after_a_line_break_before_a_word(tokenizer):
    text = "".join(_corpus(1, n=1, size=3000))
    cuts = split_points(text, 20)
    assert cuts
    for cut in cuts:
        assert text[cut - 1] == "\n" and split_encode._starts_word(text[cut])


@pytest.mark.parametrize("seed", range(4))
def test_piecewise_ids_match_whole_text_ids(tokenizer, seed, monkeypatch):
    monkeypatch.setattr(split_encode, "PIECE_CHARS", 12)
    texts = ["".join(_corpus(seed, n=3, size=900))] + _corpus(seed + 10, n=6, size=300) + ["", "short"]
    assert is_split_safe(tokenizer)
    whole = tokenizer(texts, add_special_tokens=False, truncation=False)
    pieces = encode_texts(tokenizer, texts, add_special_tokens=False, truncation=False)
    assert pieces["input_ids"] == whole["input_ids"]
    assert pieces["attention_mask"] == whole["attention_mask"]


def test_other_pre_tokenizers_encode_whole_texts():
    gpt2_style = " ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"
    assert not is_split_safe(_tokenizer(gpt2_style))


@pytest.mark.parametrize("normalizer", [normalizers.NFKC(), normalizers.Lowercase(), normalizers.NFD()])
def test_other_normalizers_encode_whole_texts(normalizer):
    tok = _tokenizer(sorted(SPLIT_SAFE_PATTERNS)[0])
    tok.backend_tokenizer.normalizer = normalizer
    split_encode._split_safe_cache.clear()
    assert not is_split_safe(tok)


def test_qwen3_tokenizer_piecewise_ids_match_whole_text_ids(monkeypatch):
    """Qwen3's own tokenizer (NFC normalizer, single-digit split pattern) on text with long lines, digits, CRLF,
    whitespace runs, decomposed accents, Hangul jamo and its added tokens."""
    tok = load_cached_tokenizer(QWEN3_4B_INSTRUCT)
    assert is_split_safe(tok)
    monkeypatch.setattr(split_encode, "PIECE_CHARS", 16)
    rng = random.Random(7)
    words = ALPHABET + ["<think>", "</think>", "<tool_call>", "<|im_end|>", "1234567", "Ünïcödé", "naïve", "ﬁ"]
    texts = ["".join(rng.choice(words) for _ in range(size)) for size in (40, 400, 1500, 3000)]
    texts.append("Line one\r\nLine 2  \n\n3 apples\n  indented\nCafé\n각\n" * 40)
    whole = tok(texts, add_special_tokens=False, truncation=False)
    pieces = encode_texts(tok, texts, add_special_tokens=False, truncation=False)
    assert pieces["input_ids"] == whole["input_ids"]


@pytest.mark.parametrize("seed", [0, 1])
def test_encode_ids_matches_the_tokenizer_call(tokenizer, seed, monkeypatch):
    monkeypatch.setattr(split_encode, "PIECE_CHARS", 12)
    long_texts = ["".join(_corpus(seed, n=3, size=900))] + _corpus(seed + 10, n=6, size=300) + ["", "short"]
    short_texts = _corpus(seed + 20, n=5, size=8) + [""]
    for texts in (long_texts, short_texts):
        whole = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
        assert encode_ids(tokenizer, texts, add_special_tokens=False, truncation=False) == whole


def test_qwen3_encode_ids_matches_the_tokenizer_call(monkeypatch):
    tok = load_cached_tokenizer(QWEN3_4B_INSTRUCT)
    monkeypatch.setattr(split_encode, "PIECE_CHARS", 16)
    rng = random.Random(11)
    words = ALPHABET + ["<think>", "</think>", "<tool_call>", "<|im_end|>", "1234567", "Ünïcödé", "naïve", "ﬁ"]
    texts = ["".join(rng.choice(words) for _ in range(size)) for size in (0, 40, 400, 3000)]
    assert encode_ids(tok, texts, add_special_tokens=False, truncation=False) == tok(
        texts, add_special_tokens=False, truncation=False
    )["input_ids"]


def test_encode_ids_defers_to_the_tokenizer_when_it_would_add_or_cut():
    """Special tokens added, truncation asked for or configured on the backend, padding configured, or special
    tokens split: each goes through the tokenizer call, which applies it."""
    tok = load_cached_tokenizer(QWEN3_4B_INSTRUCT)
    texts = ["hello <|im_end|> world " * 50, "x"]
    assert split_encode._direct_backend(tok, False, {"truncation": False}) is not None
    assert split_encode._direct_backend(tok, True, {}) is None
    assert split_encode._direct_backend(tok, False, {"truncation": True, "max_length": 8}) is None
    assert encode_ids(tok, texts, add_special_tokens=False, truncation=True, max_length=8) == tok(
        texts, add_special_tokens=False, truncation=True, max_length=8
    )["input_ids"]
    tok.backend_tokenizer.enable_truncation(8)
    try:
        assert split_encode._direct_backend(tok, False, {}) is None
    finally:
        tok.backend_tokenizer.no_truncation()
    tok.backend_tokenizer.enable_padding(length=64)
    try:
        assert split_encode._direct_backend(tok, False, {}) is None
    finally:
        tok.backend_tokenizer.no_padding()
    tok.split_special_tokens = True
    try:
        assert split_encode._direct_backend(tok, False, {}) is None
        assert encode_ids(tok, texts, add_special_tokens=False) == tok(texts, add_special_tokens=False)["input_ids"]
    finally:
        tok.split_special_tokens = False


def test_a_whitespace_stripping_added_token_encodes_whole_texts():
    tok = _tokenizer(sorted(SPLIT_SAFE_PATTERNS)[0])
    assert is_split_safe(tok)
    stripping = _tokenizer(sorted(SPLIT_SAFE_PATTERNS)[0])
    stripping.add_tokens([AddedToken("Marker", lstrip=True)])
    assert not is_split_safe(stripping)
