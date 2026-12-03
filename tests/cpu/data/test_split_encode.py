"""Encoding in pieces gives the ids of a whole-text encode, for every pre-tokenizer pattern it is allowed on."""

import random

import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data import split_encode
from halo.data.split_encode import SPLIT_SAFE_PATTERNS, encode_texts, is_split_safe, split_points

# Letters (cased, uncased, long s, a combining mark), digits (including a letter-number), spaces, line breaks,
# slashes, apostrophes and punctuation: every character class the patterns branch on.
ALPHABET = list("abcXYZ ſé中́") + ["Ⅻ", "7", "42", " ", "  ", "\t", "\n", "\n\n", "\r\n", " \n", "/", "'s", "'LL"]
ALPHABET += list("{}[]():,.-_=\"") + ["\n/", "}\n", "\n7", "\nAb", "\n ", "\n'", "\nſ"]


def _corpus(seed: int, n: int = 40, size: int = 600) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(ALPHABET) for _ in range(size)) for _ in range(n)]


def _tokenizer(pattern: str) -> PreTrainedTokenizerFast:
    """A byte-level BPE trained under ``pattern``, so ids depend on where the pre-tokenizer splits."""
    backend = Tokenizer(models.BPE())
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


@pytest.fixture(params=sorted(SPLIT_SAFE_PATTERNS), ids=["cl100k", "o200k"])
def tokenizer(request):
    return _tokenizer(request.param)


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


def test_a_whitespace_stripping_added_token_encodes_whole_texts():
    tok = _tokenizer(sorted(SPLIT_SAFE_PATTERNS)[0])
    assert is_split_safe(tok)
    stripping = _tokenizer(sorted(SPLIT_SAFE_PATTERNS)[0])
    stripping.add_tokens([AddedToken("Marker", lstrip=True)])
    assert not is_split_safe(stripping)
