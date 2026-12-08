# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): inkling2-small-tokenization-cpu16
- Best-use tracks: none
- Team lead: @Mandark-droid
- Branch of the public fork that holds the final code: opt-inkling
- Write-up: https://huggingface.co/spaces/kshitijthakkar/speeding-up-halo-tokenization-inkling

## What changed and why

Halo's data preparation tokenized one document per tokenizer call, and a fast tokenizer's regex pre-tokenizer slows
per character as a text grows. Six small changes under `halo/data` remove that cost without changing any output:
raw-text and chat rows are tokenized one batch per call (`pipeline/text_rows.py`, `preprocessed/tokenization.py`,
`chat_render.py`); long texts are encoded in pieces cut only after a line break that a letter or digit follows, for
tokenizers whose pre-tokenizer provably splits there anyway, Inkling 2's o200k-style one among them
(`split_encode.py`); text rows read their token ids straight from the fast tokenizer's backend when the
tokenizer call would add nothing to them, so no attention masks or per-key lists are built (`split_encode.py`,
`pipeline/text_rows.py`); labels are built in the tokenize map and rejected rows dropped with an Arrow mask
(`pipeline/rejected_rows.py`); map callables are inherited by forked workers instead of pickled per shard
(`pipeline/coordinated_map.py`); and a large local JSON Lines file loads in parallel shards (`sources/jsonl_shards.py`).
Every output batch is byte-identical to the base commit's.

## Result

On the reference row `inkling2-small-tokenization-cpu16` (FineWeb-Edu `sample-10BT`, 16 map workers on 16 pinned CPUs, a cold run of the whole
pinned sample per launch, 3 interleaved repeats per side, no seed): 3,524,383.0 text-tokens/s on the base
commit, 5,373,418.7 with this change, 1.525x. Checks passed on every repeat: inputs, batch_digests,
cold_launches, whole_launch. Measured CPU only on a 32-vCPU machine (GCP n2d-standard-32).

| Point | Base (text-tokens/s) | This change | Speedup |
|---|---|---|---|
| whole sample | 3,524,383.0 | 5,373,418.7 | 1.525x |

The same branch on the data-processing row `inkling2-small-data-processing-cpu16`, same machine and run: 2,844.3 to
4,193.9 rows/s, 1.475x, every check passed (the second artifact). The changed code is the same as in
our `opt-hf` entry (measured there on Qwen3's rows), where its data-pipeline tests (`tests/cpu/data`) passed: 1,778
passed, 303 skipped.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16
```

CPU only, 16 CPUs or more (the row pins 16 map workers); about 5 minutes from an empty scratch root and HF cache,
the tokenizer download and the data build included. The full comparison is
`compare.py run inkling2-small-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`, then `compare.py report`.

## What it builds on

Nothing beyond Halo and the libraries it already uses (Hugging Face `datasets` and `tokenizers`).

## Limits

Piecewise encoding applies only to tokenizers whose pre-tokenizer pattern and normalizer are on an explicit
allow-list (o200k-style, cl100k-style and its single-digit variant; no normalizer or NFC); any other tokenizer is
encoded whole, as before. Measured on one 32-vCPU cloud machine, 3 repeats per side; other CPUs will give other
absolute rates.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Mandark-droid, 2026-12-08
