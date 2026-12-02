## SFT rows (`sft_teacher`)

903 answers from six open-weight teachers on 473 of the 742 training items (RCAEval 511, ORCA-bench 319,
OpenRCA 73 rows). Each row is the item prompt as the eval sends it (no system turn) and the teacher's turn: its
thinking as `reasoning_content` and its visible answer as `content`. `source` names the teacher.

| Teacher | Served by | Rows |
|---|---|---|
| zai-org/GLM-5.3-Flash | Nebius Token Factory | 165 |
| mistral-small-2603 (Mistral Small 4) | Mistral | 159 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | Nebius Token Factory | 156 |
| reflection/beam | Nebius Token Factory | 155 |
| thinkingmachines/Inkling-2-Small | Nebius Token Factory | 141 |
| MiniMaxAI/MiniMax-M3.1-Flash | Nebius Token Factory | 127 |

How rows were kept:
- 4 to 7 sampled answers per item (temperature 0.8). Kept only answers that score strict on `reward.py`, that
  finished (not cut by the token limit), and that came with thinking; at most two distinct answers per item, taken
  from different teachers where possible.
- A second check by an LLM labeler, Meta's Muse Ember (`muse-ember-1.0`, used only to label; it wrote no text in
  this data). It read each kept answer's thinking and flagged those that reach the right answer by guessing or
  against the evidence (94 flagged); a flagged answer was replaced by the item's next answer that passed.
- Rows longer than ~7,400 tokens were left out, so none is cut at the SFT `max_length` of 8,192.

The SFT training file is `sft_teacher` plus the 299 `sft_itbench` rows (task types `fault_classification` and
`fault_symptoms`, a fixed-seed sample of 400) that the same labeler did not flag as a question that no longer matches
its answer (101 flagged). Labels: `labels/itbench_labels.jsonl` and `labels/teacher_labels.jsonl` (`ok: false` =
flagged). Rebuild the file with `python -m inkling_sre.build_training sft ... --itbench <sft_itbench> --drop_labels
labels/itbench_labels.jsonl labels/teacher_labels.jsonl` from the code repository.
