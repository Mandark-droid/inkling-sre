# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: white-circle, nebius
- Team lead: @Mandark-droid
- Branch of the public fork that holds the final code: inkling-sre

## What changed and why

An environment for root-cause analysis of incidents: RCAEval and OpenRCA microservice incidents and a synthetic
GenAI-application benchmark, each turned into a compact telemetry digest with an exact, judge-free score
(`inkling_sre/`). On it, a LoRA adapter for Inkling-2-Mini is trained with Halo by self-distillation: the base model
answers training incidents with a short fault-signature guide in its prompt, its own correct answers are kept, and
it is trained on them without the guide (`inkling_sre/selfdistill.py`, `inkling_sre/configs/sft-mini-lora-v81.yaml`).
The training text is the model's own, so its style and length stay its own; an earlier SFT on other models' answers
lost to the base model.

## Result

Strict root-cause accuracy on 410 held-out eval items, seeds 0, 1 and 2: base 0.463, adapter 0.498 (fraction of eval
items). Base and adapter were served by the same vLLM engine (the adapter as an exact LoRA) on one RTX PRO 6000;
reasoning effort low, temperature 0.6, top_p 0.95, up to 4,096 new tokens. Training: one H200.

| Point | Base | Adapter |
|---|---|---|
| all 410 items | 0.463 | 0.498 |
| GenAI-ops in-distribution, 74 items | 0.730 | 0.874 |
| GenAI-ops held-out family, 74 items | 0.811 | 0.847 |
| OpenRCA in-distribution, 30 items | 0.133 | 0.167 |
| OpenRCA held-out system, 80 items | 0.167 | 0.183 |
| RCAEval in-distribution, 73 items | 0.425 | 0.429 |
| RCAEval held-out system, 79 items | 0.346 | 0.325 |

## How to reproduce

```bash
python scripts/training/sft.py inkling_sre/configs/sft-mini-lora-v81.yaml --report_to=none
```

One H200, about 40 minutes; the config reads the `sft_selfdistill` rows from the Hub. Score a model with
`bash inkling_sre/eval/run_eval.sh thinkingmachines/Inkling-2-Mini <seed> kshitijthakkar/inkling-halo-sre`.
The numbers above were measured on vLLM; the steps are in `inkling_sre/README.md`, "Scoring on vLLM".

The branch also changes Halo itself: faster data preparation with the same token ids (the optimization entries of
this fork) and an opt-in offline GRPO flag, `completion_after_generation_prompt`.

## What it builds on

RCAEval (https://huggingface.co/datasets/phamquiluan/RCAEval) and OpenRCA (https://github.com/microsoft/OpenRCA)
for incidents; Halo for training.

## Limits

Most of the gain is on GenAI-ops in-distribution families; the held-out family and OpenRCA gain less, and the adapter
has no OpenRCA training rows. RCAEval and OpenRCA together go from 0.289 to 0.293. On RCAEval, memory and delay faults
were learned on training incidents, but the gain did not carry over; disk and packet-loss faults did not move. Offline
GRPO with White Circle grading was also run and did not pass its pre-set gate. The measured numbers come from vLLM; the
eval command runs the transformers backend, on which three seeds of the base model averaged 0.462 (vLLM 0.463) and the adapter
has not been scored.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Mandark-droid, 2026-12-08
