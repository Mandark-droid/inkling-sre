# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-0.8B
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @Mandark-droid
- Branch of the public fork that holds the final code: ft-hf
- Write-up: https://huggingface.co/spaces/kshitijthakkar/small-model-root-cause

## What changed and why

A root-cause analyst small enough for a laptop: Qwen3.5-0.8B reads a telemetry digest of an incident (RCAEval and OpenRCA microservice incidents, synthetic GenAI-application incidents) and names the failing component and the fault, scored exactly with no judge. Two SFT stages with Halo: first on the base model's own correct answers, then on short targets that quote the incident's own evidence line before the answer. On 410 held-out items strict accuracy rises from 0.062 to 0.396 (+33.4 points, 95% CI +29.3 to +37.5).

## Result

Strict root-cause accuracy, seeds 0 to 3, base and final model served by the same vLLM engine on one laptop GPU;
thinking off, temperature 0.6, top_p 0.95, up to 4,096 new tokens.

| Point | Base | Final |
|---|---|---|
| all 410 items | 0.062 | 0.396 |
| GenAI-ops in-distribution, 74 items | 0.061 | 0.605 |
| GenAI-ops held-out family, 74 items | 0.098 | 0.568 |
| OpenRCA in-distribution, 30 items | 0.058 | 0.192 |
| OpenRCA held-out system, 80 items | 0.016 | 0.119 |
| RCAEval in-distribution, 73 items | 0.096 | 0.497 |
| RCAEval held-out system, 79 items | 0.044 | 0.304 |

## How to reproduce

```bash
bash inkling_sre/launch/qwen_rca.sh                                   # both training stages, about 40 minutes
# score this model, then the base model
bash inkling_sre/eval/run_eval.sh kshitijthakkar/qwen3.5-0.8b-halo-sre 0 \
  --batch_size 16 --max_prefill 6e8
bash inkling_sre/eval/run_eval.sh Qwen/Qwen3.5-0.8B 0 \
  --batch_size 16 --max_prefill 6e8
```

## What it builds on

RCAEval (https://huggingface.co/datasets/phamquiluan/RCAEval) and OpenRCA (https://github.com/microsoft/OpenRCA) for
incidents; Qwen/Qwen3.5-0.8B; Halo for training.

## Limits

A 0.8B model: most incidents are still wrong, OpenRCA above all. RCAEval in-distribution incidents repeat the system, component and fault of training incidents, so the held-out system is the better measure of generalisation. The OpenRCA training turns were written by a larger model. Trained on a laptop GPU, which Halo does not list as supported, with sdpa attention and no packing; not run on a data-centre card. The eval command runs the transformers backend, not vLLM: on a fixed sample of 41 eval items (seed 0) it scored the base model 4.9% and the final model 29.3%; vLLM gives 6.7% and 31.7% on the same items. Without the causal_conv1d kernel that backend is slow (a few minutes a batch on our laptop).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Mandark-droid, 2026-12-08
