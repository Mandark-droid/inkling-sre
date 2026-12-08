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

A root-cause analyst small enough for a laptop: Qwen3.5-0.8B reads a telemetry digest of an incident (RCAEval and OpenRCA microservice incidents, synthetic GenAI-application incidents) and names the failing component and the fault, scored exactly with no judge. Two SFT stages with Halo: first on the base model's own correct answers, then on short targets that quote the incident's own evidence line before the answer. On 410 held-out items strict accuracy rises from 0.083 to 0.388 (+30.5 points, 95% CI +26.5 to +34.6).

## Result

Strict root-cause accuracy, seeds 0 to 2, the eval command (transformers backend) on one H100; thinking off,
temperature 0.6, top_p 0.95, up to 4,096 new tokens.

| Point | Base | Final |
|---|---|---|
| all 410 items | 0.083 | 0.388 |
| GenAI-ops in-distribution, 74 items | 0.113 | 0.559 |
| GenAI-ops held-out family, 74 items | 0.099 | 0.509 |
| OpenRCA in-distribution, 30 items | 0.122 | 0.222 |
| OpenRCA held-out system, 80 items | 0.013 | 0.108 |
| RCAEval in-distribution, 73 items | 0.132 | 0.525 |
| RCAEval held-out system, 79 items | 0.051 | 0.333 |

## How to reproduce

```bash
# both training stages, about 14 minutes on one H100
bash inkling_sre/launch/qwen_rca.sh
# score this model, then the base model
bash inkling_sre/eval/run_eval.sh kshitijthakkar/qwen3.5-0.8b-halo-sre 0 \
  --batch_size 32 --max_prefill 1.2e9
bash inkling_sre/eval/run_eval.sh Qwen/Qwen3.5-0.8B 0 \
  --batch_size 32 --max_prefill 1.2e9
```

## What it builds on

RCAEval (https://huggingface.co/datasets/phamquiluan/RCAEval) and OpenRCA (https://github.com/microsoft/OpenRCA) for
incidents; Qwen/Qwen3.5-0.8B; Halo for training.

## Limits

A 0.8B model: most incidents are still wrong, OpenRCA above all. RCAEval in-distribution incidents repeat the system, component and fault of training incidents, so the held-out system is the better measure of generalisation. The OpenRCA training turns were written by a larger model. Trained and scored on one H100 with the recipe's sdpa attention and no packing. The host's driver was 570, below Halo's R580 floor, so the image ran on CUDA's forward compatibility.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Mandark-droid, 2026-12-08
