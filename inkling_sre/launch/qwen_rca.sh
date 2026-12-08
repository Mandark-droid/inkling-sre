#!/usr/bin/env bash
# Both training stages of the Qwen3.5-0.8B model on one GPU. The final model is outputs/qwen-stage2/checkpoint-305.
set -euo pipefail
cd "$(dirname "$0")/../.."
python scripts/training/sft.py inkling_sre/configs/sft-qwen-stage1.yaml --report_to=none
python scripts/training/sft.py inkling_sre/configs/sft-qwen-stage2.yaml --report_to=none
