#!/usr/bin/env bash
# The one eval command: bash inkling_sre/eval/run_eval.sh <model> <seed> [adapter] [extra run_eval args...]
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL="$1"; SEED="$2"; shift 2
ADAPTER_ARGS=()
if [[ $# -gt 0 && "$1" != --* ]]; then ADAPTER_ARGS=(--adapter "$1"); shift; fi
python -m inkling_sre.eval.run_eval --data inkling_sre/data/eval --model "$MODEL" --seed "$SEED" \
  "${ADAPTER_ARGS[@]}" --out "eval_results_seed${SEED}.json" "$@"
