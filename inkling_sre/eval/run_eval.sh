#!/usr/bin/env bash
# The one eval command: bash inkling_sre/eval/run_eval.sh <model> <seed> [adapter] [extra run_eval args...]
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL="$1"; SEED="$2"; shift 2
TAG=base
ADAPTER_ARGS=()
if [[ $# -gt 0 && "$1" != --* ]]; then ADAPTER_ARGS=(--adapter "$1"); TAG=adapter; shift; fi
# ${arr[@]+...}: an empty array is an unbound variable under `set -u` on bash < 4.4
python -m inkling_sre.eval.run_eval --data inkling_sre/data/eval --model "$MODEL" --seed "$SEED" \
  ${ADAPTER_ARGS[@]+"${ADAPTER_ARGS[@]}"} --out "eval_results_${TAG}_seed${SEED}.json" "$@"
