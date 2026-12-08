# inkling-sre

An RL environment for root-cause analysis of microservice incidents, built on Halo, used to post-train
Inkling-2-Mini (Halo Competition, track `ft-inkling`).

## Task

One item is one incident. The prompt is a compact, deterministic digest of the telemetry around the incident, the
candidate components and the allowed fault labels. The model reasons, then ends with a fixed block:

```
ROOT_CAUSE_COMPONENT: <component>
FAULT_TYPE: <label>
ROOT_CAUSE_TIME: <YYYY-MM-DD HH:MM:SS>   # OpenRCA tasks that ask for it
```

Only the final answer text is scored; Inkling's thinking segment never counts (`answer.py`).

## Data

| Source | Use | Items |
|---|---|---|
| [RCAEval](https://huggingface.co/datasets/phamquiluan/RCAEval) (MIT) | train + eval | 735 cases, 3 systems; Train Ticket held out entirely |
| [OpenRCA](https://github.com/microsoft/OpenRCA) | train + eval | Telecom, Bank, Market; Market held out entirely |
| [ORCA-bench](https://github.com/ORCA-bench/ORCA-bench) | train only | 168 items from 42 incident files |
| ITBench-derived SFT rows | SFT only | per-row `apache-2.0`, SRE tasks only (`build_itbench.py`) |
| Teacher trajectories | SFT | open-weight teachers, kept only when they score strict |
| GenAI-ops (synthetic, `genaiops/`) | train + eval | generated; two application families held out entirely |

Splits are frozen in `data/splits/` before any generation or training. RCAEval splits by (system, service, fault)
group, so repetitions of one fault never straddle train and eval. `dedupe.py` checks every training file against
the eval items (ids and word 8-gram Jaccard) before upload.

### GenAI-ops: synthetic incidents in GenAI applications

`python -m inkling_sre.genaiops.build --out <dir> --seed <seed>` generates root-cause tasks for GenAI applications
(RAG assistant, tool agent, multi-agent, self-hosted serving, document pipeline, small-to-large cascade). Each task
simulates a baseline and an incident window request by request and shows the telemetry the
[`genai-otel-instrument`](https://pypi.org/project/genai-otel-instrument/) package records: its span names, attribute
keys, metric names, units and dimensions (metrics it declares but never emits are not used). One of 18 faults is
injected (or none, ~12% of items) with up to three unrelated look-alike changes beside it, at four difficulty levels.
Every item passes two checks: the injected fault is visible in the digest, and a fixed rule set reading only the
digest names the right answer. Labels are exact by construction; the scorer is the RCAEval one (component + fault).
Same seed, same bytes (`manifest.json`). Standard library only.

## Reward and eval (one scorer, `reward.py`)

- RCAEval and ORCA-bench: 1.0 for component and fault type, 0.5 for component only, 0 otherwise.
- OpenRCA: the fraction of scoring points met, as OpenRCA's own `evaluate.py` (time within 60 s, best permutation).
- A missing or incomplete answer block: -0.2.

Deterministic, standard library only: the eval needs no token and no server.

```bash
bash inkling_sre/eval/run_eval.sh thinkingmachines/Inkling-2-Mini <seed> [adapter]
```

It reports, per benchmark and split, mean score, strict accuracy, well-formed rate and truncation rate; the
headline is strict accuracy over all eval items. Strict accuracy is this project's metric: an item counts when every
field it asks for is right (RCAEval: service and fault type; OpenRCA: every scoring point, as OpenRCA's
`evaluate.py` counts them). It is not RCAEval's own ranking metric (AC@k), so the numbers are not RCAEval
leaderboard numbers. Generation runs at `reasoning_effort=low` with up to 4096 new tokens: at the
template's default effort the model reasons past any practical budget.

## Training (one H200)

The submitted adapter is trained by `configs/sft-mini-lora-v81.yaml` on the self-distillation rows
(`selfdistill.py`): the model's own correct turns, sampled with a fault-signature guide in the prompt and trained
without it. The steps below are the earlier route (teacher SFT, then offline GRPO), which did not pass its gate.

1. **SFT** (`configs/sft-mini-lora.yaml`): LoRA r16 on attention, after Halo's verified Mini single-card example.
   Data: strict teacher answers (`gen_teacher.py`, `build_training.py sft`) + filtered ITBench rows.
2. **Offline GRPO** (`configs/offline-grpo-mini-lora.yaml`): Halo refuses adapter sync for Mini, so environmental
   GRPO is not available; the merged SFT model samples K answers per train item on vLLM, the scorer scores them,
   optionally plus a White Circle policy term (`configs/whitecircle-*.{json,yaml}`), and offline GRPO trains on
   the groups (`build_training.py grpo`).

Launchers: `launch/modal_app.py` (Modal) and `launch/hf_jobs.py` (Hugging Face Jobs), same steps.

## Scoring on vLLM

The reported numbers come from one vLLM server holding the base model and the adapter (`vllm/vllm-openai:nightly`,
which has the Inkling 2 model), seeds 0, 1 and 2 for each:

```bash
python -m inkling_sre.export_vllm_adapter --adapters <adapter dir> --out <lora dir>
vllm serve thinkingmachines/Inkling-2-Mini --served-model-name policy --trust-remote-code \
  --enable-lora --lora-modules adapter=<lora dir> --max-lora-rank 16 --lora-target-modules qkvr wo_ud \
  --max-model-len 12288 --limit-mm-per-prompt '{"image":0}' --reasoning-parser inkling --seed 0
python -m inkling_sre.eval.run_eval --data inkling_sre/data/eval --backend openai \
  --base_url http://127.0.0.1:8000/v1 --model policy --seed 0 --out base_s0.json    # then --model adapter
```

## Qwen3.5-0.8B (track `ft-hf`)

The same environment post-trains `Qwen/Qwen3.5-0.8B` in two SFT stages (`configs/sft-qwen-stage1.yaml`, then
`sft-qwen-stage2.yaml` on its result), both run by `launch/qwen_rca.sh`; about 14 minutes on one H100. Stage 1 trains on
the base model's own correct answers, stage 2 on short targets that `short_targets.py` rebuilds byte for byte. Data and
model: `kshitijthakkar/qwen3.5-0.8b-halo-sre` on the Hub. Score a model with
`bash inkling_sre/eval/run_eval.sh <model> <seed> --batch_size 32 --max_prefill 1.2e9`.

## Publishing

`publish.py` stages the Hub dataset (every subset, with a generated card crediting each source) and the model repo
(adapter, plus a card whose numbers come only from `run_eval.py` result files of one backend, which the card names,
mean and spread over seeds). Staging refuses training rows that overlap eval, rows under a licence outside apache-2.0/MIT,
and ids repeated across subsets. It uploads only with `--push`, and then to a private repo.

## Tests

```bash
python -m pytest inkling_sre/tests
```
