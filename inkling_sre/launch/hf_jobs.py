"""inkling-sre on Hugging Face Jobs: the same steps as modal_app.py, on one H200 (`--flavor h200`), Halo 1.3.0 image.

The job clones this repository at a pushed commit and puts its `halo`, `scripts` and `inkling_sre` in place of the
image's, so what ran is exactly a commit of the public branch (the image supplies the dependencies). Data and checkpoints live in a private HF Storage Bucket mounted at
/outputs (data/ uploaded with `hf buckets cp`, checkpoints written by the jobs).

    python -m inkling_sre.launch.hf_jobs <step> --bucket <user>/inkling-sre --commit <sha> [step options] [--submit]

Without --submit it prints the job spec and submits nothing (no cost). Steps: smoke, evaluate, evaluate_sglang,
sample_sglang (GRPO samples from the policy on SGLang), sft, merge, grpo.
Runs are dry-run by default; pass --submit to launch (each run is billed).
"""

from __future__ import annotations

import argparse
import json
import shlex

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SGLANG_IMAGE = "lmsysorg/sglang:inkling-2-mini"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
OUT = "/outputs"


def setup(repo: str, commit: str) -> str:
    return " && ".join([
        f"git clone -q {shlex.quote(repo)} /tmp/src",
        f"git -C /tmp/src checkout -q {shlex.quote(commit)}",
        # the branch's own Halo (its base commit), not the image's copy: the image predates the Halo update that
        # trains an Inkling message's thinking with its answer; the image's copies are moved aside
        "mv /workspace/halo /tmp/image_halo && mv /workspace/scripts /tmp/image_scripts",
        "cp -r /tmp/src/halo /tmp/src/scripts /tmp/src/inkling_sre /workspace/",
        f"mkdir -p {OUT}/checkpoints {OUT}/results {OUT}/hf /workspace/data",
        f"ln -sfn {OUT}/data /workspace/data/inkling-sre",
        "cd /workspace",
    ])


def sglang_setup(repo: str, commit: str) -> str:
    """The SGLang image has no Halo: the eval package alone, run from the clone."""
    return " && ".join([
        f"git clone -q {shlex.quote(repo)} /tmp/src",
        f"git -C /tmp/src checkout -q {shlex.quote(commit)}",
        f"mkdir -p {OUT}/results",
        "cd /tmp/src",
    ])


def sglang_serve(model: str, tag: str, concurrency: int, seed: int, reasoning_parser: bool = True) -> str:
    """Start SGLang in the background and poll until it answers; stop if it died (its log is in the bucket).
    Without the reasoning parser the server returns the turn's text whole, for samples kept with their special
    tokens (gen_teacher.py --raw)."""
    parser = " --reasoning-parser inkling" if reasoning_parser else ""
    serve = (f"HF_HOME=/tmp/hf python3 -m sglang.launch_server --model-path {shlex.quote(model)} "
             f"--served-model-name policy --host 127.0.0.1 --port 8000 --context-length 16384 --tp-size 1 "
             f"--mem-fraction-static 0.85 --max-running-requests {concurrency}{parser} "
             f"--random-seed {seed} > {OUT}/results/sglang_{tag}.log 2>&1 &")
    wait = ("SRV=$!; until python3 -c \"import urllib.request as u; "
            "u.urlopen('http://127.0.0.1:8000/v1/models', timeout=3)\" 2>/dev/null; "
            "do kill -0 $SRV || exit 1; sleep 5; done")
    return f"{serve} {wait}"


def step_command(args: argparse.Namespace) -> str:
    if args.step == "smoke":
        base = (f"python -m inkling_sre.eval.run_eval --data inkling_sre/data/eval --model {BASE_MODEL} "
                f"--limit {args.limit} --seed 0 --temperature 0")
        run = (f"{base} --batch_size 1 --out {OUT}/results/smoke_b1.json && "
               f"{base} --batch_size 8 --out {OUT}/results/smoke_b8.json && "
               f"python -m inkling_sre.eval.check_batching {OUT}/results/smoke_b1.json {OUT}/results/smoke_b8.json")
    elif args.step == "evaluate":
        adapter = f" {shlex.quote(args.adapter)}" if args.adapter else ""
        run = (f"bash inkling_sre/eval/run_eval.sh {shlex.quote(args.model)} {args.seed}{adapter} "
               f"--out {OUT}/results/eval_{args.tag}_seed{args.seed}.json --batch_size {args.batch_size}"
               + (f" --ids {shlex.quote(args.ids)}" if args.ids else "")
               + (f" --max_new_tokens {args.max_new_tokens}" if args.max_new_tokens else ""))
    elif args.step == "evaluate_sglang":
        # SGLang's Inkling-2-Mini image (registers the looped architecture), the server inside the job; the eval's
        # OpenAI backend sends the same prompts, sampling and reasoning effort as the transformers backend
        # one server boot (weights, CUDA graphs: ~10 min) serves every seed; the weights go to the job's local disk,
        # since a 19 GB download through the bucket mount took 13 min
        # an attention LoRA (a Halo save) is merged into the release first (inkling_sre/merge_attention_lora.py):
        # the engine then loads the release layout it knows, packed experts untouched
        name, prep = args.model, ""
        if args.adapter:
            prep = (f"HF_HOME=/tmp/hf python3 -c \"from huggingface_hub import snapshot_download as s; "
                    f"s('{args.model}', local_dir='/tmp/base')\" && python3 -m inkling_sre.merge_attention_lora "
                    f"--base /tmp/base --adapter {shlex.quote(args.adapter)} --out /tmp/merged && "
                    f"cp /tmp/merged/merge_report.json {OUT}/results/merge_report_{args.tag}.json || exit 1; ")
            name = "/tmp/merged"
        seeds = [int(s) for s in str(args.seeds or args.seed).split(",")]
        limit = f" --limit {args.limit}" if args.limit else ""
        evals = " && ".join(
            f"python3 -m inkling_sre.eval.run_eval --data inkling_sre/data/eval --model policy --backend openai "
            f"--base_url http://127.0.0.1:8000/v1 --seed {s} --workers {args.concurrency}{limit} "
            f"--out {OUT}/results/eval_{args.tag}_sglang_seed{s}.json" for s in seeds)
        run = f"{prep}{sglang_serve(name, args.tag, args.concurrency, seeds[0])} && {evals}"
        # `;` not `&&` before the server: `a && b &` would put the whole setup chain (and its cd) in the background
        return f"{sglang_setup(args.repo, args.commit)} || exit 1; {run}"
    elif args.step == "sample_sglang":
        # GRPO groups from the policy itself: K samples per train item at the eval's sampling settings, each turn
        # kept whole (special tokens) so build_training.py can split it exactly and Halo renders back the sampled
        # tokens. gen_teacher.py appends row by row and skips done (item, sample) pairs, so a timeout keeps the work
        # and a rerun resumes. A 4-item gate first: if under 90% of the turns split exactly, stop before the bulk.
        items = f"{OUT}/data/{args.items}"
        out = f"{OUT}/results/samples_{args.tag}.jsonl"
        gate_out = f"{OUT}/results/samples_{args.tag}_gate.jsonl"
        # SGLang's native /generate: its OpenAI chat layer turns on Inkling's reasoning parser by default and drops
        # special tokens, so the turn came back unsplittable there; the tokenizer comes from the server's local cache
        common = (f"HF_HOME=/tmp/hf python3 -m inkling_sre.gen_teacher --items {items} --model policy "
                  f"--base_url http://127.0.0.1:8000/v1 --api_key_env none --provider sglang --native --raw "
                  f"--no_system --reasoning_effort low --temperature 0.6 --max_tokens 4096")
        gate = (f"{common} --limit 4 --samples 2 --workers 8 --out {gate_out} && python3 -c \"import json,sys; "
                f"r=[json.loads(l) for l in open('{gate_out}')]; ok=sum(x.get('turn_ok') is True for x in r); "
                f"print('gate turn_ok', ok, 'of', len(r)); sys.exit(0 if r and ok >= 0.9 * len(r) else 1)\"")
        bulk = f"{common} --samples {args.samples} --workers {args.concurrency} --out {out}"
        run = f"{sglang_serve(args.model, args.tag, args.concurrency, 0, reasoning_parser=False)} && {gate} && {bulk}"
        return f"{sglang_setup(args.repo, args.commit)} || exit 1; {run}"
    elif args.step == "sft":
        run = (f"python scripts/training/sft.py inkling_sre/configs/sft-mini-lora.yaml "
               f"--output_dir={OUT}/checkpoints/inkling-sre-sft --report_to=none")
    elif args.step == "merge":
        run = (f"python scripts/after_training/merge_peft_adapters.py --adapter_dir {shlex.quote(args.adapter)} "
               f"--output_dir {shlex.quote(args.out)} --device_map auto")
    elif args.step == "grpo":
        # the config reads data/inkling-sre/grpo.jsonl (Halo takes no --dataset override): the bucket's data/grpo.jsonl
        # holds the smoke rows for the smoke run and the scored groups for the real one
        steps = f" --max_steps={args.max_steps} --save_steps={args.max_steps}" if args.max_steps else ""
        # tokenize in process: the default forks up to 64 workers from a process that already holds the model, and a
        # worker died during the second tokenizing pass (the eval placeholder, a copy of the train rows)
        run = (f"HALO_DATASET_NUM_PROC=1 python scripts/training/grpo/offline.py inkling_sre/configs/offline-grpo-mini-lora.yaml "
               f"--model_name_or_path={shlex.quote(args.model)} --output_dir={OUT}/checkpoints/{args.tag} "
               f"--report_to=none{steps}")
    else:
        raise SystemExit(f"unknown step {args.step}")
    return f"{setup(args.repo, args.commit)} && {run}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("smoke", "evaluate", "evaluate_sglang", "sample_sglang", "sft", "merge", "grpo"))
    ap.add_argument("--bucket", required=True, help="<user>/<bucket>, private")
    ap.add_argument("--commit", required=True, help="pushed commit of the public branch to run")
    ap.add_argument("--repo", default=None, help="public clone URL (default: this checkout's origin remote)")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", default=f"{OUT}/checkpoints/inkling-sre-sft-merged")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="", help="evaluate_sglang: comma-separated seeds served by one boot, e.g. 0,1,2")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--max_new_tokens", type=int, default=0, help="evaluate: answer cap for a short check (0 = eval default)")
    ap.add_argument("--ids", default="", help="evaluate: item-id file in the repo, to score a fixed subset")
    ap.add_argument("--items", default="grpo_items.jsonl", help="sample_sglang: item file under the bucket's data/")
    ap.add_argument("--samples", type=int, default=4, help="sample_sglang: samples per item (the GRPO group size)")
    ap.add_argument("--max_steps", type=int, default=0, help="grpo: stop after this many steps (smoke runs)")
    ap.add_argument("--limit", type=int, default=10, help="smoke: items; evaluate_sglang: 0 = all")
    ap.add_argument("--concurrency", type=int, default=64, help="evaluate_sglang: requests in flight")
    ap.add_argument("--batch_size", type=int, default=8,
                    help="evaluate: generation batch; time per batch is set by its longest answer, so larger batches "
                         "cost little more. Use the same value for base and ours")
    ap.add_argument("--timeout", default="4h")
    ap.add_argument("--submit", action="store_true", help="actually submit (costs money)")
    args = ap.parse_args(argv)
    if not args.repo:
        import subprocess

        args.repo = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True,
                                   check=True).stdout.strip()

    spec = {
        "image": SGLANG_IMAGE if args.step in ("evaluate_sglang", "sample_sglang") else IMAGE,
        "command": ["bash", "-c", step_command(args)],
        "flavor": "h200",
        "timeout": args.timeout,
        "name": f"inkling-sre-{args.step}",
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{OUT}/hf",
                "PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1"},
    }
    print(json.dumps(spec, indent=1))
    if not args.submit:
        print("dry run: nothing submitted")
        return
    from huggingface_hub import Volume, get_token, run_job

    token = get_token()
    if not token:
        raise SystemExit("run `hf auth login` first")
    job = run_job(**spec, secrets={"HF_TOKEN": token},
                  volumes=[Volume(type="bucket", source=args.bucket, mount_path=OUT)])
    print(f"submitted {job.id} {job.url}")


if __name__ == "__main__":
    main()
