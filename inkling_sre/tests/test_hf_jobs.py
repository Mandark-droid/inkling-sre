import subprocess

import pytest

from inkling_sre.launch.hf_jobs import main, step_command

BASE = ["--bucket", "u/b", "--commit", "abc", "--repo", "https://example.invalid/r.git"]


def command(argv, capsys):
    main(argv + BASE)
    out = capsys.readouterr().out
    assert "dry run: nothing submitted" in out
    import json
    spec = json.loads(out[:out.index("dry run")])
    cmd = spec["command"][2]
    # the generated shell parses
    subprocess.run(["bash", "-n", "-c", cmd], check=True)
    return spec, cmd


def test_dpo_folds_sft_then_checks_on_longest_pairs_then_trains(capsys):
    spec, cmd = command(["dpo", "--adapters", "/outputs/ck/sft", "--tag", "dpo1"], capsys)
    assert spec["image"].startswith("public.ecr.aws/whitecircle/halo")
    fold = cmd.index("merge_attention_lora --base /tmp/base --adapter /outputs/ck/sft --out /tmp/fold1")
    check = cmd.index("--output_dir=/tmp/dpo_check_out --max_steps=2")
    full = cmd.index("--output_dir=/outputs/checkpoints/dpo1")
    assert fold < check < full
    assert cmd.count("--model_name_or_path=/tmp/fold1") == 2
    assert "dpo.longest.jsonl" in cmd and "ln -sfn /outputs/data /workspace/data/inkling-sre" in cmd[check:full]
    with pytest.raises(SystemExit):
        step_command(type("A", (), {"step": "dpo", "adapters": "", "adapter": "", "repo": "r", "commit": "c"})())


def test_eval_folds_chain_in_order_and_serves_base_after_stopping_the_first_server(capsys):
    _, cmd = command(["evaluate_sglang", "--adapters", "/o/sft,/o/dpo", "--seeds", "0,1,2", "--base_seeds", "1,2",
                      "--tag", "dpo"], capsys)
    assert cmd.index("--adapter /o/sft --out /tmp/fold1") < cmd.index("--base /tmp/fold1 --adapter /o/dpo --out /tmp/fold2")
    assert "--model-path /tmp/fold2" in cmd and "--model-path /tmp/base" in cmd
    assert cmd.index("eval_dpo_sglang_seed2") < cmd.index("kill -TERM -- -$SRV") < cmd.index("--model-path /tmp/base")
    assert "eval_base_sglang_seed1" in cmd and "eval_base_sglang_seed2" in cmd
    assert cmd.count("setsid python3 -m sglang.launch_server") == 2
    # each server starts after a `;`, never at the end of an `&&` chain (its `&` would background that chain)
    for part in cmd.split("setsid python3 -m sglang.launch_server")[:-1]:
        assert part.rstrip().endswith("HF_HOME=/tmp/hf") and part.rstrip()[:-len("HF_HOME=/tmp/hf")].rstrip()[-1] == ";"


def test_sample_and_grpo_take_folded_models(capsys):
    _, cmd = command(["sample_sglang", "--adapters", "/o/sft", "--items", "dpo_items.jsonl", "--tag", "sft"], capsys)
    assert "--model-path /tmp/fold1" in cmd and "/outputs/data/dpo_items.jsonl" in cmd
    _, cmd = command(["grpo", "--adapters", "/o/sft,/o/dpo", "--tag", "g", "--max_steps", "3"], capsys)
    assert "--model_name_or_path=/tmp/fold2" in cmd and "--max_steps=3" in cmd
    _, cmd = command(["grpo", "--adapters", "/o/sft", "--tag", "g", "--train_args=--learning_rate=1e-4"], capsys)
    assert cmd.endswith("--learning_rate=1e-4")
    with pytest.raises(SystemExit):
        main(["grpo", "--train_args=rm -x"] + BASE)
    _, cmd = command(["grpo", "--tag", "g"], capsys)
    assert "--model_name_or_path=thinkingmachines/Inkling-2-Mini" in cmd and "merge_attention_lora" not in cmd
