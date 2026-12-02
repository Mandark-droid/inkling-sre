"""Fault labels shown in prompts, shared by the adapters and the scorer. Standard library only (the eval imports it).

RCAEval prompts list each label with its description, e.g. `cpu (CPU stress)`. A model may answer with the label,
the description, or both as displayed; all three name the same label, so the scorer maps them to it.
"""

RCAEVAL_FAULTS = {
    "RE1": {"cpu": "CPU stress", "mem": "memory stress", "disk": "disk I/O stress", "delay": "network delay",
            "loss": "network packet loss"},
    "RE2": {"cpu": "CPU stress", "mem": "memory stress", "disk": "disk I/O stress", "delay": "network delay",
            "loss": "network packet loss", "socket": "socket exhaustion"},
    "RE3": {f"f{i}": f"code-level fault F{i}" for i in range(1, 6)},
}


def rcaeval_aliases(normalize) -> dict[str, str]:
    """normalized alias -> label, for every way a prompt displays a label."""
    out = {}
    for faults in RCAEVAL_FAULTS.values():
        for label, desc in faults.items():
            for alias in (label, desc, f"{label} ({desc})"):
                out[normalize(alias)] = label
    return out
