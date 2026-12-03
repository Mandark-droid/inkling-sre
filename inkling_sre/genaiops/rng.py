"""Seeded random streams: one independent stream per purpose, derived by hashing its keys, so adding a draw in one
place never shifts the draws anywhere else."""

import hashlib
import math
import random


def derive(*keys) -> int:
    digest = hashlib.sha256("\x1f".join(str(k) for k in keys).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def stream(*keys) -> random.Random:
    return random.Random(derive(*keys))


def hex_id(nbytes: int, *keys) -> str:
    return hashlib.sha256("\x1f".join(str(k) for k in keys).encode("utf-8")).hexdigest()[: 2 * nbytes]


def lognormal(rng: random.Random, median: float, spread: float) -> float:
    """A positive draw around ``median``; ``spread`` is sigma of the underlying normal."""
    return median * math.exp(rng.gauss(0.0, spread))
