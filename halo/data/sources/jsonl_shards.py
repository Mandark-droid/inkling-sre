"""A large local JSON Lines file loaded by ``datasets``' JSON builder in parallel, with the rows, order and schema of a
single-file load.

The builder parses a file in one process, and a file whose nested fields vary in shape (chat ``messages`` where only
some turns carry ``reasoning_content``) takes its per-line path: every line is parsed and re-encoded in Python. Here the
file is cut at line boundaries into ``num_proc`` shards loaded by ``num_proc`` workers. The builder infers the schema,
and which fields it stores as JSON, from the first chunk of the first file; the first shard holds at least that chunk,
so the inference reads the same bytes as a single-file load and every worker casts to it. Shards keep file order.

The shards are named by the file's content hash and written atomically, so ranks that cut the same file concurrently
write the same files and share one ``datasets`` cache entry.
"""

import contextlib
import hashlib
import os
import uuid
from collections.abc import Iterator

import datasets
from datasets import DatasetDict, load_dataset

# The builder's read chunk (``JsonConfig.chunksize``), from which it infers the schema.
BUILDER_CHUNK_BYTES = 10 << 20
# Below this many chunks a file loads in about a second in one process: cutting it gains nothing.
MIN_SHARDED_CHUNKS = 4


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shard_bounds(path: str, num_shards: int, first_min_bytes: int = BUILDER_CHUNK_BYTES) -> list[tuple[int, int]]:
    """Byte ranges cutting ``path`` at line ends into at most ``num_shards`` parts, the first ending after the line
    that holds byte ``first_min_bytes`` (the builder's first chunk and the line it completes)."""
    size = os.path.getsize(path)
    target = max(size // num_shards, 1)
    bounds, start = [], 0
    with open(path, "rb") as f:
        while start < size and len(bounds) < num_shards - 1:
            want = max(start + target, first_min_bytes if not bounds else 0)
            if want >= size:
                break
            f.seek(want)
            f.readline()  # to the end of the line holding byte `want`
            end = f.tell()
            if end >= size:
                break
            bounds.append((start, end))
            start = end
    bounds.append((start, size))
    return bounds


def write_shards(path: str, cache_dir: str, num_shards: int, chunksize: int = BUILDER_CHUNK_BYTES) -> list[str]:
    """The shard files of ``path`` under ``cache_dir``, named by its content and the cut; each written once,
    atomically."""
    out_dir = os.path.join(cache_dir, "halo_jsonl_shards", f"{_file_sha256(path)[:32]}-{chunksize}")
    os.makedirs(out_dir, exist_ok=True)
    files = []
    with open(path, "rb") as src:
        for i, (start, end) in enumerate(shard_bounds(path, num_shards, chunksize)):
            target = os.path.join(out_dir, f"part-{i:05d}-of-{num_shards:05d}.jsonl")
            files.append(target)
            if os.path.exists(target) and os.path.getsize(target) == end - start:
                continue
            tmp = f"{target}.{uuid.uuid4().hex}.tmp"
            src.seek(start)
            with open(tmp, "wb") as dst:
                remaining = end - start
                while remaining:
                    block = src.read(min(remaining, 8 << 20))
                    dst.write(block)
                    remaining -= len(block)
            os.replace(tmp, target)
    return files


@contextlib.contextmanager
def no_download_count() -> Iterator[None]:
    """A local file is no Hub dataset: skip the builder's download-count request (a network round trip per load)."""
    previous = datasets.config.HF_UPDATE_DOWNLOAD_COUNTS
    datasets.config.HF_UPDATE_DOWNLOAD_COUNTS = False
    try:
        yield
    finally:
        datasets.config.HF_UPDATE_DOWNLOAD_COUNTS = previous


def load_local_jsonl(path: str, cache_dir: str, num_proc: int, chunksize: int = BUILDER_CHUNK_BYTES) -> DatasetDict:
    """``load_dataset("json", data_files=path, chunksize=chunksize)``, read by ``num_proc`` workers when the file
    is large."""
    with no_download_count():
        if num_proc <= 1 or os.path.getsize(path) < MIN_SHARDED_CHUNKS * chunksize:
            return load_dataset("json", data_files=path, chunksize=chunksize, keep_in_memory=False)
        files = write_shards(path, cache_dir, num_proc, chunksize)
        return load_dataset(
            "json", data_files=files, chunksize=chunksize, keep_in_memory=False, num_proc=min(num_proc, len(files))
        )
