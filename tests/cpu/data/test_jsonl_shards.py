"""A JSON Lines file loaded in shards matches the single-file load row for row, schema included."""

import json

import pytest
from datasets import load_dataset
from datasets.exceptions import DatasetGenerationError

from halo.data.sources.jsonl_shards import load_local_jsonl, no_download_count, shard_bounds

CHUNK = 4096


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _row(i, late_key=False):
    """Chat rows whose turns vary in shape, the case the builder stores as JSON; ``late_key`` adds a top-level key
    past the first chunk."""
    turn = {"role": "assistant", "content": f"answer {i} " + "x" * (i % 37)}
    if i % 3 == 0:
        turn["reasoning_content"] = f"because {i}"
    if i % 5 == 0:
        turn["tool_calls"] = [{"name": "grep", "arguments": {"pattern": str(i), "n": i}}]
    row = {"messages": [{"role": "user", "content": f"q{i}"}, turn], "id": i}
    if late_key and i > 600:
        row["late"] = "yes"
    return row


def _write(path, late_key=False):
    path.write_text("".join(json.dumps(_row(i, late_key)) + "\n" for i in range(1500)), encoding="utf-8")
    return str(path)


@pytest.fixture
def jsonl(tmp_path):
    return _write(tmp_path / "rows.jsonl")


def test_bounds_cover_the_file_at_line_ends(jsonl):
    data = open(jsonl, "rb").read()
    bounds = shard_bounds(jsonl, 6, first_min_bytes=CHUNK)
    assert bounds[0][0] == 0 and bounds[-1][1] == len(data)
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    assert all(data[end - 1 : end] == b"\n" for _, end in bounds)
    assert bounds[0][1] > CHUNK


def test_sharded_load_matches_the_single_file_load(jsonl, tmp_path):
    with no_download_count():
        single = load_dataset("json", data_files=jsonl, chunksize=CHUNK)["train"]
    sharded = load_local_jsonl(jsonl, str(tmp_path / "shards"), num_proc=4, chunksize=CHUNK)["train"]
    assert sharded.features == single.features
    assert sharded.data.table.combine_chunks().equals(single.data.table.combine_chunks())
    again = load_local_jsonl(jsonl, str(tmp_path / "shards"), num_proc=4, chunksize=CHUNK)["train"]
    assert again.to_list() == single.to_list()


def test_a_small_file_takes_the_single_file_load(jsonl, tmp_path):
    loaded = load_local_jsonl(jsonl, str(tmp_path / "shards"), num_proc=4)
    assert not (tmp_path / "shards").exists()
    assert len(loaded["train"]) == 1500


def test_a_key_past_the_first_chunk_is_refused_as_in_a_single_file_load(tmp_path):
    path = _write(tmp_path / "late.jsonl", late_key=True)
    with no_download_count(), pytest.raises(DatasetGenerationError):
        load_dataset("json", data_files=path, chunksize=CHUNK)
    with pytest.raises(DatasetGenerationError):
        load_local_jsonl(path, str(tmp_path / "shards"), num_proc=4, chunksize=CHUNK)
