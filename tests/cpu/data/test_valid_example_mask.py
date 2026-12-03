"""The Arrow rejected-row filter keeps exactly the rows the row predicate keeps."""

import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict

from halo.data.pipeline.coordinated_map import coordinated_filter_rejected
from halo.data.pipeline.rejected_rows import has_integer_list_columns, is_valid_example, valid_example_mask

ROWS = [
    {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1]},
    {"input_ids": [0], "attention_mask": [0]},  # the rejection row
    {"input_ids": [], "attention_mask": []},
    {"input_ids": [3], "attention_mask": [0, 1]},
    {"input_ids": None, "attention_mask": [1]},
    {"input_ids": [4, 4], "attention_mask": None},
    {"input_ids": [9], "attention_mask": [0, 0, 0]},
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _table(rows, with_mask=True):
    cols = {"input_ids": pa.array([r["input_ids"] for r in rows], pa.list_(pa.int32()))}
    if with_mask:
        cols["attention_mask"] = pa.array([r["attention_mask"] for r in rows], pa.list_(pa.int8()))
    return pa.table(cols)


@pytest.mark.parametrize("with_mask", [True, False])
def test_mask_matches_the_row_predicate(with_mask):
    table = _table(ROWS, with_mask)
    expected = [is_valid_example(row) for row in table.to_pylist()]
    assert valid_example_mask(table) == expected
    for start, stop in ((1, 5), (3, 7), (2, 3)):  # sliced batches carry list offsets
        assert valid_example_mask(table.slice(start, stop - start)) == expected[start:stop]
    chunked = pa.concat_tables([table.slice(0, 3), table.slice(3)])  # several chunks per column
    assert valid_example_mask(chunked) == expected


def test_only_integer_list_columns_take_the_arrow_filter():
    assert has_integer_list_columns(_table(ROWS).schema)
    assert has_integer_list_columns(_table(ROWS, with_mask=False).schema)
    assert not has_integer_list_columns(pa.schema([("prompt", pa.string())]), "prompt")
    assert not has_integer_list_columns(pa.schema([("input_ids", pa.list_(pa.float32()))]))


def test_filter_keeps_the_same_rows_and_format():
    rows = [r for r in ROWS if r["input_ids"] is not None] * 300
    expected = [r for r in rows if is_valid_example(r)]
    dataset = Dataset.from_list(rows)
    filtered = coordinated_filter_rejected(dataset, num_proc=2)
    assert filtered.format["type"] is None
    assert filtered.to_list() == expected
    split = coordinated_filter_rejected(DatasetDict({"train": dataset, "test": dataset.select(range(7))}), num_proc=1)
    assert split["train"].to_list() == expected
    assert split["test"].to_list() == [r for r in rows[:7] if is_valid_example(r)]


def test_text_columns_keep_the_row_filter():
    dataset = Dataset.from_list([{"prompt": "a"}, {"prompt": " "}, {"prompt": "b"}])
    assert coordinated_filter_rejected(dataset, filter_field="prompt", num_proc=1)["prompt"] == ["a", "b"]
