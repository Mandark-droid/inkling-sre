"""A multi-worker map whose pool forks hands its workers the callable they inherited, not a pickle of it."""

import pickle

import pytest
from datasets import Dataset

from halo.data.pipeline import coordinated_map as cm


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _make_adder(offset):
    table = list(range(100_000))  # captured state a per-task pickle would carry

    def add(batch):
        return {"y": [x + offset + table[x] - x for x in batch["x"]]}

    return add


def test_a_forking_pool_gets_the_cache_name_alone(monkeypatch):
    monkeypatch.setattr(cm, "_pool_forks_workers", lambda: True)
    fn = _make_adder(1)
    wrapped = cm._PickledOnceCallable(fn, None, "cache-a")
    payload = pickle.dumps(wrapped)
    assert len(payload) < 200
    assert pickle.loads(payload) is fn
    wrapped.release()
    with pytest.raises(RuntimeError, match="holds no callable"):
        pickle.loads(payload)


def test_another_start_method_gets_the_pickled_callable(monkeypatch):
    monkeypatch.setattr(cm, "_pool_forks_workers", lambda: False)
    wrapped = cm._PickledOnceCallable(_make_adder(1), None, "cache-b")
    assert pickle.loads(pickle.dumps(wrapped))({"x": [3]}) == {"y": [4]}
    assert "cache-b" not in cm._fork_shared_callables


@pytest.mark.parametrize("forks", [True, False])
def test_a_multi_worker_map_matches_the_in_process_map(forks, monkeypatch):
    monkeypatch.setattr(cm, "_pool_forks_workers", lambda: forks)
    dataset = Dataset.from_dict({"x": list(range(1000))})
    expected = [x + 5 for x in range(1000)]
    for num_proc in (1, 3):
        out = cm.coordinated_map(dataset, _make_adder(5), desc=f"add {forks} {num_proc}", num_proc=num_proc, batched=True)
        assert out["y"] == expected
    assert not cm._fork_shared_callables
