import math

import pytest

from inkling_sre.row_nll import mean_nll


def test_mean_nll_reads_the_assistant_positions_only():
    ids = [5, 6, 7, 8]
    lp = [None, {"6": {"logprob": -9.0}}, {"7": {"logprob": -1.0}}, {"8": -3.0}]
    assert mean_nll(lp, 2, ids) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        mean_nll([None, {}, {}, {}], 2, ids)


def test_assistant_span_with_the_real_template():
    tok = pytest.importorskip("transformers").AutoTokenizer
    try:
        t = tok.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    except Exception:
        pytest.skip("tokenizer not cached")
    from inkling_sre.row_nll import assistant_span
    msgs = [{"role": "user", "content": "QQQ digest"},
            {"role": "assistant", "content": "ROOT_CAUSE_COMPONENT: a", "reasoning_content": "think"}]
    ids, start = assistant_span(t, msgs, "low")
    tail = t.decode(ids[start:])
    assert "think" in tail and "ROOT_CAUSE_COMPONENT: a" in tail and "QQQ" not in tail and tail.startswith("<|message_model|>")
    assert not math.isnan(start)
