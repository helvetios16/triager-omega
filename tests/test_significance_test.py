import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "significance_test_mod",
    Path(__file__).resolve().parents[1] / "scripts" / "benchmarks" / "significance_test.py",
)
sig = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(sig)


def test_mcnemar_exact_symmetric_ties_give_p_one() -> None:
    hits_a = np.array([1, 0, 1, 0], dtype=bool)
    hits_b = np.array([0, 1, 1, 0], dtype=bool)
    res = sig.mcnemar_exact(hits_a, hits_b)
    assert res["only_a"] == 1
    assert res["only_b"] == 1
    assert res["p_value"] == pytest.approx(1.0)


def test_compare_ranks_detects_clear_improvement() -> None:
    ranks_a = np.array([3, 4, 5, 2, 6, 4, 3, 5, 7, 4] * 5, dtype=np.int64)
    ranks_b = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0] * 5, dtype=np.int64)
    report = sig.compare_ranks(ranks_a, ranks_b, n_resamples=500, seed=42)
    hit1 = report["metrics"]["hit@1"]
    assert hit1["bootstrap"]["diff_b_minus_a"] == pytest.approx(1.0)
    assert hit1["mcnemar"]["p_value"] < 1e-6
    assert report["metrics"]["mrr"]["bootstrap"]["p_value"] < 0.01


def test_extract_ranks_from_nis_payload() -> None:
    payload = {
        "schema": "triagerx-original-ibr-nis-v1",
        "issue_ids": [101, 102],
        "owners": ["Alice", "Bob"],
        "original_ordered_contributors": [["bob", "alice"], ["bob", "alice"]],
    }
    ids, ranks = sig.extract_ranks_from_payload(payload)
    assert ids == [101, 102]
    assert ranks.tolist() == [1, 0]
