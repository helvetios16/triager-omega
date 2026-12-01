import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "build_ts_splits_mod",
    Path(__file__).resolve().parents[1] / "scripts" / "benchmarks" / "typescript" / "build_ts_splits.py",
)
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MOD)
build_ts_splits = _MOD.build_ts_splits


def _make_csv(path: Path, rows: list[tuple[int, str, str]]) -> Path:
    df = pd.DataFrame(rows, columns=["issue_number", "owner", "text"])
    df.to_csv(path, index=False)
    return path


def test_build_ts_splits_creates_non_overlapping_partitions(tmp_path: Path) -> None:
    train_rows = [(i, "alice" if i % 2 == 0 else "bob", f"issue {i}") for i in range(1, 21)]
    test_rows = [(i, "alice", f"test {i}") for i in range(21, 26)]
    train_csv = _make_csv(tmp_path / "train.csv", train_rows)
    test_csv = _make_csv(tmp_path / "test.csv", test_rows)
    out_dir = tmp_path / "splits"

    paths = build_ts_splits(train_csv, test_csv, out_dir, val_frac=0.2)

    ti = pd.read_csv(paths["traininner"])
    val = pd.read_csv(paths["val"])
    tr = pd.read_csv(paths["train"])
    te = pd.read_csv(paths["test"])

    assert len(ti) + len(val) == len(tr) == 20
    assert len(te) == 5
    assert int(ti["issue_number"].max()) < int(val["issue_number"].min())
    assert set(val["owner"]).issubset(set(ti["owner"]))


def test_build_ts_splits_rejects_unseen_val_owner(tmp_path: Path) -> None:
    train_rows = [(i, "alice", f"issue {i}") for i in range(1, 18)] + [
        (18, "charlie", "issue 18"),
        (19, "alice", "issue 19"),
        (20, "alice", "issue 20"),
    ]
    test_rows = [(21, "alice", "test 21")]
    train_csv = _make_csv(tmp_path / "train.csv", train_rows)
    test_csv = _make_csv(tmp_path / "test.csv", test_rows)

    with pytest.raises(ValueError, match="Etiquetas en val ausentes en traininner"):
        build_ts_splits(train_csv, test_csv, tmp_path / "splits", val_frac=0.2)


def test_build_ts_splits_refuses_overwrite_without_flag(tmp_path: Path) -> None:
    train_rows = [(i, "alice", f"issue {i}") for i in range(1, 11)]
    test_rows = [(11, "alice", "test 11")]
    train_csv = _make_csv(tmp_path / "train.csv", train_rows)
    test_csv = _make_csv(tmp_path / "test.csv", test_rows)
    out_dir = tmp_path / "splits"

    build_ts_splits(train_csv, test_csv, out_dir, val_frac=0.2)
    with pytest.raises(FileExistsError):
        build_ts_splits(train_csv, test_csv, out_dir, val_frac=0.2)
