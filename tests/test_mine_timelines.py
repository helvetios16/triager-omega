import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

_SPEC = importlib.util.spec_from_file_location(
    "mine_openj9_timelines_mod",
    Path(__file__).resolve().parents[1] / "scripts" / "benchmarks" / "openj9" / "mine_openj9_timelines.py",
)
miner = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(miner)


def test_miner_writes_custom_repo_prefix_and_paths(tmp_path: Path, monkeypatch) -> None:
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    pd.DataFrame({"issue_number": [10]}).to_csv(train_csv, index=False)
    pd.DataFrame({"issue_number": [20]}).to_csv(test_csv, index=False)

    out_dir = tmp_path / "ts_out"
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True)
    for num in (10, 20):
        payload = {
            "issue_number": num,
            "created_at": "2024-01-01T00:00:00Z",
            "assignees": ["alice"],
            "timeline": [{"event": "commented", "actor": {"login": "bob"}, "created_at": "2024-01-02T00:00:00Z"}],
        }
        (raw_dir / f"{num}.json").write_text(json.dumps(payload), encoding="utf-8")

    captured_repos: list[str] = []

    class FakeGitHub:
        def __init__(self, repo: str, token: str, cfg) -> None:
            captured_repos.append(repo)

    monkeypatch.setattr(miner, "_GitHub", FakeGitHub)
    monkeypatch.setenv("GITHUB_TOKEN", "dummy-token")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mine_openj9_timelines.py",
            "--train-csv",
            str(train_csv),
            "--test-csv",
            str(test_csv),
            "--repo",
            "microsoft/TypeScript",
            "--out-dir",
            str(out_dir),
            "--raw-dir",
            str(raw_dir),
            "--prefix",
            "ts",
        ],
    )

    miner.main()

    assert captured_repos == ["microsoft/TypeScript"]
    inter = pd.read_parquet(out_dir / "ts_interactions.parquet")
    meta = pd.read_parquet(out_dir / "ts_issue_meta.parquet")
    assert set(inter["issue_number"]) == {10, 20}
    assert set(meta["issue_number"]) == {10, 20}
