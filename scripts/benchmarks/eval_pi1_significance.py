"""Exporta rangos por consulta y significancia pareada para PI1 (cruda vs. destilada).

Reutiliza ``cbr_retrieval_openj9.evaluate``, ``eval_ts_sweep.evaluate`` y
``significance_test.compare_ranks`` sobre los artefactos sincronizados en ``omen``
para verificar métricas a 4 decimales y calcular bootstrap pareado y McNemar.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.openj9.cbr_retrieval_openj9 import (  # noqa: E402
    BenchmarkConfig as OpenJ9Config,
    evaluate as eval_openj9,
)
from scripts.benchmarks.significance_test import compare_ranks  # noqa: E402
from scripts.benchmarks.typescript.eval_ts_sweep import (  # noqa: E402
    BenchmarkConfig as TsConfig,
    evaluate as eval_ts,
)


def _ranks_from_scores(scores: np.ndarray, true_idx: np.ndarray) -> np.ndarray:
    """Calcula rangos 0-indexados con desempate estable idéntico a ``rank_metrics``."""
    order = np.argsort(-scores, axis=1, kind="stable")
    return (order == true_idx[:, None]).argmax(axis=1).astype(np.int64)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _run_openj9(stage: Path, out_dir: Path, n_resamples: int, seed: int, cpu: bool) -> dict:
    oj_dir = stage / "openj9" / "distilled"
    raw_tr = pd.read_csv(oj_dir / "openj9_train_raw.csv").drop_duplicates("issue_number")
    raw_te = pd.read_csv(oj_dir / "openj9_test_raw.csv").drop_duplicates("issue_number")
    dist_tr = pd.read_csv(oj_dir / "openj9_train_distilled.csv").drop_duplicates("issue_number")
    dist_te = pd.read_csv(oj_dir / "openj9_test_distilled.csv").drop_duplicates("issue_number")
    if raw_te["issue_number"].tolist() != dist_te["issue_number"].tolist():
        raise ValueError("OpenJ9 test raw y distilled tienen distinto orden de issue_number")

    ranks_by_view: dict[str, np.ndarray] = {}
    metrics_by_view: dict[str, dict] = {}
    for view, tr, te in (("raw", raw_tr, raw_te), ("distilled", dist_tr, dist_te)):
        cfg = OpenJ9Config(
            max_seq_len=384,
            top_k=50,
            tau=2.0,
            vote="sum",
            hybrid=False,
            cpu=cpu,
        )
        res = eval_openj9(cfg, train_df=tr, test_df=te)
        ev = res["evaluations"][0]
        ranks = _ranks_from_scores(ev["scores"], res["true_indices"])
        ranks_by_view[view] = ranks
        metrics_by_view[view] = ev["metrics"]
        _write_json(
            out_dir / f"openj9_ranks_pi1_{view}_dense_k50_tau2_sum.json",
            {
                "issue_ids": [int(x) for x in te["issue_number"].tolist()],
                "modality": view,
                "mode": "dense",
                "k": 50,
                "tau": 2.0,
                "vote": "sum",
                "ranks": ranks.tolist(),
                "metrics": ev["metrics"],
            },
        )

    sig = compare_ranks(ranks_by_view["raw"], ranks_by_view["distilled"], n_resamples=n_resamples, seed=seed)
    _write_json(out_dir / "openj9_sig_pi1_raw_vs_distilled_k50_tau2.json", sig)
    return {"metrics": metrics_by_view, "significance": sig}


def _run_typescript(stage: Path, out_dir: Path, n_resamples: int, seed: int, cpu: bool) -> dict:
    ts_dir = stage / "typescript"
    dist_dir = ts_dir / "distilled"
    emb_dir = ts_dir / "embeddings"
    raw_tr = pd.read_csv(dist_dir / "ts_train_union_raw.csv").drop_duplicates("issue_number")
    raw_te = pd.read_csv(dist_dir / "ts_test_raw.csv").drop_duplicates("issue_number")
    dist_tr = pd.read_csv(dist_dir / "ts_train_union_distilled.csv").drop_duplicates("issue_number")
    dist_te = pd.read_csv(dist_dir / "ts_test_distilled.csv").drop_duplicates("issue_number")
    if raw_te["issue_number"].tolist() != dist_te["issue_number"].tolist():
        raise ValueError("TypeScript test raw y distilled tienen distinto orden de issue_number")

    device = "cpu" if cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = TsConfig(
        max_seq_len=384,
        ks=(50,),
        taus=(2.0,),
        votes=("idf",),
        device=device,
        embeddings_dir=emb_dir,
    )
    res = eval_ts(
        cfg,
        dataframes={"raw": (raw_tr, raw_te), "distilled": (dist_tr, dist_te)},
        cache_dir=emb_dir,
    )

    ranks_map: dict[tuple[str, str], np.ndarray] = {}
    metrics_map: dict[tuple[str, str], dict] = {}
    for view in ("raw", "distilled"):
        view_rows = [r for r in res["results"] if r["modality"] == view]
        details = res["views"][view]
        te_ids = [int(x) for x in (raw_te if view == "raw" else dist_te)["issue_number"].tolist()]
        for item, scores in zip(view_rows, details["score_matrices"], strict=True):
            kind = item["type"]
            ranks = _ranks_from_scores(scores, details["true_indices"])
            ranks_map[(view, kind)] = ranks
            metrics = {k: float(item[k]) for k in ("hit@1", "hit@5", "hit@10", "mrr")}
            metrics_map[(view, kind)] = metrics
            _write_json(
                out_dir / f"ts_ranks_pi1_{view}_{kind}_k50_tau2_idf.json",
                {
                    "issue_ids": te_ids,
                    "modality": view,
                    "mode": kind,
                    "k": 50,
                    "tau": 2.0,
                    "vote": "idf",
                    "ranks": ranks.tolist(),
                    "metrics": metrics,
                },
            )

    sigs = {}
    for kind in ("dense", "hybrid"):
        sig = compare_ranks(ranks_map[("raw", kind)], ranks_map[("distilled", kind)], n_resamples=n_resamples, seed=seed)
        _write_json(out_dir / f"ts_sig_pi1_raw_vs_distilled_{kind}_k50_tau2_idf.json", sig)
        sigs[kind] = sig
    return {
        "metrics": {f"{v}_{k}": m for (v, k), m in metrics_map.items()},
        "significance": sigs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        type=Path,
        default=ROOT / "artifacts" / "reproduccion_desde_local_20261106",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "artifacts" / "reproduccion_desde_local_20261106" / "pi1_sig_omen",
    )
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() and not args.cpu else "cpu"
    oj = _run_openj9(args.stage, args.out_dir, args.n_resamples, args.seed, args.cpu)
    ts = _run_typescript(args.stage, args.out_dir, args.n_resamples, args.seed, args.cpu)
    elapsed = time.monotonic() - t0
    summary = {
        "device": device_name,
        "elapsed_seconds": round(elapsed, 3),
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "openj9": oj,
        "typescript": ts,
    }
    _write_json(args.out_dir / "pi1_sig_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
