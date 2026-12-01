"""Pruebas de significancia estadística pareadas sobre rankings por consulta.

Compara dos sistemas evaluados sobre exactamente las mismas consultas (en el
mismo orden) usando sus rangos 0-indexados (`rank = 0` es Top-1):
  - Bootstrap pareado (intervalo de confianza al 95 % y valor-p bilateral)
    para Hit@1, Hit@5, Hit@10 y MRR.
  - Prueba exacta de McNemar para aciertos binarios en Top-K.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def extract_ranks_from_payload(payload: dict[str, Any], key: str = "ranks") -> tuple[list[int], np.ndarray]:
    """Extrae (issue_ids, ranks_0_indexed) desde un JSON de exportación compatible."""
    if key in payload and "issue_ids" in payload:
        return [int(x) for x in payload["issue_ids"]], np.asarray(payload[key], dtype=np.int64)
    if "ranks" in payload and "issue_ids" in payload:
        return [int(x) for x in payload["issue_ids"]], np.asarray(payload["ranks"], dtype=np.int64)

    if payload.get("schema") == "triagerx-original-ibr-nis-v1":
        issue_ids = [int(x) for x in payload["issue_ids"]]
        owners = [str(o).lower() for o in payload["owners"]]
        ordered = payload["original_ordered_contributors"]
        ranks = np.asarray(
            [next((idx for idx, dev in enumerate(row) if str(dev).lower() == owner), len(row))
             for row, owner in zip(ordered, owners)],
            dtype=np.int64,
        )
        return issue_ids, ranks

    raise ValueError("El JSON no contiene 'ranks' ni un esquema conocido con orden por consulta")


def mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray) -> dict[str, Any]:
    """Prueba binomial exacta de McNemar sobre discordancias (b: A=1,B=0; c: A=0,B=1)."""
    a = np.asarray(hits_a, dtype=bool)
    b = np.asarray(hits_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Formas incompatibles: {a.shape} vs {b.shape}")
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n_disc = only_a + only_b
    if n_disc == 0:
        p_value = 1.0
    else:
        k_min = min(only_a, only_b)
        tail = sum(math.comb(n_disc, k) * (0.5 ** n_disc) for k in range(k_min + 1))
        p_value = float(min(1.0, 2.0 * tail))
    return {"only_a": only_a, "only_b": only_b, "discordant": n_disc, "p_value": p_value}


def paired_bootstrap(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap pareado para diferencia (B - A) con IC 95 % y valor-p bilateral."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("values_a y values_b deben ser vectores 1D no vacíos de igual longitud")

    diffs = b - a
    observed = float(diffs.mean())
    rng = np.random.default_rng(seed)
    n = diffs.size
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[indices].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Valor-p bilateral por inversión de bootstrap centrado bajo H0.
    centered = boot_means - observed
    p_value = float((np.sum(np.abs(centered) >= abs(observed)) + 1.0) / (n_resamples + 1.0))
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff_b_minus_a": observed,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": p_value,
    }


def compare_ranks(
    ranks_a: np.ndarray,
    ranks_b: np.ndarray,
    *,
    ks: tuple[int, ...] = (1, 5, 10),
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Calcula significancia para Hit@K (bootstrap + McNemar) y MRR (bootstrap)."""
    ra = np.asarray(ranks_a, dtype=np.int64)
    rb = np.asarray(ranks_b, dtype=np.int64)
    if ra.shape != rb.shape or ra.ndim != 1 or ra.size == 0:
        raise ValueError("ranks_a y ranks_b deben tener igual longitud no vacía")

    report: dict[str, Any] = {"queries": int(ra.size), "metrics": {}}
    for k in ks:
        hits_a = (ra < k).astype(np.float64)
        hits_b = (rb < k).astype(np.float64)
        report["metrics"][f"hit@{k}"] = {
            "bootstrap": paired_bootstrap(hits_a, hits_b, n_resamples=n_resamples, seed=seed),
            "mcnemar": mcnemar_exact(hits_a, hits_b),
        }
    mrr_a = 1.0 / (ra + 1.0)
    mrr_b = 1.0 / (rb + 1.0)
    report["metrics"]["mrr"] = {
        "bootstrap": paired_bootstrap(mrr_a, mrr_b, n_resamples=n_resamples, seed=seed),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-a", required=True, help="JSON con ranks o esquema NIS de sistema A")
    parser.add_argument("--system-b", required=True, help="JSON con ranks o esquema NIS de sistema B")
    parser.add_argument("--key-a", default="ranks", help="campo de ranks a leer de sistema A (p.ej. cbr_ranks)")
    parser.add_argument("--key-b", default="ranks", help="campo de ranks a leer de sistema B (p.ej. fused_ranks)")
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", help="ruta opcional para guardar el JSON resultante")
    args = parser.parse_args()

    payload_a = json.loads(Path(args.system_a).read_text(encoding="utf-8"))
    payload_b = json.loads(Path(args.system_b).read_text(encoding="utf-8"))
    ids_a, ranks_a = extract_ranks_from_payload(payload_a, key=args.key_a)
    ids_b, ranks_b = extract_ranks_from_payload(payload_b, key=args.key_b)
    if ids_a != ids_b:
        raise ValueError("Los issue_ids de ambos sistemas no coinciden o están en distinto orden")

    result = compare_ranks(ranks_a, ranks_b, n_resamples=args.n_resamples, seed=args.seed)
    text = json.dumps(result, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
