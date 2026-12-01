"""Construye splits temporales traininner/val/train/test para TypeScript.

Divide `ts_train_union_raw.csv` por cuantil temporal de `issue_number` en
`ts_traininner_raw.csv` y `ts_val_raw.csv`, conservando intactos `train` y `test`.
Verifica ausencia de solapamiento y cobertura de etiquetas antes de escribir.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from loguru import logger

from triager_omega.config import settings

REQUIRED_COLS = ("issue_number", "owner", "text")


def _validate_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = set(REQUIRED_COLS).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} CSV sin columnas requeridas: {sorted(missing)}")
    if frame["issue_number"].isna().any() or frame["issue_number"].duplicated().any():
        raise ValueError(f"{name} CSV tiene issue_number nulos o duplicados")
    if frame["owner"].isna().any():
        raise ValueError(f"{name} CSV tiene valores owner nulos")
    cleaned = frame.loc[:, list(REQUIRED_COLS)].copy()
    cleaned["text"] = cleaned["text"].fillna("").astype(str)
    return cleaned.sort_values("issue_number").reset_index(drop=True)


def build_ts_splits(
    train_raw_path: Path,
    test_raw_path: Path,
    output_dir: Path,
    *,
    val_frac: float = 0.15,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Genera los cuatro CSV base de TypeScript y valida invariantes temporales."""
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac debe estar en (0, 1), recibido: {val_frac}")

    train = _validate_frame(pd.read_csv(train_raw_path), "train")
    test = _validate_frame(pd.read_csv(test_raw_path), "test")

    if int(train["issue_number"].max()) >= int(test["issue_number"].min()):
        raise ValueError("train y test se solapan temporalmente en issue_number")

    val_cut = int(train["issue_number"].quantile(1.0 - val_frac))
    traininner = train[train["issue_number"] < val_cut].reset_index(drop=True)
    val = train[train["issue_number"] >= val_cut].reset_index(drop=True)

    if traininner.empty or val.empty:
        raise ValueError("Partición vacía en traininner o val")
    if set(traininner["issue_number"]) & set(val["issue_number"]):
        raise ValueError("Solapamiento entre traininner y val")

    missing_val_owners = sorted(set(val["owner"]) - set(traininner["owner"]))
    if missing_val_owners:
        raise ValueError(f"Etiquetas en val ausentes en traininner: {missing_val_owners}")

    missing_test_owners = sorted(set(test["owner"]) - set(train["owner"]))
    if missing_test_owners:
        raise ValueError(f"Etiquetas en test ausentes en train: {missing_test_owners}")

    targets = {
        "traininner": (output_dir / "ts_traininner_raw.csv", traininner),
        "val": (output_dir / "ts_val_raw.csv", val),
        "train": (output_dir / "ts_train_raw.csv", train),
        "test": (output_dir / "ts_test_raw.csv", test),
    }
    if not overwrite:
        for path, _ in targets.values():
            if path.exists():
                raise FileExistsError(f"Se rehúsa sobrescribir archivo existente: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for path, df in targets.values():
        df.to_csv(path, index=False)

    logger.success(
        "Splits TypeScript generados en {} | val_cut={} | traininner={} val={} train={} test={} | clases={}",
        output_dir,
        val_cut,
        len(traininner),
        len(val),
        len(train),
        len(test),
        train["owner"].nunique(),
    )
    return {key: path for key, (path, _) in targets.items()}


def main() -> None:
    default_ts = settings.artifacts_dir / "typescript"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-raw", default=str(default_ts / "distilled" / "ts_train_union_raw.csv"))
    parser.add_argument("--test-raw", default=str(default_ts / "distilled" / "ts_test_raw.csv"))
    parser.add_argument("--output-dir", default=str(default_ts / "splits"))
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    build_ts_splits(
        Path(args.train_raw),
        Path(args.test_raw),
        Path(args.output_dir),
        val_frac=args.val_frac,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
