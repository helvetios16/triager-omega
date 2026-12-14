from __future__ import annotations
import contextlib
import dataclasses
import os
import socket
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(r"C:\Users\OMEN\Documents\Programacion\Python\triager-omega")
STAGE = ROOT / "artifacts" / "reproduccion_desde_local_20261106" / "typescript" / "ts_cbr_sweep_k50_tau2_4_idf_omen_fa632bb5"
if socket.gethostname().upper() != "DESKTOP-8VUAB65":
    raise RuntimeError(f"hostname inesperado: {socket.gethostname()}")
if Path.cwd().resolve() != ROOT.resolve():
    raise RuntimeError(f"raiz inesperada: {Path.cwd()}")
if not STAGE.is_dir():
    raise FileNotFoundError(f"staging no existe: {STAGE}")
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from scripts.benchmarks.typescript import eval_ts_sweep as sweep
source = ROOT / "artifacts" / "reproduccion_desde_local_20261106" / "typescript"
data = source / "distilled"
embeddings = source / "embeddings"
config = dataclasses.replace(
    sweep.CONFIG,
    train_raw=data / "ts_train_union_raw.csv",
    test_raw=data / "ts_test_raw.csv",
    train_distilled=data / "ts_train_union_distilled.csv",
    test_distilled=data / "ts_test_distilled.csv",
    train_both=data / "ts_train_union_both.csv",
    test_both=data / "ts_test_both.csv",
    embeddings_dir=embeddings,
    results_path=STAGE / "ts_cbr_evaluation_results_omen.json",
    report_path=STAGE / "typescript-cbr-resultados_omen.md",
)
sweep.CONFIG = config
started = time.monotonic()
failed = False
with (STAGE / "stdout_omen.log").open("x", encoding="utf-8", buffering=1) as out, \
     (STAGE / "stderr_omen.log").open("x", encoding="utf-8", buffering=1) as err:
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        print(f"hostname={socket.gethostname()}")
        print(f"repo_root={ROOT}")
        print(f"staging={STAGE}")
        print(f"input_csvs={data}")
        print(f"reused_embedding_and_bm25_matrices={embeddings}")
        print("mode=CBR TypeScript only; HF_HUB_OFFLINE=1; TRANSFORMERS_OFFLINE=1")
        try:
            sweep.main()
        except BaseException:
            traceback.print_exc(file=err)
            failed = True
        finally:
            elapsed = time.monotonic() - started
            print(f"elapsed_seconds={elapsed:.3f}")
(STAGE / "elapsed_seconds.txt").write_text(f"{time.monotonic()-started:.3f}\n", encoding="utf-8")
print(STAGE)
if failed:
    raise SystemExit(1)
