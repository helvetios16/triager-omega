"""Corre `eval_openj9_full.py` en Modal (GPU remota o CPU), con el código local tal cual.

Objetivo: ejecutar las evaluaciones MPNet sin usar la GPU local y con arranque corto.
La imagen se construye una vez (modelo MPNet y datos ya dentro), así que las
siguientes corridas solo pagan el arranque del contenedor (~5-10 s).

Uso:
    uv run --with modal modal run scripts/modal/eval_openj9.py            # 1 config en L4
    uv run --with modal modal run scripts/modal/eval_openj9.py --cpu      # 1 config en CPU (gratis)
    uv run --with modal modal run scripts/modal/eval_openj9.py --sweep    # grilla en paralelo
    uv run --with modal modal run scripts/modal/eval_openj9.py --gpu a10g # otra GPU

Requisitos:
    - Cuenta de Modal con método de pago (obligatorio para cualquier GPU).
    - Modo CPU funciona sin tarjeta, con los $30/mes de crédito.

Notas:
    - Las dependencias salen de `uv.lock` del repo (misma versión de torch/transformers).
    - Los CSV vienen de triagerX/assets y los parquets de artifacts/openj9/, resueltos
      en local al construir la imagen: si cambian, la imagen se reconstruye sola.
    - NUNCA mezclar corridas de esta imagen con las de `omen` en la misma tabla
      comparativa: cambia la arquitectura de GPU y puede moverse el 4.º decimal.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import modal

# --- Rutas locales (se resuelven al construir la imagen, no en el contenedor) ---
REPO = Path(__file__).resolve().parents[2]
ASSETS = Path(
    os.environ.get("TRIAGERX_ASSETS", Path.home() / "Documents/Python/triagerX/assets")
).expanduser()

MODEL = "sentence-transformers/all-mpnet-base-v2"

# Dentro del contenedor
C_ROOT = "/repo"
C_SCRIPTS = f"{C_ROOT}/scripts/benchmarks/openj9"
C_SRC = f"{C_ROOT}/src"
C_TRAIN = f"{C_ROOT}/assets/openj9_train_17.csv"
C_TEST = f"{C_ROOT}/assets/openj9_test_17.csv"

app = modal.App("triager-openj9-eval")


def _image() -> modal.Image:
    """Imagen con deps del lock, modelo MPNet y datos dentro (build una sola vez)."""
    missing = [p for p in (ASSETS / "openj9_train_17.csv", ASSETS / "openj9_test_17.csv") if not p.exists()]
    if missing:
        raise SystemExit(f"Faltan CSV de triagerX: {missing}. Ajusta TRIAGERX_ASSETS.")

    return (
        modal.Image.debian_slim(python_version="3.12")
        # Deps exactas del repo. `--no-install-workspace`: el código local se añade después,
        # así cambiar un .py no invalida la capa de dependencias.
        .uv_sync(uv_project_dir=str(REPO), frozen=True)
        # Modelo MPNet cacheado en la imagen: sin descarga en cada arranque.
        .run_commands(
            f'python -c "from sentence_transformers import SentenceTransformer as S; S({MODEL!r})"'
        )
        # Datos: se suben una vez, no en cada `modal run`.
        .add_local_file(ASSETS / "openj9_train_17.csv", C_TRAIN, copy=True)
        .add_local_file(ASSETS / "openj9_test_17.csv", C_TEST, copy=True)
        # triager_omega importable sin instalarlo (uv_sync no instala el proyecto).
        .add_local_dir(REPO / "src/triager_omega", f"{C_SRC}/triager_omega", copy=True)
        .add_local_dir(
            REPO / "scripts/benchmarks/openj9",
            C_SCRIPTS,
            copy=True,
            ignore=["__pycache__", "*.pyc"],
        )
        .env(
            {
                "PYTHONPATH": C_SRC,
                "HF_HUB_OFFLINE": "1",  # el modelo ya está en la imagen
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        # PROJECT_ROOT de config.py = /repo (src/triager_omega/../..), así que los parquets
        # de IBR se resuelven en /repo/artifacts/openj9 sin tocar código.
        .add_local_file(
            REPO / "artifacts/openj9/openj9_interactions.parquet",
            f"{C_ROOT}/artifacts/openj9/openj9_interactions.parquet",
            copy=True,
        )
        .add_local_file(
            REPO / "artifacts/openj9/openj9_issue_meta.parquet",
            f"{C_ROOT}/artifacts/openj9/openj9_issue_meta.parquet",
            copy=True,
        )
    )


def _run(cfg: dict) -> dict:
    """Ejecuta una configuración dentro del contenedor y devuelve métricas + tiempos."""
    sys.path.insert(0, C_SCRIPTS)
    import torch
    from eval_openj9_full import EvaluationConfig, evaluate  # noqa: PLC0415

    cfg = dict(cfg)
    cfg.setdefault("train_csv", C_TRAIN)
    cfg.setdefault("test_csv", C_TEST)

    device = "CPU" if cfg.get("cpu") else f"GPU {torch.cuda.get_device_name(0)}"
    print(f"[modal] device={device} | cfg={cfg}", flush=True)

    t0 = time.perf_counter()
    result = evaluate(EvaluationConfig(**cfg))
    elapsed = time.perf_counter() - t0

    return {
        "seconds": round(elapsed, 1),
        "device": device,
        "cfg": {k: cfg[k] for k in ("top_k", "tau", "fusion", "ibr_channel", "cpu") if k in cfg},
        "cbr_only": result["cbr_only"],
        "ibr_only": result["ibr_only"],
        "curves": [
            {"weight": row["weight"], "metrics": row["metrics"]} for row in result["curves"]
        ],
    }


# GPU por defecto: L4 ($0.80/h). Más nueva que la T4 y compatible con los wheels
# de torch cu12x del lock (sm_89 vs sm_75 de la T4, que puede no traer kernels).
@app.function(image=_image(), gpu="L4", timeout=3600, container_idle_timeout=300)
def eval_gpu(cfg: dict) -> dict:
    return _run(cfg)


@app.function(image=_image(), timeout=3600, container_idle_timeout=300, cpu=4.0)
def eval_cpu(cfg: dict) -> dict:
    return _run({**cfg, "cpu": True})


def _fmt(m: dict) -> str:
    return (
        f"Hit@1={m['hit@1']:.4f} Hit@5={m['hit@5']:.4f} "
        f"Hit@10={m['hit@10']:.4f} MRR={m['mrr']:.4f}"
    )


def _print(res: dict) -> None:
    print(f"\n### {res['device']} · {res['seconds']}s · {res['cfg']}")
    print(f"  CBR-solo: {_fmt(res['cbr_only'])}")
    print(f"  IBR-solo: {_fmt(res['ibr_only'])}")
    for row in res["curves"]:
        print(f"  FS W_f={row['weight']:.1f}: {_fmt(row['metrics'])}")


@app.local_entrypoint()
def main(
    cpu: bool = False,
    sweep: bool = False,
    top_k: int = 15,
    tau: float = 0.6,
    cbr_topk: int = 50,
    cbr_tau: float = 2.0,
    cbr_vote: str = "idf",
    fusion: str = "linear",
    ibr_channel: str = "semantic",
):
    """Por defecto corre la config de referencia OpenJ9 en L4."""
    base = {
        "top_k": top_k,
        "tau": tau,
        "cbr_topk": cbr_topk,
        "cbr_tau": cbr_tau,
        "cbr_vote": cbr_vote,
        "cbr_model": MODEL,
        "fusion": fusion,
        "ibr_channel": ibr_channel,
        "cbr_maxlen": 384,
    }

    fn = eval_cpu if cpu else eval_gpu

    if sweep:
        # 6 configs en paralelo: mismo wall-clock que una, 6× el ancho de banda de búsqueda.
        grid = [{**base, "top_k": k, "tau": t} for k in (15, 20, 50) for t in (0.6, 1.0)]
        print(f"[modal] sweep de {len(grid)} configs en paralelo…")
        results = list(fn.map(grid))
        for res in results:
            _print(res)
        return

    _print(fn.remote(base))
