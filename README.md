# Triager-Omega

> **Sistema híbrido de triaje y recomendación automática de desarrolladores para reportes de bugs**, combinando destilación semántica estructurada con LLM, razonamiento basado en casos (CBR de recuperación denso + léxico) y razonamiento basado en grafos de interacción temporal (IBR).

---

## 1. Arquitectura del Sistema

Triager-Omega opera sobre una arquitectura en cinco módulos diseñada para resolver los desafíos de **ruido textual**, **desbalance de clases por cola larga** y **dinámica temporal** en grandes repositorios de software (Mozilla Bugzilla, Eclipse OpenJ9, Microsoft TypeScript):

```mermaid
flowchart TD
    Bug["Reporte de Bug (Título, Descripción, Metadatos)"] --> M1["Módulo 1: Preprocesamiento y Normalización"]
    M1 --> M2["Módulo 2: Destilación Semántica (LLM)"]
    Bug --> M3["Módulo 3: CBR Recuperación (MPNet + BM25)"]
    M2 --> M3
    Bug --> M4["Módulo 4: IBR Interacciones Tipadas (SBERT + Decaimiento)"]
    M3 --> M5["Módulo 5: Fusión Aditiva y Ponderación (FS = NPS + W_f · NIS)"]
    M4 --> M5
    M5 --> TopK["Top-K Desarrolladores Recomendados"]
```

1. **Módulo 1 — Preprocesamiento y Normalización**: Curaduría de identidades, particionamiento temporal estricto (anti-fuga) y filtrado de desarrolladores activos.
2. **Módulo 2 — Destilación Semántica**: Compresión diagnóstica con LLMs (DeepSeek Flash / Gemma) que transforma reportes heterogéneos en una taxonomía canónica:
   - `[FL]` *Fault Location* (producto, subsistema, área de arquitectura).
   - `[SY]` *Symptoms* (comportamiento observable, logs, errores de compilación).
   - `[CP]` *Capabilities* (habilidades y herramientas de ingeniería requeridas para resolverlo).
3. **Módulo 3 — CBR de Recuperación (Case-Based Reasoning real)**:
   - Recuperación densa con Bi-Encoder (`all-mpnet-base-v2`) + léxica con BM25.
   - Fusión híbrida mediante *Reciprocal Rank Fusion* (RRF) y reordenamiento con Cross-Encoder.
   - Agregación de votos por desarrollador (`owner`) con ponderación anti-cola-larga (`idf`, `rank`, $\tau$).
4. **Módulo 4 — IBR (Interaction-Based Reasoning)**:
   - Minería de eventos en el ciclo de vida del software: commits, revisiones de código, asignaciones y discusiones.
   - Ponderación tipada (*Interaction Points*) con decaimiento exponencial temporal ($e^{-\lambda \Delta t}$).
5. **Módulo 5 — Agregación y Ranking**:
   - Fusión lineal $FS = NPS + W_f \cdot NIS$ con umbrales adaptativos (*gating*) y filtrado de candidatos activos.

---

## 2. Resultados Experimentales (Tesis)

Evaluación bajo corte temporal estricto (referencias de **TriagerX** contextuales por diferencias de partición):

| Dataset | Configuración | Top-1 | Top-5 | Top-10 | MRR | Significancia vs. contenido |
|---|---|---:|---:|---:|---:|---|
| **Eclipse OpenJ9** ($n=534$, 51 clases) | Contenido destilado híbrido ($k=30, \tau=2$, `sum`) | 0.3034 | 0.6180 | 0.7322 | 0.4437 | — |
| **Eclipse OpenJ9** | **Sistema completo + IBR estricto ($W_f=0.65$)** | **0.3127** | **0.6199** | **0.7397** | **0.4563** | $p > 0.12$ (no sig.) |
| **Microsoft TypeScript** ($n=1112$, 40 clases) | Contenido destilado híbrido ($k=50, \tau=2$, `sum`) | 0.3282 | 0.5926 | 0.7230 | 0.4535 | — |
| **Microsoft TypeScript** | **Sistema completo + IBR estricto ($W_f=0.8$, val.)** | **0.3525** | **0.6385** | **0.7392** | **0.4863** | $p \le 0.0007$ (sig.) |

---

## 2.1 Paquete de Replicación y Trazas de Destilación

Siguiendo las guías de reporte para estudios empíricos con LLMs (*Baltes et al., EMSE 2027*), este repositorio incluye los artefactos de destilación y trazas de sesión en formato Parquet (~18,3 MB totales) para reproducir los resultados sin re-invocar la API externa:

- **Modelo y configuración:** `DeepSeek-V4.1-Flash-1017` (alias API `deepseek-flash`), `temperature=0.0`, `response_format={"type": "json_object"}`, `thinking={"type": "disabled"}`, truncamiento de cuerpo a `1500` caracteres, *few-shot* (2 ejemplos fijos en `system`), `0` *fallbacks* (ejecutado entre septiembre y octubre de 2026).
- **Prompts exactos:** `scripts/distill/distill_deepseek_openj9.ts` y `scripts/distill/distill_deepseek_ts.ts`.
- **Artefactos versionados (`artifacts/{openj9,typescript}/distilled/`):**
  - `openj9_train.parquet` (`3 348` filas), `openj9_test.parquet` (`534` filas), `ts_train_union.parquet` (`9 831` filas) y `ts_test.parquet` (`1 115` filas): contienen `issue_number`, `owner`, `raw_text`, `distilled_json`, `distilled_text`, `fallback`, `latency_ms`, `model` y métricas de tokens.
  - `*_provenance.parquet`: registro de constancia con taxonomía extraída (`component`, `subsystem`, `symptoms`, `capabilities`), `model`, `latency_ms` y `fallback`.

---

## 3. Estructura del Repositorio

El proyecto se organiza en directorios desacoplados por función y dataset:

```text
triager-omega/
├── src/triager_omega/             # Core del sistema
│   ├── retrieval/                 # CBR de recuperación: CbrRetriever, voting, BM25, RRF
│   ├── modules/                   # ibr.py (interacciones) y aggregator.py (fusión)
│   ├── data/                      # loader.py, preprocessor.py, repo_miner.py
│   ├── cbr/                       # distillation.py y pilot.py (código de destilación y datos)
│   └── config.py                  # Configuración jerárquica y rutas dinámicas
│
├── scripts/                       # Utilidades de ejecución organizadas por etapa
│   ├── distill/                   # Pipelines de destilación DeepSeek/Ollama (TS y Python)
│   ├── benchmarks/                # Suites de evaluación por corpus
│   │   ├── openj9/                # build, sweep, eval OpenJ9 (50 clases)
│   │   ├── typescript/            # eval_ts_sweep.py, test_compare_single.ts
│   │   └── mozilla/               # cbr_retrieval_pilot.py, interacciones, EDA
│   ├── legacy/                    # Clasificadores DeBERTa y runners TriagerX archivados
│   ├── tools/                     # Scripts de validación de conexión a APIs
│   └── README.md                  # Catálogo detallado de scripts
│
├── docs/                          # Documentación técnica y experimental
│   ├── architecture/              # Metodología, comparativas y diagramas HTML
│   ├── experimental/              # Reportes de benchmarks y barridos de hiperparámetros
│   ├── schemas/                   # Schemas detallados de las fuentes de datos
│   └── README.md                  # Índice de documentación
│
├── artifacts/                     # Salidas experimentales particionadas
│   ├── mozilla/                   # Splits, interacciones y piloto de Bugzilla
│   ├── openj9/                    # Datasets de 50 clases y destilaciones OpenJ9
│   ├── typescript/                # Embeddings MPNet y destilaciones TypeScript
│   ├── _archive/                  # Modelos DeBERTa supervisados descartados (1.4 GB)
│   └── README.md                  # Catálogo de artefactos
│
├── data/                          # Almacén de datasets parquet originales y curados
└── references/                    # Papers de referencia (TriagerX, etc.)
```

---

## 4. Guía Rápida de Ejecución

### Requisitos y Entorno
- Python `>=3.12, <3.13` gestionado con [`uv`](https://github.com/astral-sh/uv).
- Bun / Node para los scripts de destilación en TypeScript.
- Dispositivo acelerador: Apple Silicon (`mps`) o NVIDIA GPU (`cuda`).

```bash
# Sincronizar el entorno virtual
uv sync
```

### Reproducción de Benchmarks

```bash
# 1. Barrido de CBR en TypeScript (Dense vs Hybrid BM25+MPNet con voting idf):
uv run python scripts/benchmarks/typescript/eval_ts_sweep.py

# 2. Evaluación de CBR de recuperación en OpenJ9 (50 clases):
uv run python scripts/benchmarks/openj9/cbr_retrieval_openj9.py \
  --train-csv artifacts/openj9/openj9_train_50.csv \
  --test-csv artifacts/openj9/openj9_test_50.csv \
  --hybrid --sweep

# 3. Evaluación integral CBR + IBR en OpenJ9:
uv run python scripts/benchmarks/openj9/eval_openj9_full.py --cbr-mode retrieval

# 4. Evaluación del CBR en Mozilla (Piloto):
uv run python scripts/benchmarks/mozilla/cbr_retrieval_pilot.py --text-mode both --sweep
```

### Destilación Semántica con DeepSeek Flash

```bash
# Generar destilaciones de un split (ej. TypeScript):
bun run scripts/distill/distill_deepseek_ts.ts --csv artifacts/typescript/ts_train.csv
```

---

## 5. Tareas Pendientes

- [x] Implementación y retuning de Interaction Points en IBR ([`docs/architecture/comparative-analysis.md`](docs/architecture/comparative-analysis.md)).
- [x] Destilación con `DeepSeek-V4.1-Flash-1017` y evaluación CBR + IBR bajo corte temporal estricto en OpenJ9 y TypeScript.
- [ ] Destilación semántica especializada y evaluación CBR de recuperación en Mozilla Bugzilla.
