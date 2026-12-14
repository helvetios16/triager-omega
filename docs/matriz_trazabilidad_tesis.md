# Matriz de Trazabilidad Experimental de la Tesis (`Tablas 5.2–5.11`)

Documento de trazabilidad para sustentar la reproducibilidad de las cifras reportadas en el Capítulo 5 de la tesis (*Evaluación Experimental y Resultados*).

## 1. Política de entorno y hardware de referencia

- **Hardware oficial de ejecución (`omen` / `DESKTOP-8VUAB65`):** todas las evaluaciones, barridos, fusiones IBR y pruebas pareadas reportadas en la tesis corresponden a ejecuciones verificadas en GPU **NVIDIA GeForce RTX 5060 Laptop (8 GB VRAM, CUDA)** dentro del equipo `omen`, versionadas bajo `artifacts/reproduccion_desde_local_20261106/`, `artifacts/openj9/sig/` y `artifacts/typescript/ibr/`.
- **Destilación semántica (`API externa`):** ejecutada mediante DeepSeek API (`DeepSeek-V4.1-Flash-1017`, alias `deepseek-flash`, $T=0{,}0$, `response_format={"type": "json_object"}`, `thinking: disabled`), con `0` *fallbacks* verificados en ambos repositorios.
- **Registros exploratorios descartados:** cualquier ejecución previa identificada en logs históricos locales bajo **Apple M5 / MPS** (por ejemplo, `artifacts/openj9/distilled/logs/sweep_*_m5_*.log` o el JSON histórico previo `artifacts/typescript/ts_cbr_evaluation_results.json`) se descarta como respaldo de la tesis y se conserva únicamente como archivo histórico heredado.

---

## 2. Resumen rápido por tabla y sección de la tesis

| Elemento en tesis | Descripción | Script principal / módulo | Parámetros / semilla clave | Evidencia verificada (RTX 5060 Mobile / `omen`) |
| :--- | :--- | :--- | :--- | :--- |
| **Tabla 5.2** y §5.2.1 | Particiones e interacciones minadas (OpenJ9 y TypeScript) | `scripts/benchmarks/openj9/build_openj9_50.py`, `mine_openj9_timelines.py`, `scripts/benchmarks/typescript/build_ts_splits.py` | OpenJ9: `min_issues=20`, `cut=17695`; TS: `val_frac=0.15` sobre `9828` con timeline | `artifacts/openj9/mine_50.log`, `openj9_{interactions,issue_meta}_50.parquet`, `artifacts/typescript/ts_{interactions,issue_meta}.parquet`, CSVs de `distilled/` y `splits/` |
| **Tabla 5.3** y §5.2.2 | Configuración experimental y procedencia LLM | `scripts/distill/distill_deepseek_*.ts`, `src/triager_omega/modules/ibr.py`, `scripts/benchmarks/openj9/eval_triagerx_ibr_original.py` | MPNet `max_seq_len=384`, RRF `c=60`, IBR Tabla II (`OpenJ9: 20/0.40/0.01`, `TS: 20/0.45/0.001`) | `artifacts/openj9/distilled/openj9_{train,test}_provenance.csv`, `artifacts/typescript/distilled/ts_{train_union,test}_provenance.csv` |
| **Tabla 5.4** (PI1 OpenJ9) | Vistas `Cruda`, `Destilada` y `Combinada` (`sum`, $n=534$) | `scripts/benchmarks/openj9/cbr_retrieval_openj9.py` | `all-mpnet-base-v2`, `maxlen=384`, `vote=sum`, `k=50/30`, `tau=2/4`, `cuda` | `cbr_openj9_raw_20261108_1794.stderr.log`, `staging/openj9_distilled_k50_tau2_omen_*.log`, `cbr_openj9_both_20261108_repro.stderr.log`, `cbr_openj9_distilled_20261108_repro.stderr.log`, `staging/openj9_distilled_k50_tau4_omen_*.log` |
| **Tabla 5.5** (PI1/PI2 TS) | Vistas e híbrido en TypeScript (`idf`, $n=1115$, 10 filas) | `scripts/benchmarks/typescript/eval_ts_sweep.py` vía `run_cbr_omen.py` | `maxlen=384`, `k=50`, `tau={2.0,4.0}`, `vote=idf`, RRF `c=60`, `cuda` | `artifacts/reproduccion_desde_local_20261106/typescript/ts_cbr_sweep_k50_tau2_4_idf_omen_fa632bb5/ts_cbr_evaluation_results_omen.json` (y `stdout_omen.log`) |
| **Tabla 5.6** (PI2 OpenJ9) | Densa vs. Híbrida destilada ($k=30, \tau=2$, `sum`, $n=534$) | `scripts/benchmarks/openj9/cbr_retrieval_openj9.py` | `maxlen=384`, `k=30`, `tau=2.0`, `vote=sum`, RRF `c=60`, `cuda` | `cbr_openj9_distilled_k30_tau2_20261108_omen.stderr.log` (Densa) y `staging/openj9_hybrid_distilled_sweep_k30_50_tau2_4_sum384_20261108_worker1.log` (Híbrida) |
| **Tabla 5.7** (PI2 TS) | Densa vs. Híbrida destilada ($k=50, \tau=2$, `sum`, $n=1112$) | `scripts/benchmarks/openj9/fuse_openj9_ibr_original.py` | `cbr_only` sobre vistas destiladas TS ($n=1112$, `sum`, `k=50`, `tau=2.0`) | `artifacts/typescript/ibr/ts_full_distilled_dense_strict_wf0.json` y `artifacts/typescript/ibr/ts_full_distilled_hybrid_strict_wf025.json` (`test.cbr_only`) |
| **Tabla 5.8** y §5.3.3 (OpenJ9) | Sistema completo e IBR: `strict` vs. `original` ($W_f=0{,}65$, $n=534$) | `scripts/benchmarks/openj9/eval_triagerx_ibr_original.py` + `fuse_openj9_ibr_original.py` | `top_k=20`, `threshold=0.4`, `decay=0.01`, `1.5/0.5/0.2`, `W_f=0.65` (y `0.40*` expl.) | `openj9_ibr_table_ii_full_20261106_01/{test_metrics,val_metrics,fusion_metrics}.json`, `openj9_ibr_table_ii_original_full_20261106_01/*.json`, `openj9_full_views_20261106_02/distilled_hybrid_k30_tau2.json` |
| **Tabla 5.9** y §5.3.3 (TS) | Sistema completo e IBR: `strict` vs. `original` ($W_f=0{,}25 / 0{,}80$, $n=1112$) | `scripts/benchmarks/openj9/eval_triagerx_ibr_original.py` + `fuse_openj9_ibr_original.py` | `top_k=20`, `threshold=0.45`, `decay=0.001`, `1.5/0.5/0.1`, grilla `W_f` en val (`n=1474`) | `artifacts/typescript/ibr/ts_ibr_{test,val}_{strict,original}_metrics.json`, `ts_full_distilled_hybrid_{strict_wf025,original_wf025,strict_valwf,strict_wf08_r}.json`, `ts_full_raw_hybrid_strict_wf025.json` |
| **Tabla 5.10** | Pruebas pareadas Bootstrap y McNemar (PI1, PI2 y PI3) | `scripts/benchmarks/significance_test.py`, `scripts/benchmarks/eval_pi1_significance.py` | `n_resamples=10000`, `seed=42`, $\alpha=0{,}05$ bilateral | `reproduccion_desde_local_20261106/pi1_sig_omen/*.json`, `artifacts/openj9/sig/openj9_sig_*.json` y `artifacts/typescript/ibr/ts_sig_*.json` |
| **Tabla 5.11** | Contraste contextual con TriagerX y baselines publicados | Reuso de filas válidas (`5.5`, `5.6`, `5.8`, `5.9`) vs. paper TriagerX | Solo filas propias válidas por mayor Top-1 (sin mezclar métricas entre corridas) | Artefactos listados arriba + Tablas I, III y XI de Al Mamun et al. (`2508.16860v2.md`) |

*(Nota: la `Tabla 5.12` del capítulo es una síntesis cualitativa de los hallazgos de PI1–PI3 y no introduce métricas experimentales nuevas).*

---

## 3. Trazabilidad detallada por experimento

### 3.1 Datos, particiones y destilación (`Tabla 5.2`, `Tabla 5.3`, §5.2.1–5.2.2)

- **Eclipse OpenJ9 (`51` desarrolladores, `3 348` train / `503` val / `534` test):**
  - Construcción de splits desde `openj9_22112024.csv` (corpus TriagerX): `scripts/benchmarks/openj9/build_openj9_50.py --min-issues 20 --cut 17695` (y `--val-frac 0.15` para `openj9_traininner_50.csv` con `2 845` filas y `openj9_val_50.csv` con `503` filas).
  - Minado de líneas de tiempo desde GitHub API: `scripts/benchmarks/openj9/mine_openj9_timelines.py` $\rightarrow$ log [`artifacts/openj9/mine_50.log`](../artifacts/openj9/mine_50.log):
    - `openj9_interactions_50.parquet`: **54 076 eventos** (`discussion: 33 781`, `commits: 11 670`, `pull_request: 7 194`, `assignment: 1 431`).
    - `openj9_issue_meta_50.parquet`: **3 882** incidencias con `created_at`.
  - Procedencia de destilación (`100 % deepseek-flash`, `fallback=False`): [`artifacts/openj9/distilled/openj9_train_provenance.parquet`](../artifacts/openj9/distilled/openj9_train_provenance.parquet) (`3 348` filas) y [`openj9_test_provenance.parquet`](../artifacts/openj9/distilled/openj9_test_provenance.parquet) (`534` filas).
- **Microsoft TypeScript (`40` desarrolladores, `9 831` train / `1 115` test en contenido; `9 828` / `1 112` con timeline):**
  - Splits temporales de validación para IBR: `scripts/benchmarks/typescript/build_ts_splits.py` (`val_frac=0.15` sobre `9 828` reportes con línea de tiempo $\rightarrow$ `8 354` entrenamiento interno y `1 474` validación; `6` incidencias eliminadas en GitHub por `404`: `3` en train y `3` en test).
  - Interacciones y metadatos: [`artifacts/typescript/ts_interactions.parquet`](../artifacts/typescript/ts_interactions.parquet) (**82 195 eventos**: `discussion: 56 172`, `pull_request: 13 576`, `assignment: 7 818`, `commits: 4 629`) y [`artifacts/typescript/ts_issue_meta.parquet`](../artifacts/typescript/ts_issue_meta.parquet) (**10 940** incidencias).
  - Procedencia de destilación (`100 % deepseek-flash`, `fallback=False`): [`artifacts/typescript/distilled/ts_train_union_provenance.parquet`](../artifacts/typescript/distilled/ts_train_union_provenance.parquet) (`9 831` filas) y [`ts_test_provenance.parquet`](../artifacts/typescript/distilled/ts_test_provenance.parquet) (`1 115` filas).

### 3.2 PI1: Impacto de la destilación (`Tablas 5.4` y `5.5`)

- **OpenJ9 (`Tabla 5.4`, `cbr_retrieval_openj9.py`, `all-mpnet-base-v2`, `maxlen=384`, `vote=sum`, `cuda` RTX 5060):**
  - `Cruda, Densa, k=50, tau=2`: `0,2715 / 0,5768 / 0,6779 / 0,4078` $\rightarrow$ [`cbr_openj9_raw_20261108_1794.stderr.log`](../artifacts/reproduccion_desde_local_20261106/cbr_openj9_raw_20261108_1794.stderr.log).
  - `Destilada, Densa, k=50, tau=2`: `0,2865 / 0,6554 / 0,7753 / 0,4470` $\rightarrow$ [`staging/openj9_distilled_k50_tau2_omen_20261108T063956Z_23070.log`](../artifacts/reproduccion_desde_local_20261106/staging/openj9_distilled_k50_tau2_omen_20261108T063956Z_23070.log).
  - `Combinada, Densa, k=50, tau=2`: `0,2640 / 0,5768 / 0,6816 / 0,4049` $\rightarrow$ [`cbr_openj9_both_20261108_repro.stderr.log`](../artifacts/reproduccion_desde_local_20261106/cbr_openj9_both_20261108_repro.stderr.log).
  - `Destilada, Densa, k=30, tau=4`: `0,2940 / 0,6142 / 0,7341 / 0,4398` $\rightarrow$ [`cbr_openj9_distilled_20261108_repro.stderr.log`](../artifacts/reproduccion_desde_local_20261106/cbr_openj9_distilled_20261108_repro.stderr.log).
  - `Destilada, Densa, k=50, tau=4`: `0,2865 / 0,6554 / 0,7772 / 0,4474` $\rightarrow$ [`staging/openj9_distilled_k50_tau4_omen_20261108T064037Z_25738.log`](../artifacts/reproduccion_desde_local_20261106/staging/openj9_distilled_k50_tau4_omen_20261108T064037Z_25738.log).
- **TypeScript (`Tabla 5.5`, `eval_ts_sweep.py` vía `run_cbr_omen.py`, `maxlen=384`, `k=50`, `tau∈{2,4}`, `vote=idf`, `n=1115`, `cuda` RTX 5060):**
  - Las 10 filas (Cruda/Destilada/Combinada densa y Cruda/Destilada híbrida RRF `c=60`) coinciden exactamente a 4 decimales con [`typescript/ts_cbr_sweep_k50_tau2_4_idf_omen_fa632bb5/ts_cbr_evaluation_results_omen.json`](../artifacts/reproduccion_desde_local_20261106/typescript/ts_cbr_sweep_k50_tau2_4_idf_omen_fa632bb5/ts_cbr_evaluation_results_omen.json) y su salida [`stdout_omen.log`](../artifacts/reproduccion_desde_local_20261106/typescript/ts_cbr_sweep_k50_tau2_4_idf_omen_fa632bb5/stdout_omen.log).

### 3.3 PI2: Recuperación densa frente a híbrida RRF (`Tablas 5.6` y `5.7`)

- **OpenJ9 (`Tabla 5.6`, vista destilada, `k=30, tau=2, sum`, $n=534$):**
  - `Densa, MPNet`: `0,2921 / 0,6124 / 0,7341 / 0,4387` $\rightarrow$ [`cbr_openj9_distilled_k30_tau2_20261108_omen.stderr.log`](../artifacts/reproduccion_desde_local_20261106/cbr_openj9_distilled_k30_tau2_20261108_omen.stderr.log).
  - `Híbrida, MPNet + BM25` (`c=60`): `0,3034 / 0,6180 / 0,7322 / 0,4437` $\rightarrow$ [`staging/openj9_hybrid_distilled_sweep_k30_50_tau2_4_sum384_20261108_worker1.log`](../artifacts/reproduccion_desde_local_20261106/staging/openj9_hybrid_distilled_sweep_k30_50_tau2_4_sum384_20261108_worker1.log) y `test.cbr_only` en [`openj9_ibr_table_ii_full_20261106_01/fusion_metrics.json`](../artifacts/reproduccion_desde_local_20261106/openj9_ibr_table_ii_full_20261106_01/fusion_metrics.json).
- **TypeScript (`Tabla 5.7`, vista destilada, `k=50, tau=2, sum`, $n=1112$):**
  - `Densa, MPNet`: `0,3138 / 0,5629 / 0,6879 / 0,4343` $\rightarrow$ `test.cbr_only` en [`artifacts/typescript/ibr/ts_full_distilled_dense_strict_wf0.json`](../artifacts/typescript/ibr/ts_full_distilled_dense_strict_wf0.json).
  - `Híbrida, MPNet + BM25` (`c=60`): `0,3282 / 0,5926 / 0,7230 / 0,4535` $\rightarrow$ `test.cbr_only` en [`artifacts/typescript/ibr/ts_full_distilled_hybrid_strict_wf025.json`](../artifacts/typescript/ibr/ts_full_distilled_hybrid_strict_wf025.json).

### 3.4 PI3: Aporte del IBR y políticas temporales (`Tablas 5.8`, `5.9` y §5.3.3)

- **Exportación NIS e IBR aislado:** `scripts/benchmarks/openj9/eval_triagerx_ibr_original.py` (invocando `triagerX/triagerx/system/triagerx.py` con políticas `--temporal-policy strict` vs. `original`).
- **Fusión CBR + IBR (`FS = NPS + W_f · NIS`):** `scripts/benchmarks/openj9/fuse_openj9_ibr_original.py`.
- **OpenJ9 (`Tabla 5.8`, `top_k=20`, `threshold=0.4`, `decay=0.01`, `1.5 / 0.5 / 0.2`, `W_f=0.65`, $n=534$):**
  - `Corte estricto`: excluyó `9 041` eventos futuros/simultáneos y `10 642` listas de asignados en prueba (`17 308` y `10 059` en validación, $n=503$). Artefactos: [`openj9_ibr_table_ii_full_20261106_01/test_metrics.json`](../artifacts/reproduccion_desde_local_20261106/openj9_ibr_table_ii_full_20261106_01/test_metrics.json) (`IBR aislado: 0,2247 / 0,5169 / 0,6311 / 0,3664`), [`val_metrics.json`](../artifacts/reproduccion_desde_local_20261106/openj9_ibr_table_ii_full_20261106_01/val_metrics.json) y [`fusion_metrics.json`](../artifacts/reproduccion_desde_local_20261106/openj9_ibr_table_ii_full_20261106_01/fusion_metrics.json) (`Full: 0,3127 / 0,6199 / 0,7397 / 0,4563`).
  - `Sin corte` (`0` exclusiones): [`openj9_ibr_table_ii_original_full_20261106_01/test_metrics.json`](../artifacts/reproduccion_desde_local_20261106/openj9_ibr_table_ii_original_full_20261106_01/test_metrics.json) (`IBR aislado: 0,2097 / 0,5712 / 0,7004 / 0,3766`) y [`fusion_metrics.json`](../artifacts/reproduccion_desde_local_20261106/openj9_ibr_table_ii_original_full_20261106_01/fusion_metrics.json) (`Full: 0,3090 / 0,6330 / 0,7603 / 0,4603`).
  - **Variante exploratoria en prosa (§5.3.3 y nota de `Tabla 5.3`):** `k_i=15, theta_i=0,60, d=0,10, W_f=0,40` seleccionado en validación $\rightarrow$ `0,3146` Top-1, `0,4567` MRR en [`openj9_full_views_20261106_02/distilled_hybrid_k30_tau2.json`](../artifacts/reproduccion_desde_local_20261106/openj9_full_views_20261106_02/distilled_hybrid_k30_tau2.json).
- **TypeScript (`Tabla 5.9`, `top_k=20`, `threshold=0.45`, `decay=0.001`, `1.5 / 0.5 / 0.1`, $n=1112$):**
  - `Corte estricto`: excluyó `30 383` eventos futuros/simultáneos y `22 186` listas de asignados en prueba (`59 425` y `29 341` en validación, $n=1474$). Artefactos: [`ts_ibr_test_strict_metrics.json`](../artifacts/typescript/ibr/ts_ibr_test_strict_metrics.json) (`0,3013 / 0,6304 / 0,7104 / 0,4505`), [`ts_full_distilled_hybrid_strict_wf025.json`](../artifacts/typescript/ibr/ts_full_distilled_hybrid_strict_wf025.json) (`W_f=0,25: 0,3372 / 0,6295 / 0,7482 / 0,4722`), [`ts_full_distilled_hybrid_strict_valwf.json`](../artifacts/typescript/ibr/ts_full_distilled_hybrid_strict_valwf.json) (curva de selección en validación: `W_f=0,0 -> 0,3148`, `W_f=0,25 -> 0,3128`, óptimo `W_f=0,80 -> 0,3216`), y [`ts_full_distilled_hybrid_strict_wf08_r.json`](../artifacts/typescript/ibr/ts_full_distilled_hybrid_strict_wf08_r.json) (`W_f=0,80: 0,3525 / 0,6385 / 0,7392 / 0,4863`).
  - `Sin corte`: [`ts_ibr_test_original_metrics.json`](../artifacts/typescript/ibr/ts_ibr_test_original_metrics.json) (`0,2986 / 0,6511 / 0,7428 / 0,4542`) y [`ts_full_distilled_hybrid_original_wf025.json`](../artifacts/typescript/ibr/ts_full_distilled_hybrid_original_wf025.json) (`W_f=0,25: 0,3336 / 0,6304 / 0,7563 / 0,4682`).
  - Vista cruda híbrida con corte estricto ($W_f=0{,}25$, mencionada en prosa §5.3.3): [`ts_full_raw_hybrid_strict_wf025.json`](../artifacts/typescript/ibr/ts_full_raw_hybrid_strict_wf025.json) (`0,3201 -> 0,3246` Top-1, `0,4684 -> 0,4751` MRR).

### 3.5 Pruebas de significancia estadística (`Tabla 5.10`)

- Scripts: [`scripts/benchmarks/significance_test.py`](../scripts/benchmarks/significance_test.py) y [`scripts/benchmarks/eval_pi1_significance.py`](../scripts/benchmarks/eval_pi1_significance.py) (`--n-resamples 10000 --seed 42`).
- Artefactos JSON de salida (incluyen `bootstrap` IC 95 %, valor-$p$ bilateral y prueba exacta de `mcnemar` con discordantes `only_a` / `only_b`):
  - OpenJ9 PI1 (`Cruda -> Destilada densa, k=50, tau=2, sum`, $n=534$): [`openj9_sig_pi1_raw_vs_distilled_k50_tau2.json`](../artifacts/reproduccion_desde_local_20261106/pi1_sig_omen/openj9_sig_pi1_raw_vs_distilled_k50_tau2.json) (`Top-1 +0,0150`, $p_{\text{boot}}=0{,}4483$, $p_{\text{McNemar}}=0{,}4797$; `MRR +0,0392`, $p=0{,}0059$; `Top-5 +0,0787`, $p=0{,}0002$; `Top-10 +0,0974`, $p=0{,}0001$).
  - OpenJ9 PI2 (`Densa -> Híbrida`, $n=534$): [`openj9_sig_dense_vs_hybrid.json`](../artifacts/openj9/sig/openj9_sig_dense_vs_hybrid.json) (`+0,0112`, `only_a=22 / only_b=28`, $p_{\text{boot}}=0{,}4372$, $p_{\text{McNemar}}=0{,}4799$).
  - OpenJ9 PI3 (`Cont. -> Full W_f=0,65`, $n=534$): [`openj9_sig_cbr_vs_full_wf065.json`](../artifacts/openj9/sig/openj9_sig_cbr_vs_full_wf065.json) (`+0,0094`, `only_a=23 / only_b=28`, $p_{\text{boot}}=0{,}5231$, $p_{\text{McNemar}}=0{,}5758$).
  - TypeScript PI1 (`Cruda -> Destilada densa, k=50, tau=2, idf`, $n=1115$): [`ts_sig_pi1_raw_vs_distilled_dense_k50_tau2_idf.json`](../artifacts/reproduccion_desde_local_20261106/pi1_sig_omen/ts_sig_pi1_raw_vs_distilled_dense_k50_tau2_idf.json) (`Top-1 +0,0278`, $p_{\text{boot}}=0{,}0082$, $p_{\text{McNemar}}=0{,}0090$; `MRR +0,0039`, $p=0{,}6243$).
  - TypeScript PI1 (`Cruda -> Destilada híb., k=50, tau=2, idf`, $n=1115$): [`ts_sig_pi1_raw_vs_distilled_hybrid_k50_tau2_idf.json`](../artifacts/reproduccion_desde_local_20261106/pi1_sig_omen/ts_sig_pi1_raw_vs_distilled_hybrid_k50_tau2_idf.json) (`Top-1 -0,0045`, $p_{\text{boot}}=0{,}7438$, $p_{\text{McNemar}}=0{,}7663$; `MRR -0,0212`, $p=0{,}0208$).
  - TypeScript PI2 (`Densa -> Híbrida`, $n=1112$): [`ts_sig_dense_vs_hybrid.json`](../artifacts/typescript/ibr/ts_sig_dense_vs_hybrid.json) (`+0,0144`, $p_{\text{boot}}=0{,}0320$, $p_{\text{McNemar}}=0{,}0365$, MRR $p=0{,}0001$).
  - TypeScript PI3 (`Cont. -> Full W_f=0,25`, $n=1112$): [`ts_sig_cbr_vs_full_wf025.json`](../artifacts/typescript/ibr/ts_sig_cbr_vs_full_wf025.json) (`+0,0090`, $p_{\text{boot}}=0{,}0417$, $p_{\text{McNemar}}=0{,}0525$, MRR $p=0{,}0001$).
  - TypeScript PI3 (`Cont. -> Full W_f=0,8`, $n=1112$): [`ts_sig_cbr_vs_full_wf08.json`](../artifacts/typescript/ibr/ts_sig_cbr_vs_full_wf08.json) (`+0,0243`, `only_a=17 / only_b=44`, $p_{\text{boot}}=0{,}0007$, $p_{\text{McNemar}}=0{,}0007$, MRR $p=0{,}0001$).
  - Resumen consolidado de la corrida PI1 en `omen`: [`pi1_sig_summary.json`](../artifacts/reproduccion_desde_local_20261106/pi1_sig_omen/pi1_sig_summary.json) y log [`pi1_sig_omen.stderr.log`](../artifacts/reproduccion_desde_local_20261106/pi1_sig_omen.stderr.log).

---

## 4. Verificación rápida de reproducibilidad local

```bash
# Verificar entorno y correr pruebas de significancia sobre rangos exportados (seed=42, B=10000)
uv run python scripts/benchmarks/significance_test.py \
  --system-a artifacts/openj9/sig/openj9_ranks_distilled_dense.json \
  --system-b artifacts/openj9/sig/openj9_ranks_distilled_hybrid_strict_wf065.json \
  --key-a cbr_ranks --key-b cbr_ranks --n-resamples 10000 --seed 42
```
