# Documentación — Triager-Omega

Guía de navegación de la documentación técnica y experimental del proyecto.

---

## 1. Arquitectura y Metodología (`docs/architecture/`)

- [**Destilación Semántica**](architecture/semantic-distillation.md): Taxonomía diagnóstica `[FL][SY][CP]` con LLM, evolución de prompts y validación frente a texto crudo.
- [**CBR de Recuperación y Resultados**](architecture/cbr-retrieval.md): Fundamentos del Case-Based Reasoning por recuperación zero-shot vs. clasificación densa y validaciones cruzadas.
- [**Análisis Comparativo (OpenJ9 y TriagerX)**](architecture/comparative-analysis.md): Comparativas head-to-head contra baselines de la literatura y mejoras al IBR.
- [**Pipelines Interactivos**](architecture/pipelines.html) y [**Resumen del Proyecto**](architecture/resumen-proyecto.html): Diagramas HTML autocontenidos de la arquitectura y flujos.

---

## 2. Reportes Experimentales (`docs/experimental/`)

- [**Matriz de Trazabilidad de la Tesis**](matriz_trazabilidad_tesis.md): Mapeo exacto Tabla $\leftrightarrow$ Script $\leftrightarrow$ Parámetros $\leftrightarrow$ Log/JSON sobre RTX 5060 Mobile (`omen`) para las Tablas `5.2–5.11`.
- [**Resultados CBR en TypeScript**](experimental/typescript-cbr-resultados.md): Evaluación comparativa en Microsoft TypeScript (`Hit@1`, `Hit@5`, `Hit@10`, `MRR`).
- [**Resultados y Mejoras IBR en OpenJ9**](experimental/openj9-mejoras-ibr-resultados.md): Decorrelación léxica (BM25), RRF, gating y retuning de *interaction points* en OpenJ9.
- [**Explicación Comparativa OpenJ9**](experimental/openj9-comparativa-explicada.md): Resumen comparativo componente a componente frente a TriagerX.
- [**CBR de Recuperación (Notas de diseño)**](experimental/cbr-recuperacion.md): Formulación matemática del recuperador y agregación por voto.
- [**Resultados de Entrenamiento CUDA**](experimental/resultados-cuda.md): Métricas de entrenamiento y evaluación en GPU NVIDIA (piloto Mozilla).

---

## 3. Esquemas de Datos (`docs/schemas/`)

- [**BUG_REPO_SCHEMA.md**](schemas/BUG_REPO_SCHEMA.md): Esquema de los datasets de Mozilla Bugzilla (`Bug_meta_data`, `Contribution_information`, `Bug_Report_Comments`).
- [**DESCRIPCION_DATASETS.md**](schemas/DESCRIPCION_DATASETS.md): Guía de columnas, tipos y volumen de los datasets curados.
