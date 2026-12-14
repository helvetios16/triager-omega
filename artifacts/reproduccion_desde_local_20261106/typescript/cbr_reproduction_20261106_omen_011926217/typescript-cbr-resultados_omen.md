# Resultados de Evaluación Experimental: CBR de Recuperación en TypeScript

**Dispositivo:** `cuda` | **Encoder:** `sentence-transformers/all-mpnet-base-v2` (`max_seq_len=384`)
**Dataset:** Train 9,831 issues · Test 1,115 issues · 40 clases

## Tabla Comparativa Head-to-Head

| Configuración | Top-1 (Hit@1) | Hit@5 | Hit@10 | MRR | Hiperparámetros |
|---|---|---|---|---|---|
| **TriagerX CBR (Paper publicado)** | 0.3240 | — | — | — | Ensemble 2 Transformers + 3 CNN (Entrenado) |
| **TriagerX RoBERTa-FCN** | 0.3190 | — | — | — | Clasificador denso individual |
| **raw_dense** | **0.3058** | 0.6099 | 0.7354 | 0.4471 | k=50, τ=4.0, vote=idf |
| **raw_hybrid** | **0.3363** | 0.6511 | 0.7740 | 0.4856 | k=50, τ=2.0, vote=idf |
| **distilled_dense** | **0.3247** | 0.5731 | 0.6879 | 0.4436 | k=50, τ=0.5, vote=idf |
| **distilled_hybrid** | **0.3354** | 0.6036 | 0.7300 | 0.4663 | k=50, τ=1.0, vote=idf |
| **both_dense** | **0.3040** | 0.6072 | 0.7291 | 0.4454 | k=50, τ=4.0, vote=idf |
