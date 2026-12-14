import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.benchmarks.typescript.eval_ts_sweep import BenchmarkConfig, evaluate
root = Path(r'C:\Users\OMEN\Documents\Programacion\Python\triager-omega')
stage = root / 'artifacts' / 'reproduccion_desde_local_20261106'
data = stage / 'typescript' / 'distilled'
cache = stage / 'typescript' / 'embeddings'
out = stage / 'typescript_cbr_resultados_20261108.json'
config = BenchmarkConfig(train_raw=data/'ts_train_union_raw.csv', test_raw=data/'ts_test_raw.csv', train_distilled=data/'ts_train_union_distilled.csv', test_distilled=data/'ts_test_distilled.csv', train_both=data/'ts_train_union_both.csv', test_both=data/'ts_test_both.csv', embeddings_dir=cache, results_path=out, report_path=stage/'typescript_cbr_resumen_20261108.md', device='cuda', max_seq_len=384)
frames = {}
embeddings = {}
for view in ('raw','distilled','both'):
    frames[view] = (pd.read_csv(getattr(config, f'train_{view}' if view != 'raw' else 'train_raw')), pd.read_csv(getattr(config, f'test_{view}' if view != 'raw' else 'test_raw')))
    embeddings[view] = (np.load(cache/f'tr_{view}.npy'), np.load(cache/f'te_{view}.npy'))
result = evaluate(config, dataframes=frames, embeddings=embeddings, cache_dir=None)
out.write_text(json.dumps(result['results'], indent=2), encoding='utf-8')
summary = {'parameters': {'model':config.model,'max_seq_len':config.max_seq_len,'device':'cuda','ks':config.ks,'taus':config.taus,'votes':config.votes,'rrf_k':config.rrf_k}, 'n_train_test':{m:[len(a),len(b)] for m,(a,b) in frames.items()}, 'summary_bests':result['summary_bests'], 'result_file':str(out)}
report = stage/'typescript_cbr_resumen_20261108.md'
report.write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
print(json.dumps(summary, indent=2, default=str))
