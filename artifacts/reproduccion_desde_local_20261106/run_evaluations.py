import hashlib, json, os, time
from pathlib import Path
import sys
sys.path.insert(0, r'C:\Users\OMEN\Documents\Programacion\Python\triager-omega')
import numpy as np
import pandas as pd
from scripts.benchmarks.openj9.cbr_retrieval_openj9 import BenchmarkConfig as CBRConfig, evaluate as eval_cbr
from scripts.benchmarks.openj9.eval_openj9_full import EvaluationConfig, evaluate as eval_full
from scripts.benchmarks.typescript.eval_ts_sweep import BenchmarkConfig as TSConfig, evaluate as eval_ts

ROOT = Path(r'C:\Users\OMEN\Documents\Programacion\Python\triager-omega')
STAGE = ROOT / 'artifacts' / 'reproduccion_desde_local_20261106'
OUT = STAGE / 'evaluation_results_20261108.json'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def json_safe(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.ndarray,)): return x.tolist()
    if isinstance(x, Path): return str(x)
    raise TypeError(type(x).__name__)
def digest_inputs(paths): return {str(p.relative_to(ROOT)): {'sha256':sha(p),'bytes':p.stat().st_size} for p in paths}
def metrics(item): return {k:float(v) for k,v in item.items() if k.startswith('hit@') or k=='mrr'}

def save(data): OUT.write_text(json.dumps(data, indent=2, default=json_safe), encoding='utf-8')

start=time.time()
inputs=[]
stage_oj=STAGE/'openj9'/'distilled'
stage_ts=STAGE/'typescript'/'distilled'
for name in ['openj9_train_raw.csv','openj9_test_raw.csv','openj9_train_distilled.csv','openj9_test_distilled.csv','openj9_train_both.csv','openj9_test_both.csv']:
    inputs.append(stage_oj/name)
views={}
for mode in ['raw','distilled','both']:
    tr=pd.read_csv(stage_oj/f'openj9_train_{mode}.csv')
    te=pd.read_csv(stage_oj/f'openj9_test_{mode}.csv')
    views[mode]=(tr,te)
    if not {'issue_number','owner','text'} <= set(tr.columns) or not {'issue_number','owner','text'} <= set(te.columns):
        raise ValueError(f'OpenJ9 {mode} missing required columns')
inputs += [ROOT/'artifacts/openj9/openj9_train_50.csv',ROOT/'artifacts/openj9/openj9_traininner_50.csv',ROOT/'artifacts/openj9/openj9_val_50.csv',ROOT/'artifacts/openj9/openj9_test_50.csv',ROOT/'artifacts/openj9/openj9_interactions_50.parquet',ROOT/'artifacts/openj9/openj9_issue_meta_50.parquet']
for name in ['ts_train_union_raw.csv','ts_test_raw.csv','ts_train_union_distilled.csv','ts_test_distilled.csv','ts_train_union_both.csv','ts_test_both.csv']:
    inputs.append(stage_ts/name)
for name in ['tr_raw.npy','te_raw.npy','tr_distilled.npy','te_distilled.npy','tr_both.npy','te_both.npy','bm25_raw.npy','bm25_distilled.npy']:
    inputs.append(STAGE/'typescript'/'embeddings'/name)
for p in inputs:
    if not p.is_file(): raise FileNotFoundError(p)
record={'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'repo_head':'6b1a844','device':'cuda RTX 5060 Laptop GPU','input_hashes':digest_inputs(inputs),'openj9_content':{},'openj9_full':{},'typescript':{}}
save(record)
# OpenJ9 content evaluations use chapter-specific selected parameters, no sweep.
for mode, k, tau in [('raw',50,2.0),('distilled',30,4.0),('both',50,2.0)]:
    t=time.time(); train,test=views[mode]
    cfg=CBRConfig(train_csv=str(stage_oj/f'openj9_train_{mode}.csv'),test_csv=str(stage_oj/f'openj9_test_{mode}.csv'),model='sentence-transformers/all-mpnet-base-v2',max_seq_len=384,top_k=k,tau=tau,vote='idf',cpu=False)
    res=eval_cbr(cfg,train_df=train,test_df=test)
    record['openj9_content'][mode]={'parameters':{'model':cfg.model,'max_seq_len':384,'k':k,'tau':tau,'vote':'idf','hybrid':False},'n_train':len(train),'n_test':len(test),'metrics':metrics(res['evaluations'][0]['metrics']),'elapsed_seconds':time.time()-t}
    save(record)
# OpenJ9 full: tune gate/Wf on validation split only, lexical contribution-only as validated protocol.
trainp=ROOT/'artifacts/openj9/openj9_train_50.csv'; valtrainp=ROOT/'artifacts/openj9/openj9_traininner_50.csv'; valp=ROOT/'artifacts/openj9/openj9_val_50.csv'; testp=ROOT/'artifacts/openj9/openj9_test_50.csv'; inter=ROOT/'artifacts/openj9/openj9_interactions_50.parquet'; meta=ROOT/'artifacts/openj9/openj9_issue_meta_50.parquet'
common=dict(top_k=15,tau=0.6,lam=0.01,ip_c=1.5,ip_a=0.0,ip_d=0.0,ibr_channel='lexical',fusion='linear',cbr_mode='retrieval',cbr_model='sentence-transformers/all-mpnet-base-v2',cbr_topk=50,cbr_tau=2.0,cbr_maxlen=384,cpu=False,interactions=str(inter),meta=str(meta))
t=time.time(); valid=eval_full(EvaluationConfig(**common,train_csv=str(valtrainp),test_csv=str(valp),gate_sweep=True))
# Full validation matrix is explicitly scored from validation only; select max Hit@1, then MRR, then prefer lower gate/Wf.
choices=[]
for gate in [None,*[i/10 for i in range(1,10)]]:
    from triager_omega.modules.aggregator import make_fuser, rank_metrics
    fuser=make_fuser(valid['nps'],valid['nis'],'linear',60,gate)
    for wf in [round(x,1) for x in np.arange(.1,1.0001,.1)]:
        met=rank_metrics(fuser(wf),valid['true_indices'])
        choices.append((met['hit@1'],met['mrr'],-(gate or 0),-wf,gate,wf,met))
chosen=max(choices,key=lambda x:x[:4])
record['openj9_full']['validation']={'parameters':common,'n_train':len(pd.read_csv(valtrainp)),'n_validation':len(pd.read_csv(valp)),'cbr_content':metrics(valid['cbr_only']),'ibr_only':metrics(valid['ibr_only']),'selected_gate':chosen[4],'selected_wf':chosen[5],'selected_validation_metrics':metrics(chosen[6]),'all_gate_sweep':valid['curves'],'elapsed_seconds':time.time()-t}
save(record)
t=time.time(); testres=eval_full(EvaluationConfig(**common,train_csv=str(trainp),test_csv=str(testp),gate=chosen[4]))
record['openj9_full']['test']={'parameters':{**common,'gate':chosen[4],'selected_wf':chosen[5]},'n_train':len(pd.read_csv(trainp)),'n_test':len(pd.read_csv(testp)),'cbr_content':metrics(testres['cbr_only']),'ibr_only':metrics(testres['ibr_only']),'fusion_selected_validation_wf_metrics':next(metrics(x['metrics']) for x in testres['curves'] if abs(x['weight']-chosen[5])<1e-8),'all_fusion_weights_test':testres['curves'],'elapsed_seconds':time.time()-t}
save(record)
# TypeScript current sweep; explicit staged inputs and precomputed embeddings; no writes to original cache/report.
tscfg=TSConfig(train_raw=stage_ts/'ts_train_union_raw.csv',test_raw=stage_ts/'ts_test_raw.csv',train_distilled=stage_ts/'ts_train_union_distilled.csv',test_distilled=stage_ts/'ts_test_distilled.csv',train_both=stage_ts/'ts_train_union_both.csv',test_both=stage_ts/'ts_test_both.csv',embeddings_dir=STAGE/'typescript'/'embeddings',results_path=OUT,report_path=STAGE/'typescript_cbr_resultados_20261108.md',device='cuda',max_seq_len=384)
t=time.time(); tsframes={}
for mode in ['raw','distilled','both']:
    train=pd.read_csv(getattr(tscfg,'train_raw' if mode=='raw' else f'train_{mode}'))
    test=pd.read_csv(getattr(tscfg,'test_raw' if mode=='raw' else f'test_{mode}'))
    tsframes[mode]=(train,test)
embeds={mode:(np.load(STAGE/'typescript'/'embeddings'/f'tr_{mode}.npy'),np.load(STAGE/'typescript'/'embeddings'/f'te_{mode}.npy')) for mode in ['raw','distilled','both']}
tsres=eval_ts(tscfg,dataframes=tsframes,embeddings=embeds,cache_dir=None)
record['typescript']={'parameters':{'model':tscfg.model,'max_seq_len':tscfg.max_seq_len,'device':'cuda','ks':list(tscfg.ks),'taus':list(tscfg.taus),'votes':list(tscfg.votes),'rrf_k':tscfg.rrf_k},'n_train_test':{m:[len(a),len(b)] for m,(a,b) in tsframes.items()},'results':tsres['results'],'summary_bests':tsres['summary_bests'],'elapsed_seconds':time.time()-t}
save(record)
record['total_elapsed_seconds']=time.time()-start
save(record)
print(json.dumps({'output':str(OUT),'elapsed_seconds':record['total_elapsed_seconds'],'openj9_content':record['openj9_content'],'openj9_full_validation_selected':{k:record['openj9_full']['validation'][k] for k in ('selected_gate','selected_wf','selected_validation_metrics')},'openj9_full_test':record['openj9_full']['test']['fusion_selected_validation_wf_metrics'],'typescript_best':record['typescript']['summary_bests']},indent=2,default=json_safe))
