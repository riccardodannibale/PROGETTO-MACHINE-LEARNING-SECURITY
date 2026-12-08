#!/usr/bin/env python3
"""Freeze source-disjoint E5 v2 splits from the audited hyperparameter-random zoo."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] if (Path(__file__).resolve().parents[2] / '.git').exists() else Path.cwd()
DATA = Path.home() / 'mlsec-local/datasets/e5_cifar10_small_hyprand_v2'
WEIGHTS = DATA / 'weights'
OUT = ROOT / 'manifests/e5/cifar10_hyprand_v2'
SEED = 20261207

def sha256(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    if OUT.exists() and any(OUT.iterdir()): raise RuntimeError(f'Refusing to overwrite {OUT}')
    invp=DATA/'source_inventory.json'; wp=WEIGHTS/'weights.npy'; mp=WEIGHTS/'checkpoint_manifest.csv'; sp=WEIGHTS/'extraction_summary.json'
    for p in (invp,wp,mp,sp):
        if not p.is_file(): raise FileNotFoundError(p)
    inv=json.loads(invp.read_text()); summary=json.loads(sp.read_text())
    if inv.get('status')!='PASS' or not all(inv.get('checks',{}).values()): raise RuntimeError('Source inventory is not PASS')
    arr=np.load(wp,mmap_mode='r',allow_pickle=False)
    if arr.ndim!=2 or arr.shape[0]!=1279 or arr.shape[1]!=2864 or arr.dtype!=np.float32: raise ValueError(f'Unexpected matrix {arr.shape} {arr.dtype}')
    src=pd.read_csv(mp,dtype={'model_id':str, 'checkpoint_sha256':str, 'checkpoint_relpath':str})
    if 'row_index' not in src.columns: raise ValueError('Manifest has no row_index column')
    src['row_index']=pd.to_numeric(src['row_index'], errors='raise').astype(np.int64)
    src=src.sort_values('row_index', kind='stable').reset_index(drop=True)
    if len(src)!=arr.shape[0] or src['row_index'].tolist()!=list(range(arr.shape[0])):
        raise ValueError(f'Manifest does not align with matrix: rows={len(src)}, expected={arr.shape[0]}, first_indices={src["row_index"].head(12).tolist()}, last_indices={src["row_index"].tail(12).tolist()}')
    if src.model_id.duplicated().any() or src.checkpoint_sha256.duplicated().any(): raise ValueError('Duplicate model IDs or checkpoint hashes')
    if not src.checkpoint_sha256.str.fullmatch(r'[0-9a-f]{64}').all(): raise ValueError('Invalid checkpoint hash')
    n=len(src); ntr=int(np.floor(.70*n)); nv=int(np.floor(.15*n)); nte=n-ntr-nv
    perm=np.random.Generator(np.random.PCG64(SEED)).permutation(n)
    split=np.full(n,'test',dtype=object); split[perm[:ntr]]='train'; split[perm[ntr:ntr+nv]]='validation'
    out=src.copy(); out['source_dataset_id']='modelzoo_cifar10_cnn_small_hyperparameter_random_zenodo_6620869'; out['source_pool']='cifar10_hyprand_v2'; out['source_model_id']=out.model_id.astype(str); out['source_id']=out.checkpoint_sha256.map(lambda x:'cifar10_hyprand_v2:'+x); out['split']=split
    keep=[c for c in ['row_index','source_dataset_id','source_pool','source_id','model_id','source_model_id','checkpoint_number','checkpoint_relpath','checkpoint_sha256','split'] if c in out.columns]
    OUT.mkdir(parents=True,exist_ok=True); csv=OUT/'splits.csv'; out[keep].to_csv(csv,index=False,lineterminator='\n')
    protocol={'protocol_id':'e5_cifar10_hyprand_v2','status':'source_splits_frozen_before_detector_training_or_validation_analysis','seed':SEED,'source':{'dataset_id':inv['dataset_id'],'archive':inv['archive'],'archive_sha256':inv['archive_sha256'],'weights_sha256':sha256(wp),'checkpoint_manifest_sha256':sha256(mp),'source_inventory_sha256':sha256(invp),'n_models':n,'n_parameters':int(arr.shape[1]),'dtype':str(arr.dtype),'rejected_nonfinite_models':inv['rejected_nonfinite_models'],'overlap_with_old_e5_seed':inv['overlap_with_old_e5_seed'],'overlap_with_e1':inv['overlap_with_e1'],'overlap_with_e4':inv['overlap_with_e4'],'parameter_signature':summary.get('parameter_signature')},'split':{'unit':'checkpoint identity','rng':'NumPy PCG64','seed':SEED,'fractions':{'train':.70,'validation':.15,'test':nte/n},'counts':{'train':ntr,'validation':nv,'test':nte},'source_disjoint':True,'splits_sha256':sha256(csv),'weight_rows_read_by_splitter':False},'guardrails':['No test row may be read before detector fits and validation thresholds are frozen.','Validation is used for model selection/calibration only.','Test is opened once for final evaluation.','This is a new checkpoint cohort from the same Model Zoo, not an independent data-source replication.']}
    pp=OUT/'split_protocol.json'; pp.write_text(json.dumps(protocol,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':'E5_V2_SPLITS_FROZEN','directory':str(OUT),'counts':protocol['split']['counts'],'splits_sha256':sha256(csv),'protocol_sha256':sha256(pp),'weights_sha256':sha256(wp)},indent=2))
if __name__=='__main__':
    try: main()
    except Exception as e: print(f'FAILED: {e}',file=sys.stderr); raise
