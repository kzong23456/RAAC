"""Recompute frozen pressure metrics from original per-form model outputs, CPU only."""
from pathlib import Path
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json,hashlib,sys
import numpy as np
import pandas as pd

def main():
    base=Path(__file__).resolve().parents[1]
    manifest=json.loads((base/'MANIFEST.json').read_text(encoding='utf8'))
    for item in manifest:
        p=base/item['path']
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:
            raise RuntimeError('Input missing or changed: '+item['path'])
    mol=pd.read_csv(base/'data/evaluation/molecule_predictions.csv.gz')
    pair=pd.read_csv(base/'data/evaluation/pair_predictions.csv.gz')
    ref=pd.read_csv(base/'results/reference_metrics.csv')
    keys=['family','dataset','seed','method']; mg=mol.groupby(keys);pg=pair.groupby(keys)
    runs=json.loads((base/'data/runs.json').read_text(encoding='utf8'));results=[]
    for run in runs:
        key=tuple(run[k] for k in keys)
        q=mg.get_group(key).set_index('row_index').sort_index()
        f=pd.read_csv(base/run['prediction_path'])
        if f.duplicated(['row_index','form_index']).any():raise RuntimeError('Duplicated form identity: '+str(key))
        counts=f.groupby('row_index').size().reindex(q.index)
        if counts.isna().any() or not np.array_equal(counts.to_numpy(),q.K.to_numpy()):raise RuntimeError('Incomplete retained set: '+str(key))
        if set(f.row_index)!=set(q.index):raise RuntimeError('Unexpected molecule identity')
        canonical=f.loc[f.form_index.eq(0)].set_index('row_index').prediction.reindex(q.index)
        if canonical.isna().any():raise RuntimeError('Missing canonical form')
        groups=f.groupby('row_index').prediction
        tta=groups.mean().reindex(q.index);sd=groups.std(ddof=0).reindex(q.index)
        errors=f.prediction.to_numpy()-q.y.reindex(f.row_index).to_numpy()
        worst=pd.Series(np.abs(errors),index=f.row_index).groupby(level=0).max().reindex(q.index)
        y=q.y.to_numpy();c=q.cliff_mol.to_numpy(dtype=bool)
        row=dict(zip(keys,key));row.update(molecules=len(q),cliff_molecules=int(c.sum()))
        for label,pred in [('canonical',canonical.to_numpy()),('TTA',tta.to_numpy())]:
            row['RMSE_'+label]=float(np.sqrt(np.mean((pred-y)**2)))
            row['RMSE_cliff_'+label]=float(np.sqrt(np.mean((pred[c]-y[c])**2)))
        row['RMSE_worst_form']=float(np.sqrt(np.mean(worst.to_numpy()**2)))
        row['RMSE_cliff_worst_form']=float(np.sqrt(np.mean(worst.to_numpy()[c]**2)))
        row['orbit_SD']=float(sd.mean())
        pairs=pg.get_group(key);dy=q.y.reindex(pairs.row_i).to_numpy()-q.y.reindex(pairs.row_j).to_numpy()
        if not np.allclose(dy,pairs.delta_y,atol=1e-12,rtol=0):raise RuntimeError('Frozen pair label mismatch')
        row['cliff_pairs']=len(pairs)
        for label,pred in [('canonical',canonical),('TTA',tta)]:
            dp=pred.reindex(pairs.row_i).to_numpy()-pred.reindex(pairs.row_j).to_numpy()
            row['pair_delta_RMSE_'+label]=float(np.sqrt(np.mean((dp-dy)**2)))
            row['pair_ranking_accuracy_'+label]=float(np.mean(np.sign(dp)==np.sign(dy)))
        results.append(row)
    got=pd.DataFrame(results);assert len(got)==len(ref)==225
    merged=got.merge(ref,on=keys,validate='one_to_one',suffixes=('_got','_ref'))
    cols=[c for c in ref if c not in keys];deltas={c:float(np.max(np.abs(merged[c+'_got']-merged[c+'_ref']))) for c in cols}
    tolerance=1e-10;maxdiff=max(deltas.values());report={'runs':len(got),'max_abs_difference':maxdiff,'tolerance':tolerance,'metric_max_differences':deltas,'all_inputs_hash_verified':True,'passed':maxdiff<tolerance}
    output=base/'recomputed';output.mkdir(exist_ok=True)
    got.to_csv(output/'recomputed_metrics.csv',index=False);(output/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))
    if not report['passed']:raise RuntimeError('Metric reproduction failed')
if __name__=='__main__':main()
