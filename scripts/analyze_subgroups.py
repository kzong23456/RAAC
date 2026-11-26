"""Reconstruct K × cliff subgroup errors from original per-form predictions."""
from pathlib import Path
import json,os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(k,'2')
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    runs=json.loads((ROOT/'data/runs.json').read_text());mol=pd.read_csv(ROOT/'data/evaluation/molecule_predictions.csv.gz')
    groups=mol.groupby(['family','dataset','seed','method']);out=[]
    for r in runs:
        if r['family']!='equal_budget':continue
        key=tuple(r[k] for k in ['family','dataset','seed','method']);q=groups.get_group(key).set_index('row_index')
        f=pd.read_csv(ROOT/r['prediction_path']);by=f.groupby('row_index').prediction
        q=q[['y','cliff_mol']].copy();q['K']=by.size();q['TTA']=by.mean();q['orbit_SD']=by.std(ddof=0)
        q['canonical']=f.loc[f.form_index.eq(0)].set_index('row_index').prediction
        er=f.prediction.to_numpy()-q.y.reindex(f.row_index).to_numpy();q['worst_squared_error']=pd.Series(er**2,index=f.row_index).groupby(level=0).max()
        for kname,kmask in [('K=1',q.K.eq(1)),('K>=2',q.K.ge(2))]:
            for cname,cmask in [('cliff',q.cliff_mol),('non-cliff',~q.cliff_mol)]:
                sub=q.loc[kmask&cmask]
                if sub.empty:continue
                row={k:r[k] for k in ['dataset','seed','method']};row.update(K_group=kname,cliff_group=cname,molecules=len(sub),orbit_SD=float(sub.orbit_SD.mean()),RMSE_worst_form=float(np.sqrt(sub.worst_squared_error.mean())))
                for name in ['canonical','TTA']:row['RMSE_'+name]=float(np.sqrt(np.mean((sub[name]-sub.y)**2)))
                out.append(row)
    dest=ROOT/'recomputed';dest.mkdir(exist_ok=True);df=pd.DataFrame(out);df.to_csv(dest/'k_cliff_subgroups.csv',index=False)
    summary=df.groupby(['dataset','method','K_group','cliff_group']).agg(seeds=('seed','nunique'),molecules=('molecules','first'),worst_mean=('RMSE_worst_form','mean'),worst_SD=('RMSE_worst_form','std'),orbit_SD_mean=('orbit_SD','mean')).reset_index()
    summary.to_csv(dest/'k_cliff_summary.csv',index=False);print(json.dumps({'run_subgroups':len(df),'summary_groups':len(summary)}))

if __name__=='__main__':main()
