from pathlib import Path
import sys,json,hashlib,os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(_key,'2')
import numpy as np,pandas as pd
sys.stdout.reconfigure(encoding='utf8')
D=Path(__file__).resolve().parents[1]
(D/'recomputed').mkdir(exist_ok=True)
runs=json.loads((D/'data/runs.json').read_text(encoding='utf8'))
m=pd.read_csv(D/'data/evaluation/molecule_predictions.csv.gz');p=pd.read_csv(D/'data/evaluation/pair_predictions.csv.gz');raw=pd.read_csv(D/'results/reference_metrics.csv');out=[];differences=[]
for g in [r for r in runs if r['method']=='GraphCliff']:
    a=next(r for r in runs if r['family']=='equal_budget' and r['dataset']==g['dataset'] and r['seed']==g['seed'] and r['method']=='repeat')
    gf=pd.read_csv(D/g['prediction_path']);af=pd.read_csv(D/a['prediction_path'])
    ids=['row_index','form_index'];aset=set(map(tuple,af[ids].to_numpy()));gset=set(map(tuple,gf[ids].to_numpy()))
    extra=sorted(gset-aset);missing=sorted(aset-gset)
    if extra or missing:differences.append({'dataset':g['dataset'],'seed':g['seed'],'acanet_rows':len(af),'graphcliff_rows':len(gf),'graphcliff_extra_indices':extra,'graphcliff_missing_indices':missing})
    assert not missing
    f=gf.merge(af[ids],on=ids,how='inner',validate='one_to_one');q=m.loc[(m.family=='strong_baseline')&(m.dataset==g['dataset'])&(m.seed==g['seed'])].set_index('row_index')
    by=f.groupby('row_index').prediction;tta=by.mean().reindex(q.index);sd=by.std(ddof=0).reindex(q.index)
    er=(f.prediction-q.y.reindex(f.row_index).to_numpy()).abs();w=pd.Series(er.to_numpy(),index=f.row_index).groupby(level=0).max().reindex(q.index);cl=q.cliff_mol.to_numpy(bool)
    row={k:g[k] for k in ['family','dataset','seed','method']};row.update(original_form_rows=len(gf),restricted_form_rows=len(f),serialization_identity_verified=False)
    row['RMSE_TTA']=float(np.sqrt(np.mean((tta-q.y)**2)));row['RMSE_cliff_TTA']=float(np.sqrt(np.mean((tta.to_numpy()[cl]-q.y.to_numpy()[cl])**2)))
    row['RMSE_worst_form']=float(np.sqrt(np.mean(w**2)));row['RMSE_cliff_worst_form']=float(np.sqrt(np.mean(w.to_numpy()[cl]**2)));row['orbit_SD']=float(sd.mean())
    pair=p.loc[(p.family=='strong_baseline')&(p.dataset==g['dataset'])&(p.seed==g['seed'])];dy=q.y.reindex(pair.row_i).to_numpy()-q.y.reindex(pair.row_j).to_numpy();dp=tta.reindex(pair.row_i).to_numpy()-tta.reindex(pair.row_j).to_numpy()
    row['pair_delta_RMSE_TTA']=float(np.sqrt(np.mean((dp-dy)**2)));row['pair_ranking_accuracy_TTA']=float(np.mean(np.sign(dp)==np.sign(dy)));out.append(row)
got=pd.DataFrame(out);got.to_csv(D/'recomputed/graphcliff_common_index_sensitivity.csv',index=False)
ra=raw.loc[(raw.family=='equal_budget')&raw.method.eq('resonance')].groupby('dataset').mean(numeric_only=True);gm=got.groupby('dataset').mean(numeric_only=True)
summary={'scope':'Shared row_index/form_index sensitivity; GraphCliff prediction CSVs do not store SMILES, so exact serialization equality is not proved. The calculation uses original predictions.','differences':differences,'RA_target_wins_after_index_restriction':{metric:int((gm[metric]-ra[metric]>0).sum()) for metric in ['RMSE_worst_form','RMSE_cliff_worst_form']},'worst_form_macro_original':float(raw.loc[raw.method.eq('GraphCliff'),'RMSE_worst_form'].mean()),'worst_form_macro_restricted':float(got.RMSE_worst_form.mean()),'cliff_worst_form_macro_original':float(raw.loc[raw.method.eq('GraphCliff'),'RMSE_cliff_worst_form'].mean()),'cliff_worst_form_macro_restricted':float(got.RMSE_cliff_worst_form.mean())}
(D/'recomputed/graphcliff_common_index_sensitivity.json').write_text(json.dumps(summary,indent=2,default=int),encoding='utf8')
print(json.dumps(summary,indent=2,default=int))
