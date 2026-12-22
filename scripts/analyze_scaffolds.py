"""Exploratory analyses for RAAC. No fitting or re-selection. Usage: python scripts/analyze_scaffolds.py"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import sys, json, hashlib
from functools import lru_cache
from pathlib import Path
import pandas as pd
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
out = root/'recomputed'/'scaffolds'
out.mkdir(exist_ok=True,parents=True)
db = root/'data/evaluation'
mfile=db/'molecule_predictions.csv.gz'
pfile=db/'pair_predictions.csv.gz'
runs=json.loads((root/'data/runs.json').read_text(encoding='utf8'))
def load(p):
    x=pd.read_csv(p)
    return x[x.family.eq("equal_budget") & x.method.isin(["repeat","resonance","invariant_aug"])].copy()
m,p=load(mfile),load(pfile)
@lru_cache(None)
def scaffold(s):
    mol=Chem.MolFromSmiles(s)
    assert mol is not None
    return MurckoScaffoldSmiles(mol=mol,includeChirality=False)
def rmse(a):
    return float(np.sqrt(np.mean(np.square(a))))
ms=[];ps=[];counts=[];seen=set();examples=[];n_runs=0
for ds,df in m.groupby('dataset'):
    assert df.groupby('method').seed.nunique().to_dict()==dict.fromkeys(['repeat','resonance','invariant_aug'],5)
    assert len({tuple(sorted(set(v.seed))) for _,v in df.groupby('method')})==1
    forms=None
    ref=df[df.method.eq('repeat') & df.seed.eq(11)].set_index('row_index').sort_index()
    refpairs=p[(p.dataset==ds)&(p.method=='repeat')&(p.seed==11)].set_index(['row_i','row_j']).sort_index()
    S=ref.smiles.map(scaffold)
    nonempty=S[S!='']
    seen.update(nonempty.tolist())
    sizes=nonempty.value_counts()
    counts.append(dict(dataset=ds,n_mol=len(S),n_nonempty=len(nonempty),scaffolds=len(sizes),
                       singleton_scaffolds=int((sizes==1).sum()),largest=int(sizes.max()),n_pairs=len(refpairs)))
    for (method,seed),g in df.groupby(['method','seed']):
        t=g.set_index('row_index').sort_index()
        assert t.index.is_unique and t[['smiles','K','y','cliff_mol']].equals(ref[['smiles','K','y','cliff_mol']])
        run=next(r for r in runs if (r['family'],r['dataset'],r['seed'],r['method'])==('equal_budget',ds,seed,method))
        file=root/run['prediction_path']
        assert hashlib.sha256(file.read_bytes()).hexdigest()==run['prediction_sha256']
        f=pd.read_csv(file)
        n_runs+=1
        current=f.set_index(['row_index','form_index']).SMILES.sort_index()
        if forms is None: forms=current
        assert forms.equals(current)
        assert not f.duplicated(['row_index','form_index']).any() and np.isfinite(f.prediction).all()
        ag=f.groupby('row_index').prediction.agg(['min','max','size','mean'])
        assert ag.index.equals(t.index) and np.array_equal(ag['size'],t.K)
        assert np.allclose(ag[['min','max','mean']],t[['min','max','tta']],rtol=0,atol=1e-7)
        err2=(f.prediction.to_numpy()-t.y.loc[f.row_index].to_numpy())**2
        w=pd.Series(err2,index=f.row_index).groupby(level=0).max()
        assert np.allclose(np.sqrt(w),t.worst_abs,rtol=0,atol=1e-7)
        common=dict(dataset=ds,method=method,seed=seed)
        for group,mask in [('all',S.notna()),('cliff',t.cliff_mol)]:
            z=w[mask & S.ne('')]
            balanced=z.groupby(S).mean()
            ms.append(dict(**common,subset=group,molecules=int(mask.sum()),scaffolds=len(balanced),
                           worst=np.sqrt(w[mask].mean()),balanced_worst=np.sqrt(balanced.mean())))
        q=p[(p.dataset==ds)&(p.method==method)&(p.seed==seed)].set_index(['row_i','row_j']).sort_index()
        assert q.index.is_unique and q.delta_y.equals(refpairs.delta_y)
        i=q.index.get_level_values(0);j=q.index.get_level_values(1)
        dy=t.y.loc[i].to_numpy()-t.y.loc[j].to_numpy()
        dt=ag['mean'].loc[i].to_numpy()-ag['mean'].loc[j].to_numpy()
        assert np.allclose(dy,q.delta_y,rtol=0,atol=1e-9) and np.allclose(dt,q.delta_pred,rtol=0,atol=1e-7)
        assert (np.abs(dy)>1).all()
        hi=np.where(dy>0,i,j);lo=np.where(dy>0,j,i)
        margin=ag['min'].loc[hi].to_numpy()-ag['max'].loc[lo].to_numpy()
        upper=ag['max'].loc[hi].to_numpy()-ag['min'].loc[lo].to_numpy()
        assert (upper>=margin).all()
        flip=(margin<0)&(upper>0)
        always_wrong=upper<0
        tie=(upper==0)|(margin==0)
        assert np.all((margin>0).astype(int)+flip+always_wrong+tie==1)
        # A positive minimum margin means every cross-product of retained forms gives the measured order.
        correct=np.sign(dy)==np.sign(dt)
        assert (correct | (margin<=0)).all()
        a,b=S.loc[i].to_numpy(),S.loc[j].to_numpy()
        ok=(a!='') & (b!='')
        for ix in np.where(ok & (a==b))[0]:
            examples.append(dict(**common,row_i=i[ix],row_j=j[ix],gap=abs(dy[ix]),
                                 smiles_i=t.smiles.loc[i[ix]],smiles_j=t.smiles.loc[j[ix]],
                                 scaffold=a[ix],signed_tta=dt[ix]*np.sign(dy[ix]),
                                 minimum_margin=margin[ix],all_correct=int(margin[ix]>0)))
        for name,mask in [('all',np.ones(len(a),bool)),('same',ok&(a==b)),('different',ok&(a!=b)),('empty',~ok)]:
            if not mask.any():continue
            ps.append(dict(**common,subset=name,pairs=int(mask.sum()),members=len(set(i[mask])|set(j[mask])),
                           tta_direction=correct[mask].mean(),all_forms_correct=(margin[mask]>0).mean(),
                           reversals=flip[mask].mean(),all_forms_wrong=always_wrong[mask].mean(),boundary_ties=tie[mask].mean(),
                           delta_rmse=rmse(dy[mask]-dt[mask])))
assert sum(x['n_pairs'] for x in counts)==278 and len(ms)==180
assert n_runs==90
pd.DataFrame(counts).to_csv(out/'coverage.csv',index=False)
for name,z,metrics in [('molecules',ms,['worst','balanced_worst']),('pairs',ps,['tta_direction','all_forms_correct','delta_rmse'])]:
    a=pd.DataFrame(z)
    a.to_csv(out/(name+'_seed.csv'),index=False)
    a=a.groupby(['dataset','method','subset'],as_index=False).mean(numeric_only=True).drop(columns='seed')
    a.to_csv(out/(name+'_target.csv'),index=False)
    print(a.groupby(['subset','method'])[metrics].mean().round(6).to_string())
    if name=='pairs':
        print(a[a.method=='repeat'].pivot(index='dataset',columns='subset',values='pairs').to_string())
    for metric in metrics:
        b=a.pivot(index=['dataset','subset'],columns='method',values=metric)
        effect=(b.resonance-b.repeat)*(1 if metric in ['tta_direction','all_forms_correct'] else -1)
        print(metric,'target-level gains (positive favors RA)')
        print(effect.unstack().round(5).to_string())
    by=a.groupby(['subset','method'])[metrics].mean()
    by.to_csv(out/(name+'_macro.csv'))
    if name=='pairs':
        rows=[]
        for (sub,method),h in a.groupby(['subset','method']):
            for scheme,values in [('equal_target',h),('equal_pair',h),('omit_M262_equal_target',h[h.dataset!='CHEMBL262_Ki'])]:
                weights=values.pairs if scheme=='equal_pair' else np.ones(len(values))
                tta,allok=[np.average(values[col],weights=weights) for col in metrics[:2]]
                rates={col:np.average(values[col],weights=weights) for col in ('reversals','all_forms_wrong','boundary_ties')}
                assert np.isclose(allok+sum(rates.values()),1.)
                rows.append(dict(subset=sub,method=method,scheme=scheme,targets=len(values),
                                 pairs=int(values.pairs.sum()),tta_direction=tta,all_forms_correct=allok,**rates))
        pd.DataFrame(rows).to_csv(out/'pair_sensitivity.csv',index=False)
    if name=='molecules':
        assert abs(by.loc[('all','repeat'),'worst']-.8442)<.0001
        assert abs(by.loc[('all','resonance'),'worst']-.7384)<.0001
print('RDKit',rdBase.rdkitVersion,'unique nonempty scaffolds across targets',len(seen))
print(pd.DataFrame(counts).to_string(index=False))
e=pd.DataFrame(examples)
e.to_csv(out/'same_scaffold_pairs.csv',index=False)
# Select an illustrative example by observed gap alone, independently of every model's predictions.
u=e[['dataset','row_i','row_j','gap']].drop_duplicates().sort_values(['gap','dataset','row_i','row_j'])
assert len(u)==75
s=u.iloc[len(u)//2]
g=e[(e.dataset==s.dataset)&(e.row_i==s.row_i)&(e.row_j==s.row_j)]
print('Median observed gap among the 75 same-scaffold pairs')
print(g.iloc[0][['dataset','row_i','row_j','gap','smiles_i','smiles_j','scaffold']].to_dict())
print(g.groupby('method')[['signed_tta','all_correct']].mean())
