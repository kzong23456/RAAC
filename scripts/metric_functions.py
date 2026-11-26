"""Entity- and fixed-pair metrics for newly generated form predictions."""
import numpy as np
import pandas as pd

def score(forms,labels,pairs,expected_forms=None):
    if forms.duplicated(['row_index','form_index']).any():raise RuntimeError('Duplicate prediction identity')
    if not np.isfinite(forms.prediction.to_numpy(float)).all():raise RuntimeError('Non-finite per-form prediction')
    labels=labels.set_index('row_index').sort_index()
    if set(forms.row_index)!=set(labels.index):raise RuntimeError('Prediction and label entities differ')
    actual=set(map(tuple,forms[['row_index','form_index']].to_numpy()))
    if expected_forms is not None:
        expected=set(map(tuple,expected_forms[['row_index','form_index']].to_numpy()))
    else:
        expected={(i,k) for i,row in labels.iterrows() for k in range(int(row.K))}
    if actual!=expected:raise RuntimeError('Incomplete or unexpected retained form identities')
    pred=forms.loc[forms.form_index.eq(0)].set_index('row_index').prediction.reindex(labels.index)
    if pred.isna().any():raise RuntimeError('Missing canonical prediction')
    by=forms.groupby('row_index').prediction
    mean=by.mean().reindex(labels.index);sd=by.std(ddof=0).reindex(labels.index)
    errors=forms.prediction.to_numpy()-labels.y.reindex(forms.row_index).to_numpy()
    worst=pd.Series(errors**2,index=forms.row_index).groupby(level=0).max().reindex(labels.index)
    cliff=labels.cliff_mol.to_numpy(bool);y=labels.y.to_numpy()
    out={'molecules':len(labels),'cliff_molecules':int(cliff.sum()),'cliff_pairs':len(pairs)}
    for name,values in [('canonical',pred),('TTA',mean)]:
        delta=values.to_numpy()-y
        out['RMSE_'+name]=float(np.sqrt(np.mean(delta**2)))
        out['RMSE_cliff_'+name]=float(np.sqrt(np.mean(delta[cliff]**2)))
        dy=labels.y.reindex(pairs.row_i).to_numpy()-labels.y.reindex(pairs.row_j).to_numpy()
        if not np.allclose(dy,pairs.delta_y,atol=1e-12,rtol=0):raise RuntimeError('Pair labels disagree')
        dp=values.reindex(pairs.row_i).to_numpy()-values.reindex(pairs.row_j).to_numpy()
        out['pair_delta_RMSE_'+name]=float(np.sqrt(np.mean((dp-dy)**2)))
        out['pair_ranking_accuracy_'+name]=float(np.mean(np.sign(dp)==np.sign(dy)))
    out['RMSE_worst_form']=float(np.sqrt(worst.mean()))
    out['RMSE_cliff_worst_form']=float(np.sqrt(worst.to_numpy()[cliff].mean()))
    out['orbit_SD']=float(sd.mean())
    if not all(np.isfinite(value) for value in out.values()):raise RuntimeError('Non-finite metric')
    return out
