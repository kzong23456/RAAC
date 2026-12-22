"""Paired checks on archived outputs. No parameter fitting or checkpoint selection."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

base = Path(__file__).resolve().parents[1]
out = base/'recomputed/additional'
out.mkdir(exist_ok=True, parents=True)
arms = ['repeat', 'resonance']
runs = json.loads((base/'data/runs.json').read_text())
runs = {(x['dataset'], x['seed'], x['method']): x for x in runs
        if x['method'] in arms and x['family'] in ['equal_budget', 'external']}
assert len(runs) == 80
m = pd.read_csv(base/'data/evaluation/molecule_predictions.csv.gz')
p = pd.read_csv(base/'data/evaluation/pair_predictions.csv.gz')
groups = ['dataset', 'seed', 'method']
mol = m[m.method.isin(arms)].groupby(groups)
pairs = p[p.method.isin(arms)].groupby(groups)
class_file = out/'graph_classes.csv'
if not class_file.is_file():
    class_file = base/'results/analyses/additional/graph_classes.csv'
classes = pd.read_csv(class_file).groupby('dataset')
metrics = pd.read_csv(base/'recomputed/recomputed_metrics.csv').set_index(groups)
res, external, events, graph_rows = [], [], [], []
summary = {'external': {}}


def describe(h, name):
    d = {}
    for metric in ['worst', 'cliff_worst', 'sd', 'canonical', 'cliff_canonical']:
        x = h.groupby('dataset')[[metric+'_R', metric+'_A']].mean()
        a, b = x.mean()
        d[metric] = dict(repeat=a, ra=b, reduction=100*(a-b)/a,
                         targets=int((x.iloc[:, 0] > x.iloc[:, 1]).sum()),
                         seeds=int((h[metric+'_R'] > h[metric+'_A']).sum()))
    summary[name] = d


def compare(d, q, pred, arm, mask):
    c = q.cliff_mol & mask
    by_mol = pred.groupby('row_index').prediction
    lo, hi = by_mol.min(), by_mol.max()
    worst = np.maximum(abs(lo-q.y), abs(hi-q.y))
    avg = by_mol.mean()
    canon = pred[pred.form_index == 0].set_index('row_index').prediction
    sd = by_mol.std(ddof=0)
    assert set(canon.index) == set(q.index) and len(canon) == len(q)
    for k, val in [('worst', worst), ('canonical', canon-q.y)]:
        d[k+'_'+arm] = float(np.sqrt((val[mask]**2).mean()))
        d['cliff_'+k+'_'+arm] = float(np.sqrt((val[c]**2).mean()))
    d['sd_'+arm] = float(sd[mask].mean())
    return pd.DataFrame(dict(lo=lo, hi=hi, tta=avg, err=abs(avg-q.y), worst=worst))


for t, s in sorted({(k[0], k[1]) for k in runs}):
    benchmark = t.startswith('CHEMBL')
    tr, ta = [runs[t,s,arm]['training_summary'] for arm in arms]
    assert all(tr[k] == ta[k] for k in ['epochs', 'gradient_updates', 'train_rows', 'batch_size'])
    assert tr['epochs'] == 100
    d = dict(dataset=t, seed=s, epoch_R=tr['best_epoch'], epoch_A=ta['best_epoch'],
             updates=tr['gradient_updates'], rows=tr['train_rows'])
    g = dict(dataset=t, seed=s)
    scores, outcomes = [], []
    for label, method in zip('RA', arms):
        key = (t, s, method)
        q = mol.get_group(key).set_index('row_index').sort_index()
        f = pd.read_csv(base/runs[key]['prediction_path']).sort_values(['row_index','form_index'])
        if label == 'R':
            ref_q = q[['y','K','cliff_mol']]
            ref_f = f[['row_index','form_index','SMILES']].reset_index(drop=True)
        else:
            assert ref_q.equals(q[['y','K','cliff_mol']])
            assert ref_f.equals(f[['row_index','form_index','SMILES']].reset_index(drop=True))
        sc = compare(d, q, f, label, q.K >= 1)
        ref = metrics.loc[key]
        for k, j in zip(['worst','cliff_worst','sd','canonical','cliff_canonical'],
                        ['RMSE_worst_form','RMSE_cliff_worst_form','orbit_SD','RMSE_canonical','RMSE_cliff_canonical']):
            assert abs(d[k+'_'+label]-ref[j]) < 1e-10
        scores.append(sc)
        if not benchmark:
            continue
        src = pd.read_csv(base/runs[key]['inference_input_path']).sort_values(['row_index','form_index'])
        assert src[ref_f.columns].reset_index(drop=True).equals(ref_f)
        form = f.merge(classes.get_group(t), on=['row_index','form_index'], validate='one_to_one')
        assert len(form) == len(f)
        unique = form[form.form_index.eq(form.representative)]
        multi = unique.groupby('row_index').size().reindex(q.index) >= 2
        g.update(multi=int(multi.sum()), cliff=int((multi & q.cliff_mol).sum()),
                 strings=len(f), graphs=len(unique), records=len(q))
        compare(g, q, unique, label, multi)
        pp = pairs.get_group(key).sort_values(['row_i','row_j']).reset_index(drop=True)
        if label == 'R':
            pp0 = pp[['row_i','row_j','delta_y']]
        else:
            assert pp0.equals(pp[['row_i','row_j','delta_y']])
        hi = np.where(pp.delta_y > 0, pp.row_i, pp.row_j)
        low = np.where(pp.delta_y > 0, pp.row_j, pp.row_i)
        small = sc.lo.loc[hi].to_numpy()-sc.hi.loc[low].to_numpy()
        large = sc.hi.loc[hi].to_numpy()-sc.lo.loc[low].to_numpy()
        assert (small != 0).all() and (large != 0).all()
        status = np.where(small > 0, 'correct', np.where(large < 0, 'incorrect', 'reversal'))
        hit = sc.tta.loc[hi].to_numpy() > sc.tta.loc[low].to_numpy()
        assert np.array_equal(hit, (pp.delta_pred*pp.delta_y > 0).to_numpy())
        outcomes.append((status, hit))
    res.append(d)
    if benchmark:
        graph_rows.append(g)
        events.append(pp0.assign(dataset=t, seed=s, R=outcomes[0][0], A=outcomes[1][0],
                                 correct_TTA_R=outcomes[0][1], correct_TTA_A=outcomes[1][1]))
    else:
        a, b = scores
        mask = q.cliff_mol
        external.append(dict(dataset=t, seed=s, cliff=int(mask.sum()),
                             opposite=int((mask & (b.worst < a.worst) & (b.err > a.err)).sum())))

all_runs = pd.DataFrame(res)
is_bench = all_runs.dataset.str.startswith('CHEMBL')
h = all_runs[is_bench]
gg = pd.DataFrame(graph_rows)
describe(h, 'benchmark')
describe(gg, 'multiple_graphs')
summary['graph_counts'] = gg[gg.seed == 11][['records','strings','graphs','multi','cliff']].sum().to_dict()
for name, b in [('benchmark', h), ('external', all_runs[~is_bench])]:
    summary[name]['different_epochs'] = int((b.epoch_R != b.epoch_A).sum())
    summary[name]['both_lower'] = int(((b.worst_R > b.worst_A) & (b.cliff_worst_R > b.cliff_worst_A)).sum())
a = h.groupby('dataset').mean(numeric_only=True)
summary['spearman'] = [float(spearmanr(v.sd_R, v.worst_R-v.worst_A).statistic)
                       for v in [a, a.drop('CHEMBL262_Ki')]]
ev = pd.concat(events)
assert len(ev) == 1390 and not ev.duplicated(['dataset','seed','row_i','row_j']).any()
joint = ev[ev.correct_TTA_R & ev.correct_TTA_A]
summary['reversals'] = dict(n=len(ev), joint=len(joint),
                            joint_R=int((joint.R=='reversal').sum()), joint_A=int((joint.A=='reversal').sum()),
                            transitions=pd.crosstab(ev.R,ev.A).to_dict(orient='index'))
ext = pd.DataFrame(external)
summary['external']['opposing_errors'] = ext.groupby('dataset')[['cliff','opposite']].sum().to_dict(orient='index')
for name, data in [('matched',all_runs), ('distinct_graphs',gg), ('pair_orders',ev), ('external',ext)]:
    data.to_csv(out/(name+'.csv'),index=False)
report = json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)
(out/'summary.json').write_text(report+'\n')
print(report)
