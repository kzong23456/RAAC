"""Reconstruct the matched input rows and compare them with recorded training budgets. CPU only."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
root = Path(__file__).resolve().parents[1]
runs = json.loads((root / 'data/runs.json').read_text(encoding='utf8'))
idx = {(a['dataset'],a['seed'],a['method']):a['training_summary'] for a in runs}
rows=[]
for dataset,seed,method in sorted(idx):
    if method != 'repeat':
        continue
    left,right = [idx[dataset,seed,m] for m in ['repeat','resonance']]
    folder = root / 'data/frozen' / dataset / ('seed_'+str(seed))
    canonical = pd.read_csv(folder/'base_train_val.csv.gz').set_index('row_index')
    aug = pd.read_csv(folder/'aug_train_val.csv.gz')
    assert canonical.index.is_unique
    assert (canonical.loc[aug.row_index,'split'].to_numpy()==aug.split.to_numpy()).all()
    assert np.allclose(canonical.loc[aug.row_index,'y'],aug.y,rtol=0,atol=1e-12)
    train = aug.loc[aug.split=='train'].copy()
    assert not train.duplicated(['row_index','form_index']).any()
    counts = train.groupby('row_index').size()
    assert counts.index.equals(canonical[canonical.split=='train'].sort_index().index)
    assert counts.between(1,3).all()
    repeat = train.copy()
    repeat['SMILES'] = repeat.row_index.map(canonical.SMILES)
    assert repeat.SMILES.notna().all()
    assert repeat.groupby('row_index').size().equals(counts)
    assert repeat[['y','row_index']].equals(train[['y','row_index']])
    for field in ['train_rows','unique_train_molecules','gradient_updates','batch_size','epochs','parameter_count']:
        assert left[field]==right[field],(dataset,seed,field)
    assert left['train_rows']==len(train) and left['unique_train_molecules']==len(counts)
    rows.append(dict(dataset=dataset,seed=seed,fit_molecules=len(counts),training_rows=len(train),
                     min_count=counts.min(),max_count=counts.max(),updates=left['gradient_updates']))
assert len(rows)==40
(root/'recomputed').mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(root/'recomputed/matched_budgets.csv',index=False)
print('Verified matched row construction and recorded budgets for 40 target-seed pairs.')
