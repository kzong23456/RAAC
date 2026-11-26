"""Score available retrained outputs; enumerate missing runs explicitly."""
from pathlib import Path
import argparse,json,os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(k,'2')
import pandas as pd
from metric_functions import score
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--require-complete',action='store_true');a=p.parse_args()
    runs=json.loads((ROOT/'data/runs.json').read_text());mol=pd.read_csv(ROOT/'data/evaluation/molecule_predictions.csv.gz');pairs=pd.read_csv(ROOT/'data/evaluation/pair_predictions.csv.gz')
    keys=['family','dataset','seed','method'];mg=mol.groupby(keys);pg=pairs.groupby(keys);rows=[];missing=[]
    for r in runs:
        key=tuple(r[k] for k in keys);path=ROOT/'results/reruns'/r['family']/r['dataset']/f'seed_{r["seed"]}'/r['method']/'stress/form_predictions.csv'
        if not path.is_file():missing.append(dict(zip(keys,key)));continue
        expected=pd.read_csv(ROOT/r['inference_input_path'],usecols=['row_index','form_index'])
        values=score(pd.read_csv(path),mg.get_group(key),pg.get_group(key),expected_forms=expected);rows.append(dict(zip(keys,key),**values))
    dest=ROOT/'recomputed';dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'rerun_metrics.csv',index=False)
    (dest/'missing_reruns.json').write_text(json.dumps(missing,indent=2))
    print(json.dumps({'scored':len(rows),'missing':len(missing),'expected':len(runs)}))
    if a.require_complete and missing:raise RuntimeError('Retraining is incomplete')

if __name__=='__main__':main()
