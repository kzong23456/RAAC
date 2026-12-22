"""Export the new main and supplementary tables. Run after analyze_scaffolds.py."""
from pathlib import Path
import pandas as pd
import numpy as np

out = Path(__file__).resolve().parents[1] / "recomputed" / "scaffolds"
mol = pd.read_csv(out / "molecules_seed.csv")
pairs = pd.read_csv(out / "pairs_seed.csv")
methods = ["repeat", "resonance", "invariant_aug"]
targets = ["CHEMBL214_Ki","CHEMBL233_Ki","CHEMBL239_EC50","CHEMBL264_Ki","CHEMBL235_EC50","CHEMBL262_Ki"]
assert set(mol.dataset) == set(pairs.dataset) == set(targets)
assert set(mol.seed) == set(pairs.seed) == {11,23,37,53,71}
def weighted_summary(metric, subset, by_target=False):
    if metric == "balanced_worst":
        frame = mol.loc[mol.subset == subset].copy()
        frame["weight"] = 1
        frame["value"] = frame[metric]
    else:
        frame = pairs.loc[pairs.subset == subset].copy()
        frame["weight"] = frame.pairs
        frame["value"] = 100 * frame[metric]
    assert len(frame)==90
    keys = ["method","seed"] + (["dataset"] if by_target else [])
    frame["weighted"] = frame["weight"] * frame["value"]
    sums = frame.groupby(keys)[["weighted","weight"]].sum()
    return sums.weighted / sums.weight

rows=[]
for subset,metric in [
    ("all","balanced_worst"),("cliff","balanced_worst"),
    ("all","tta_direction"),("all","all_forms_correct"),
    ("all","reversals"),("all","all_forms_wrong"),
    ("same","all_forms_correct"),("different","all_forms_correct")]:
    series = weighted_summary(metric,subset)
    for m in methods:
        rows.append(dict(subset=subset,metric=metric,method=m,
                         mean=series[m].mean(),sd=series[m].std(ddof=1)))
pd.DataFrame(rows).to_csv(out/"table2.csv",index=False)
columns={}
for subset,metric in [("all","balanced_worst"),("cliff","balanced_worst"),
                      ("all","reversals"),("all","all_forms_correct")]:
    target_means = weighted_summary(metric,subset,True).groupby(["method","dataset"]).mean()
    for m in methods[:2]:
        columns[f"{metric}_{subset}_{m}"] = target_means[m]
s6 = pd.DataFrame(columns).loc[targets].copy()
s6.loc["All targets"] = s6.loc[targets].mean()
s6.loc["Without M262"] = s6.loc[targets[:-1]].mean()
s6.to_csv(out/"tableS6.csv")
print("Table 2 and Table S6 exported. Percentages use a 0 to 100 scale.")
