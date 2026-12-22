# RAAC

Resonance-form augmentation for activity-cliff-aware molecular prediction.
The release provides frozen inputs, training adapters, per-form predictions and
numerical analyses for six MoleculeACE targets and two BindingDB endpoints.

## Recompute the recorded results

Python 3.10 or later is required. This path uses a CPU and does not download
models, train networks or access a remote machine.

```bash
python -m pip install -r requirements-evaluation.txt
python scripts/reproduce_results.py
python scripts/analyze_results.py --metrics recomputed/recomputed_metrics.csv --output-dir recomputed/analysis
python scripts/analyze_subgroups.py
python scripts/analyze_common_indices.py
```

The first command verifies input SHA-256 hashes, reconstructs all 225 runs from
per-form outputs and checks the metrics against `results/reference_metrics.csv`
with an absolute tolerance of 1e-10. Outputs go to `recomputed/`. The analyses
include canonical/TTA errors, worst-form errors, orbit SD, cliff-pair activity
differences, ranking accuracy, target-level contrasts and the training × TTA
ablation. All methods and seeds, including unfavorable comparisons, are retained.

## Evaluation data and analyses

The repository ZIP contains all inputs and results needed for CPU evaluation.
Extract it and run commands from the directory containing this README. The
[reference calculations](results/analyses/) stay separate from new outputs in
`recomputed/`. The [chemical examples](data/chemical_cases.json) record how
molecules and pairs were selected. See the [data sources](THIRD_PARTY.md)
for attribution and reuse terms.

After running `python scripts/reproduce_results.py` as above, check exposure
and evaluate predictions for the same compounds, pairs and seeds:

```bash
python scripts/verify_matched_exposure.py
python scripts/paired_checks.py
```

The first check matches labels, row counts, molecular multiplicities and total
optimizer updates for 40 paired runs. The second reads the supplied graph
classes unless you have generated new ones in `recomputed/additional/`.
[Paired results](results/analyses/additional/) include per-run metrics, changes
in the order of fixed pairs and external error comparisons. The intersection
of correct rankings after averaging is defined separately for each pair and seed.

For scaffold weighting and ranking across all retained forms, install RDKit
2025.09.1 in the evaluation environment:

```bash
python -m pip install rdkit==2025.9.1
python scripts/analyze_scaffolds.py
python scripts/export_scaffold_tables.py
```

The [scaffold results](results/analyses/scaffolds/) include coverage,
target summaries and estimates with equal weights for pairs or targets.
Only scaffold-specific calculations omit the four empty scaffolds.

To regenerate graph classes, use a separate Python 3.10–3.13 environment with
the RDKit version used for training. Run in the same extracted directory:

```bash
python -m pip install -r requirements-evaluation.txt rdkit==2026.3.5 networkx==3.4.2
python scripts/graph_identity.py
python scripts/paired_checks.py
```

Graph matches preserve all 39 atom and 10 bond features under atom reordering.
Within each record, the first retained encoding of each distinct graph supplies
its prediction. The sensitivity analysis includes only records with at least two
graphs. It leaves the original fits and the primary scores unchanged.

## Retrain from the fixed inputs

The recorded training environment uses Python 3.10 and the package versions in
`configs/software_versions.json`. Install a PyTorch build suitable for the chosen
CPU or CUDA runtime, then the remaining dependencies. The full requirements file
pins the recorded PyTorch version. An optional China mirror can be selected with
`--index-url https://pypi.tuna.tsinghua.edu.cn/simple`; CUDA wheels may require the
official PyTorch package index instead.

```bash
python -m pip install -r requirements-training.txt
python scripts/fetch_upstream.py
python scripts/materialize_data.py
python scripts/run_experiments.py --family equal_budget --dataset CHEMBL214_Ki --seed 11 --method resonance
```

The last command prints a plan. To execute that run on one explicitly chosen GPU:

```bash
python scripts/run_experiments.py --family equal_budget --dataset CHEMBL214_Ki --seed 11 --method resonance --device cuda --gpu 0 --execute
```

Run an individual CPU experiment by adding `--execute` to the plan command.
For a full benchmark, omit the dataset, seed and method filters. Execution is
serial, uses at most two CPU threads by default and leaves at least 30 cores available
on machines with more than 30 logical CPUs. Specify only a device allocated for
this experiment. A device being idle is not an allocation decision.

The default per-stage timeout is six hours (`--timeout` changes it). A timeout
terminates the process group. Repeating the same command resumes from atomic
epoch checkpoints, including optimizer and random states for both backbones,
with deterministic epoch shuffles for GraphCliff. Completed runs are skipped.
Run `python scripts/check_runtime.py` before starting a long training campaign.

After retraining, score the resulting predictions without changing the reference:

```bash
python scripts/score_reruns.py
```

It writes `recomputed/rerun_metrics.csv` and reports missing runs. Partial runs
are listed explicitly. The archived predictions reproduce the recorded metrics;
training on a different numerical software stack can produce different values.

## Experiments and names

| Family | Methods | Targets × seeds | Runs |
|---|---|---:|---:|
| `equal_budget` | `canonical`, `repeat`, `resonance`, `invariant`, `invariant_aug` | 6 × 5 | 150 |
| `strong_baseline` | `GraphCliff` | 6 × 5 | 30 |
| `external` | `canonical`, `repeat`, `resonance` | 2 × 5 | 30 |
| `convergence_800` | `canonical_800` | 3 × 5 | 15 |

`resonance` is RA-ACANET. `repeat` repeats each canonical training structure as
many times as its retained augmented forms. Thus the two groups have identical
sample multiplicities, minibatch counts and training epochs. `invariant` and
`invariant_aug` are same-backbone feature-mask controls inspired by RIGR; neither
is the complete RIGR system. The architecture and parameter count are unchanged.

The six targets are CHEMBL214_Ki, CHEMBL233_Ki, CHEMBL239_EC50, CHEMBL264_Ki,
CHEMBL235_EC50 and CHEMBL262_Ki. The external Ki endpoints are UniProt P00742
and P00734. Seeds are 11, 23, 37, 53 and 71. External endpoints use the fixed
CHEMBL233_Ki loss configuration and their frozen article-grouped splits.
The external labels are released for scoring and are absent from training and
per-form prediction inputs.

## Repository layout

- `scripts/`: preparation, controlled training, prediction and evaluation.
- `configs/`: exact loss settings, software versions, protocol and upstream pins.
- `data/frozen/`: gzip-compressed, byte-preserved prepared training/validation
  tables and label-free test forms for every target and seed.
- `data/sources/`: six benchmark source tables and the curated external subsets.
- `data/evaluation/`: frozen labels, fixed cliff pairs and recorded histories.
- `data/inference/`: exact label-free inference forms for each backbone/target.
- `data/runs.json`: run identities, training summaries and prediction hashes.
- `results/predictions/`: all original per-form model outputs, losslessly gzipped.
- `results/`: reference metrics, target/seed summaries and sensitivity analyses.
- `docs/PROTOCOL.md`: definitions, preprocessing and interpretation of results.

Model checkpoints, bulk database dumps and generated figures are excluded.
Upstream software is fetched into the ignored `vendor/` directory with exact
commit and content checks. Original data and software retain their own terms;
see [THIRD_PARTY.md](THIRD_PARTY.md).
