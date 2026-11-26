# Experimental protocol

## Inputs and splits

MoleculeACE source row numbers are stable entity identifiers within each target.
The outer train/test split is the frozen `split` column in the source tables.
Within the outer training partition, a cliff-stratified 90/10 split defines fit
and canonical validation rows independently for each seed. No test labels enter
network fitting or checkpoint selection. `data/frozen/` preserves the exact
prepared CSV bytes, so retraining does not depend on later RDKit enumeration
changes. `prepare_moleculeace.py` reconstructs those inputs from the source tables.

BindingDB curation retains finite positive exact Ki values for single-chain,
non-complex targets. Repeated measurements for a target/structure must span at
most one log10 unit. Activities are 9 − log10(Ki in nM); accepted measurements
are aggregated by median Ki. Canonical structures overlapping the six benchmark
targets are removed. Articles are ordered by publication date, the latest 20%
form the test partition, and an article-hash rule assigns validation articles
among earlier articles. Molecules found across periods remain in their earliest
partition. The released curated subsets preserve the resulting assignment.

Endpoint eligibility requires at least 200 training molecules, 50 test molecules,
20 training cliff pairs and max(15, ceil(0.05 × training size)) validation
molecules. Eligible endpoints are ranked by training cliff-pair count and
training size, then identifier. Two endpoints satisfy these criteria in the
frozen candidate table. `curate_bindingdb.py` accepts the original articles TSV
and candidate-target table if source-level curation is required. The complete
database dump is not necessary for training from the released fixed inputs.
The exact input snapshot hash is recorded in `data/source_provenance.json`.

## Forms and training

RDKit's resonance supplier uses `ALLOW_CHARGE_SEPARATION`. Canonical is form 0;
duplicate isomeric SMILES are removed in supplier order. Training retains at most
three forms per fit molecule; validation uses the canonical input for selection;
stress evaluation retains at most eight forms. Enumeration is finite and depends
on the supplier and parser. `data/inference/` freezes the actual evaluation inputs
separately for each backbone. ACANet inputs are recovered from the SMILES stored
in its archived per-form prediction tables; GraphCliff inputs are the prepared
test forms, whose indices match its original outputs. Each input table is
verified across every method and seed that uses it. This preserves the historical
enumeration and serialization differences between the two prediction paths.
The shared-index sensitivity analysis does not establish identical serialization
for the original GraphCliff prediction CSVs, which did not store SMILES.

Canonical uses one input per molecule. Repeat uses augmented molecule
multiplicities with the canonical structure substituted in each training row.
Resonance uses the different retained structures. The invariant controls keep
the 39 atom / 10 bond feature dimensions and mask representation-sensitive
channels; topology fingerprints replace the two similarity fingerprints.

ACANet uses PNA widths 64/128/256/512, global max pooling, and dense widths
256/128/32. Loss is MAE plus the weighted ACA embedding loss. The pinned upstream
implementation averages eligible triplet penalties including zero-valued hinge
terms, with unsquared p=2 distances and structural gating disabled. Positive
activity gaps are below the target-specific lower threshold and negative gaps
are at least the upper threshold. Target-specific α and thresholds are in
`configs/acanet/`. Adam uses lr=1e-4, weight decay=1e-5 and batch size 128.
All controlled ACANet groups train for 100 complete epochs. The canonical
convergence control trains for 800 epochs on the first three benchmark targets.
Model selection uses the lowest canonical validation RMSE.

GraphCliff uses its pinned source architecture with hidden width 256, three
layers, four groups and mid_K=3. The top-level dropout argument is zero;
the upstream LongPoly blocks retain their internal default dropout of 0.1.
AdamW has lr=1e-4, weight
decay=1e-5 and betas=(0.9,0.95), gradient clipping at 1.0, ten warmup epochs,
then cosine decay to 1e-6. Its limit is 100 epochs with patience 15 and minimum
validation-MSE improvement 1e-4. It uses the identical target/seed fit and
validation rows. Its input parser retains the original per-form behavior; the
common-index sensitivity table records the resulting representation comparison.

## Metrics

Each model's TTA prediction is its equal-weight mean over retained forms.
Canonical RMSE uses form 0. Worst-form RMSE takes each molecule's maximum
squared prediction error across forms, averages across molecules, then takes
the square root. Cliff worst-form RMSE restricts that average to cliff molecules.
Orbit SD averages the population standard deviation of per-form predictions
within each molecule. K=1 molecules have orbit SD zero.

Cliff-pair endpoints have consensus structural similarity at least 0.9 in the
upstream implementation and an absolute activity gap strictly greater than 1.
The similarity combines Morgan, simplified graph/scaffold fingerprints and
normalized SMILES Levenshtein similarity as implemented in the pinned source.
Pairs are oriented by row_i < row_j. Pair ΔRMSE compares predicted and observed
signed activity gaps. Ranking accuracy measures agreement of gap signs; a zero
predicted gap is incorrect for a true cliff pair. The released fixed pair lists
do not depend on any model prediction. Pairs can share molecules.

All prediction-based errors are in log10 activity units. Lower error and orbit
SD are better; higher direction accuracy is better. Stability, ordinary accuracy
and cliff-pair discrimination describe different aspects of performance.

## Aggregation and recorded findings

Five seeds are averaged within each target for target-level contrasts. Bootstrap
resampling uses targets as the independent units, 20,000 resamples, and the
recorded random seed 20261123. Seeds are not treated as independent targets.
Macro tables average targets within each seed, then report the mean and sample
SD across seed macros. Relative reduction of macro error is distinguished from
the mean of per-target/seed relative reductions.

Against matched repetition, the recorded macro worst-form RMSE decreases from
0.8442 to 0.7384 (12.53%) and cliff worst-form RMSE from 0.9611 to 0.8150
(15.20%). Both improve on all six benchmark targets; external worst-form error
improves on both endpoints. The invariant augmented control is stronger on
worst-form error and pair ranking in the aggregate. The archive retains these
comparisons alongside RA-ACANET, canonical, repetition and GraphCliff results.

## Portability changes

Project-specific paths and controllers were replaced with repository-relative
paths and a serial launcher. Upstream source revisions, loss computation,
feature masking, splits and original outputs are preserved. A guarded CUDA
device-selection line in the fetched ACANet source enables CPU runs and leaves
the CUDA path unchanged. Headless import shims disable unused plotting APIs.
New helpers perform hash verification, compact input expansion, timeouts and
explicit device selection. These changes are recorded separately from the
frozen training histories and outputs.
