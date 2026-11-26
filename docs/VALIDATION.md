# Release validation

The recorded outputs and the portable execution code were checked separately.

| Check | Scope | Result |
|---|---|---|
| Original prediction byte hashes | All 225 runs, compared with the experiment source | Identical |
| Frozen training inputs | 140 prepared CSV files | SHA-256 verified |
| Frozen inference forms | 14 backbone/target tables covering all 225 runs | Identities and available input SMILES verified |
| Numerical reconstruction | All 225 runs and every reported primary metric | Maximum absolute difference 4.44e-16 |
| Strong-baseline shared-index sensitivity | 30 GraphCliff runs | Recomputed |
| Device refusal | Both backbones in CPU mode with a conflicting CUDA mask | Rejected before output creation |
| Timeout termination | Both backbones | Process group terminated |
| Interrupted training | Both backbones, 24 fit and 8 validation molecules, 2 epochs | Resumed parameters and history exactly equal to continuous execution |
| Interrupted prediction | Both backbones, 8 molecules and 51 forms | Resumed outputs exactly equal to continuous execution |

Runtime checks used two CPU threads and exposed zero CUDA devices. Their
machine-independent results are in `runtime_verification.json`. The checks use
the recorded training package versions and do not constitute a new full-benchmark
training run. The full 225-run validation reconstructs the original recorded
predictions. Training adapters preserve the original numerical operations, with
additional device guards, relative paths and complete RNG restoration for resume.

The public tree was scanned, including decompressed tables, for credentials,
personal identifiers, absolute machine paths and extraneous project files. Git history
starts from the cleaned release and uses a generic contributor identity.

To rerun the numerical check, execute `python scripts/reproduce_results.py`.
To repeat the failure/recovery check with the training dependencies installed,
execute `python scripts/check_runtime.py`.
