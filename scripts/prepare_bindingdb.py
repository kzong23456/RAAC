#!/usr/bin/env python3
"""Create label-locked ACANET inputs for the frozen BindingDB endpoints."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/headless"))
sys.path.insert(0, str(ROOT / "vendor/GraphCliff"))
from cliffs import moleculeace_similarity  # noqa: E402
from resonance import atomic_csv, forms  # noqa: E402


def cliff_flags(smiles: list[str], labels: np.ndarray) -> np.ndarray:
    similarity = moleculeace_similarity(smiles, similarity=0.9)
    delta = np.abs(labels[:, None] - labels[None, :])
    pairs = (similarity == 1) & (delta > 1.0)
    np.fill_diagonal(pairs, False)
    return pairs.any(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--uniprot", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fail-after", type=int)
    parser.add_argument("--sleep-per-row", type=float, default=0.0)
    args = parser.parse_args()
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        print(f"RESUME_SKIP {manifest_path}")
        return
    folder = args.source_root / args.uniprot
    def read(name):
        path = folder / name
        return pd.read_csv(path if path.exists() else path.with_suffix(path.suffix + ".gz"))
    train = read("train.csv")
    validation = read("val.csv")
    test = read("test_unlabeled.csv")
    dev = pd.concat([
        train.assign(split="train"), validation.assign(split="val")
    ], ignore_index=True)
    dev["row_index"] = np.arange(len(dev), dtype=int)
    flags = cliff_flags(dev.SMILES.astype(str).tolist(), dev.y.to_numpy(float))
    dev["cliff_mol"] = flags

    base = dev[["SMILES", "y", "split", "row_index", "cliff_mol"]].copy()
    augmented_rows = []
    for position, row in enumerate(dev.itertuples(index=False), start=1):
        if args.sleep_per_row:
            time.sleep(args.sleep_per_row)
        values = forms(str(row.SMILES), 3) if row.split == "train" else [str(row.SMILES)]
        for form_index, value in enumerate(values):
            augmented_rows.append({
                "SMILES": value, "y": float(row.y), "split": row.split,
                "row_index": int(row.row_index), "form_index": form_index,
                "cliff_mol": bool(row.cliff_mol),
            })
        if args.fail_after is not None and position >= args.fail_after:
            raise RuntimeError("injected failure before atomic output publication")
    validation_stress = []
    for row in dev.loc[dev.split.eq("val")].itertuples(index=False):
        for form_index, value in enumerate(forms(str(row.SMILES), 8)):
            validation_stress.append({
                "SMILES": value, "y": float(row.y), "row_index": int(row.row_index),
                "form_index": form_index, "cliff_mol": bool(row.cliff_mol),
            })

    test_start = len(dev)
    test_index = test[["SMILES"]].copy()
    test_index["row_index"] = np.arange(test_start, test_start + len(test), dtype=int)
    test_stress = []
    for row in test_index.itertuples(index=False):
        for form_index, value in enumerate(forms(str(row.SMILES), 8)):
            test_stress.append({
                "SMILES": value, "row_index": int(row.row_index), "form_index": form_index,
            })

    atomic_csv(base, output / "base_train_val.csv")
    atomic_csv(pd.DataFrame(augmented_rows), output / "aug_train_val.csv")
    atomic_csv(pd.DataFrame(validation_stress), output / "validation_stress.csv")
    atomic_csv(test_index, output / "test_index.csv")
    atomic_csv(pd.DataFrame(test_stress), output / "test_stress.csv")
    payload = {
        "dataset": f"BINDINGDB_{args.uniprot}_Ki", "uniprot": args.uniprot,
        "seed": args.seed, "train": len(train), "validation": len(validation),
        "test": len(test), "train_rows_after_resonance": int(
            pd.DataFrame(augmented_rows).split.eq("train").sum()
        ),
        "test_labels_read": False, "test_labels_path_opened": False,
        "fixed_config_source": "CHEMBL233_Ki",
    }
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_path)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
