from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from resonance import atomic_csv, forms


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fail-after", type=int)
    parser.add_argument("--sleep-per-row", type=float, default=0.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    marker = output / "manifest.json"
    if marker.exists() and not args.force:
        print(f"RESUME_SKIP {output}")
        return
    output.mkdir(parents=True, exist_ok=True)
    for temporary in output.glob("*.tmp"):
        temporary.unlink()

    source = ROOT / f"data/sources/moleculeace/{args.dataset}.csv.gz"
    # Deliberately exclude y: official-test labels are not loaded during preparation.
    split_data = pd.read_csv(source, usecols=["smiles", "cliff_mol", "split"])
    official_train = np.flatnonzero(split_data["split"].eq("train").to_numpy())
    official_test = np.flatnonzero(split_data["split"].eq("test").to_numpy())
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=args.seed)
    fit_pos, val_pos = next(
        splitter.split(official_train, split_data.loc[official_train, "cliff_mol"])
    )
    fit_index = official_train[fit_pos]
    val_index = official_train[val_pos]
    # Access y only for official-training rows. Test-label strings are never converted or retained.
    train_labels: dict[int, float] = {}
    with __import__("gzip").open(source, "rt", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if row["split"] == "train":
                train_labels[index] = float(row["y"])

    roles = {int(index): "train" for index in fit_index}
    roles.update({int(index): "val" for index in val_index})
    base_rows: list[dict[str, object]] = []
    aug_rows: list[dict[str, object]] = []
    for position, index in enumerate(np.concatenate([fit_index, val_index]), start=1):
        role = roles[int(index)]
        smiles = str(split_data.loc[index, "smiles"])
        if args.sleep_per_row:
            time.sleep(args.sleep_per_row)
        base_rows.append({"SMILES": smiles, "y": train_labels[int(index)], "split": role, "row_index": int(index)})
        values = forms(smiles, 3) if role == "train" else [smiles]
        for form_index, value in enumerate(values):
            aug_rows.append(
                {
                    "SMILES": value,
                    "y": train_labels[int(index)],
                    "split": role,
                    "row_index": int(index),
                    "form_index": form_index,
                }
            )
        if args.fail_after is not None and position >= args.fail_after:
            raise RuntimeError("injected official preparation failure")

    test_rows: list[dict[str, object]] = []
    for index in official_test:
        smiles = str(split_data.loc[index, "smiles"])
        for form_index, value in enumerate(forms(smiles, 8)):
            test_rows.append({"SMILES": value, "row_index": int(index), "form_index": form_index})

    atomic_csv(pd.DataFrame(base_rows), output / "base_train_val.csv")
    atomic_csv(pd.DataFrame(aug_rows), output / "aug_train_val.csv")
    atomic_csv(pd.DataFrame(test_rows), output / "test_stress.csv")
    payload = {
        "dataset": args.dataset,
        "seed": args.seed,
        "source": str(source.relative_to(ROOT)),
        "official_train": int(len(official_train)),
        "fit": int(len(fit_index)),
        "validation": int(len(val_index)),
        "official_test": int(len(official_test)),
        "test_label_column_loaded_for_test_rows": False,
        "split": "official train only; cliff-stratified 90/10 fit/validation",
    }
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, marker)
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
