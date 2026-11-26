#!/usr/bin/env python3
"""Freeze BindingDB external splits while keeping held-out labels out of model code."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/headless"))
sys.path.insert(0, str(ROOT / "vendor/GraphCliff"))
from cliffs import ActivityCliffs  # noqa: E402


SMILES = "Ligand SMILES"
INCHIKEY = "Ligand InChI Key"
TARGET = "Target Name"
KI = "Ki (nM)"
DOI = "Article DOI"
DATE = "Date of publication"
CHAINS = "Number of Protein Chains in Target (>1 implies a multichain complex)"
UNIPROT = "UniProt (SwissProt) Primary ID of Target Chain 1"
EXACT_NUMBER = re.compile(r"^\s*(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*$")
MOLECULEACE_TARGETS = [
    "CHEMBL214_Ki", "CHEMBL233_Ki", "CHEMBL239_EC50",
    "CHEMBL264_Ki", "CHEMBL235_EC50", "CHEMBL262_Ki",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonicalize(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def article_id(row: pd.Series) -> str:
    doi = str(row[DOI]).strip()
    if doi and doi.lower() != "nan":
        return "DOI:" + doi.lower()
    date = str(row[DATE]).strip()
    return "NO_DOI:" + date


def stable_bucket(value: str, modulo: int = 10) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16) % modulo


def load_overlap_smiles() -> set[str]:
    overlap: set[str] = set()
    for target in MOLECULEACE_TARGETS:
        frame = pd.read_csv(ROOT / f"data/sources/moleculeace/{target}.csv.gz", usecols=["smiles"])
        for smiles in frame.smiles.astype(str):
            canonical = canonicalize(smiles)
            if canonical:
                overlap.add(canonical)
    return overlap


def count_train_cliff_pairs(frame: pd.DataFrame) -> int:
    if len(frame) < 2:
        return 0
    matrix = ActivityCliffs(
        frame.SMILES.astype(str).tolist(), frame.ki_nM.to_numpy(float)
    ).find_cliffs(similarity=0.9, potency_fold=10)
    return int(np.triu(matrix, 1).sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--candidate-table", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")

    candidates = pd.read_csv(args.candidate_table).uniprot.astype(str).tolist()
    usecols = [SMILES, INCHIKEY, TARGET, KI, DOI, DATE, CHAINS, UNIPROT]
    pieces = []
    for chunk in pd.read_csv(
        args.input, sep="\t", usecols=usecols, dtype=str,
        chunksize=args.chunksize, on_bad_lines="skip", low_memory=False,
    ):
        exact = chunk[KI].fillna("").str.match(EXACT_NUMBER)
        single = chunk[CHAINS].fillna("").str.strip().eq("1")
        selected = chunk[UNIPROT].fillna("").str.strip().isin(candidates)
        # Exclude explicitly annotated complexes and sequence mutants. This is a
        # structure/target-identity rule and does not use activity values.
        clean_target = ~chunk[TARGET].fillna("").str.contains(r"\[|\+|dimer", case=False, regex=True)
        pieces.append(chunk.loc[exact & single & selected & clean_target].copy())
    raw = pd.concat(pieces, ignore_index=True)
    raw["ki_nM"] = pd.to_numeric(raw[KI], errors="raise")
    raw = raw.loc[np.isfinite(raw.ki_nM) & (raw.ki_nM > 0)].copy()
    raw["SMILES"] = raw[SMILES].map(canonicalize)
    raw = raw.dropna(subset=["SMILES"])
    raw["article_id"] = raw.apply(article_id, axis=1)
    raw["publication_date"] = pd.to_datetime(raw[DATE], errors="coerce")
    raw["log10_ki"] = np.log10(raw.ki_nM)

    # Frozen, symmetric replicate consistency rule.
    spread = raw.groupby([UNIPROT, "SMILES"])["log10_ki"].agg(lambda x: float(x.max() - x.min()))
    stable_keys = set(spread.loc[spread <= 1.0].index)
    raw = raw.loc[
        [(uid, smiles) in stable_keys for uid, smiles in zip(raw[UNIPROT], raw.SMILES)]
    ].copy()

    moleculeace_overlap = load_overlap_smiles()
    raw["moleculeace_overlap"] = raw.SMILES.isin(moleculeace_overlap)
    removed_overlap = int(raw.moleculeace_overlap.sum())
    raw = raw.loc[~raw.moleculeace_overlap].copy()

    candidate_rows = []
    frozen: dict[str, dict[str, object]] = {}
    for uid in candidates:
        target = raw.loc[raw[UNIPROT].eq(uid)].copy()
        if target.empty:
            continue
        article_dates = target.groupby("article_id")["publication_date"].max().sort_values(
            kind="mergesort", na_position="first"
        )
        n_test_articles = max(1, math.ceil(0.20 * len(article_dates)))
        test_articles = set(article_dates.index[-n_test_articles:])
        target["split"] = np.where(
            target.article_id.isin(test_articles), "test",
            np.where(target.article_id.map(stable_bucket).eq(0), "val", "train"),
        )
        # A molecule observed in multiple eras is retained in its earliest split only.
        order = {"train": 0, "val": 1, "test": 2}
        molecule_split = target.groupby("SMILES")["split"].agg(lambda x: min(x, key=order.get))
        target["assigned_split"] = target.SMILES.map(molecule_split)
        target = target.loc[target.split.eq(target.assigned_split)].copy()

        aggregate = (
            target.groupby(["SMILES", "assigned_split"], as_index=False)
            .agg(ki_nM=("ki_nM", "median"), n_measurements=("ki_nM", "size"),
                 n_articles=("article_id", "nunique"))
            .rename(columns={"assigned_split": "split"})
        )
        aggregate["y"] = 9.0 - np.log10(aggregate.ki_nM)
        train = aggregate.loc[aggregate.split.eq("train")].reset_index(drop=True)
        val = aggregate.loc[aggregate.split.eq("val")].reset_index(drop=True)
        test = aggregate.loc[aggregate.split.eq("test")].reset_index(drop=True)
        cliff_pairs = count_train_cliff_pairs(train)
        minimum_validation = max(15, math.ceil(0.05 * len(train)))
        eligible = (
            len(train) >= 200 and len(test) >= 50 and cliff_pairs >= 20
            and len(val) >= minimum_validation
        )
        candidate_rows.append(
            {"uniprot": uid, "train_molecules": len(train), "val_molecules": len(val),
             "test_molecules": len(test), "train_cliff_pairs": cliff_pairs,
             "minimum_validation": minimum_validation,
             "articles": int(target.article_id.nunique()), "eligible": eligible}
        )
        frozen[uid] = {"train": train, "val": val, "test": test}

    selection = pd.DataFrame(candidate_rows).sort_values(
        ["eligible", "train_cliff_pairs", "train_molecules", "uniprot"],
        ascending=[False, False, False, True],
    )
    selected = selection.loc[selection.eligible].head(3).uniprot.tolist()
    selection.to_csv(args.output_dir / "bindingdb_train_only_endpoint_selection.csv", index=False)

    manifest: dict[str, object] = {
        "source": args.input.name, "source_sha256": sha256(args.input),
        "candidate_table": args.candidate_table.name,
        "moleculeace_unique_structures": len(moleculeace_overlap),
        "overlap_measurement_rows_removed": removed_overlap,
        "selected_uniprots": selected,
        "heldout_labels_used_for_endpoint_selection": False,
        "selection_fields": ["train_molecules", "test_molecules", "train_cliff_pairs"],
        "targets": {},
    }
    for uid in selected:
        folder = args.output_dir / uid
        sealed = folder / "sealed"
        sealed.mkdir(parents=True, exist_ok=True)
        train = frozen[uid]["train"]
        val = frozen[uid]["val"]
        test = frozen[uid]["test"]
        public_columns = ["SMILES", "y", "n_measurements", "n_articles"]
        train[public_columns].to_csv(folder / "train.csv", index=False)
        val[public_columns].to_csv(folder / "val.csv", index=False)
        test[["SMILES", "n_measurements", "n_articles"]].to_csv(
            folder / "test_unlabeled.csv", index=False
        )
        labels_path = sealed / "test_labels.csv"
        test[["SMILES", "y"]].to_csv(labels_path, index=False)
        os.chmod(labels_path, 0o400)
        manifest["targets"][uid] = {
            "train_molecules": len(train), "val_molecules": len(val),
            "test_molecules": len(test),
            "train_cliff_pairs": int(
                selection.loc[selection.uniprot.eq(uid), "train_cliff_pairs"].iloc[0]
            ),
            "test_labels_sha256": sha256(labels_path),
            "test_labels_mode": "0400",
        }

    manifest_path = args.output_dir / "bindingdb_external_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(selection.to_string(index=False))
    print(json.dumps({k: v for k, v in manifest.items() if k != "targets"}, indent=2))
    print(json.dumps(manifest["targets"], indent=2))
    if len(selected) < 2:
        raise RuntimeError(f"fewer than two eligible untouched endpoints: {selected}")


if __name__ == "__main__":
    main()
