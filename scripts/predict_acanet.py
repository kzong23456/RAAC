#!/usr/bin/env python3
"""Label-locked form predictions for equal-budget ACANET controls."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/headless"))
sys.path.insert(0, str(ROOT / "vendor/ACANet"))
from clsar import ACANet  # noqa: E402
from clsar.feature import Gen39AtomFeatures  # noqa: E402
from train_acanet import training_frame  # noqa: E402
from invariant_features import InvariantACANetFeatures  # noqa: E402

RDLogger.DisableLog("rdApp.warning")


def resonance_forms(smiles: str, maximum: int = 8) -> list[str]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return [smiles]
    values = [Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)]
    seen = set(values)
    try:
        supplier = Chem.ResonanceMolSupplier(
            molecule, flags=int(Chem.ALLOW_CHARGE_SEPARATION), maxStructs=maximum
        )
        for form in supplier:
            value = Chem.MolToSmiles(
                form, canonical=True, isomericSmiles=True, kekuleSmiles=True
            )
            if value not in seen:
                seen.add(value)
                values.append(value)
            if len(values) >= maximum:
                break
    except Exception:
        pass
    return values


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--variant",
        choices=("canonical", "repeat", "resonance", "invariant_aug", "invariant"),
        required=True,
    )
    parser.add_argument("--partition", choices=("train", "test"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-visible-gpu", default="")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--prep-root", type=Path)
    parser.add_argument("--config-dataset")
    parser.add_argument("--stress-file", type=Path)
    parser.add_argument("--fail-after-predictions", action="store_true")
    parser.add_argument("--sleep-before", type=float, default=0.0)
    args = parser.parse_args()

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if args.device == "cuda":
        if not visible or visible != args.expected_visible_gpu or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one explicitly selected CUDA device is required")
    elif visible not in {"", "-1"} or torch.cuda.device_count() != 0:
        raise RuntimeError("CPU mode must not expose any CUDA devices")
    torch.set_num_threads(args.cpu_threads)
    if args.sleep_before:
        time.sleep(args.sleep_before)

    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "form_predictions.csv"
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        print(f"RESUME_SKIP {manifest_path}")
        return
    if prediction_path.is_file():
        frame = pd.read_csv(prediction_path)
        payload = {
            "dataset": args.dataset, "seed": args.seed, "variant": args.variant,
            "partition": args.partition, "official_labels_read": False,
            "molecules": int(frame["row_index"].nunique()), "forms": int(len(frame)),
            "resume_from_predictions": True,
        }
        atomic_json(manifest_path, payload)
        print("RESUME_FROM_FORM_PREDICTIONS", json.dumps(payload), flush=True)
        return

    if args.stress_file is not None:
        stress = pd.read_csv(args.stress_file)
        required = {"row_index", "form_index", "SMILES"}
        if not required.issubset(stress.columns):
            raise RuntimeError(f"stress file missing columns: {required - set(stress.columns)}")
        if "cliff_mol" not in stress:
            stress["cliff_mol"] = False
    else:
        source_path = ROOT / f"data/sources/moleculeace/{args.dataset}.csv.gz"
        source = pd.read_csv(source_path, usecols=["smiles", "cliff_mol", "split"]).reset_index(names="row_index")
        selected = source.loc[source["split"].eq(args.partition)]
        rows: list[dict[str, object]] = []
        for row in selected.itertuples(index=False):
            for form_index, form in enumerate(resonance_forms(str(row.smiles))):
                rows.append(
                    {
                        "row_index": int(row.row_index), "form_index": form_index,
                        "cliff_mol": bool(row.cliff_mol), "SMILES": form,
                    }
                )
        stress = pd.DataFrame(rows)

    prep = (
        args.prep_root / f"seed_{args.seed}"
        if args.prep_root is not None
        else ROOT / f"data/processed/{args.dataset}/seed_{args.seed}"
    )
    trainval = training_frame(prep, args.variant)
    fit = trainval.loc[trainval["split"].eq("train")]
    config_path = (
        ROOT / "configs/acanet" / f"{args.config_dataset or args.dataset}.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    loss, training = config["loss"], config["training"]
    model = ACANet(
        epochs=1, batch_size=int(training["batch_size"]), lr=float(training["lr"]),
        alpha=float(loss["alpha"]), cliff_lower=float(loss["cliff_lower"]),
        cliff_upper=float(loss["cliff_upper"]), squared=bool(loss["squared"]),
        p=float(loss["p"]), gpuid=0, work_dir=str(output),
        pre_transform=InvariantACANetFeatures() if args.variant in {"invariant_aug", "invariant"} else Gen39AtomFeatures(),
    )
    train_dataset = model._Xy_to_dataset(fit["SMILES"].astype(str).tolist(), fit["y"].to_numpy(float))
    network, optimizer, aca_loss, saver = model._setup(
        train_dataset, model.alpha, model.cliff_lower, model.cliff_upper
    )
    checkpoint = torch.load(args.checkpoint_dir / "best_model.pt", map_location="cpu", weights_only=False)
    network.load_state_dict(checkpoint["model_state_dict"], strict=True)
    network.eval()
    model.model, model.optimizer, model.aca_loss, model.saver = network, optimizer, aca_loss, saver
    prediction = model.predict(stress["SMILES"].astype(str).tolist())
    if len(prediction) != len(stress) or not np.isfinite(prediction).all():
        raise RuntimeError("invalid form predictions")
    stress["prediction"] = prediction
    temporary = prediction_path.with_suffix(".csv.tmp")
    stress.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, prediction_path)
    if args.fail_after_predictions:
        raise RuntimeError("injected failure after atomic form predictions")
    payload = {
        "dataset": args.dataset, "seed": args.seed, "variant": args.variant,
        "partition": args.partition, "official_labels_read": False,
        "molecules": int(stress["row_index"].nunique()), "forms": int(len(stress)),
        "resume_from_predictions": False,
    }
    atomic_json(manifest_path, payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
