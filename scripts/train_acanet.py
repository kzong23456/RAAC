#!/usr/bin/env python3
"""Equal-update ACANET control with atomic epoch checkpoints and exact resume."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error
from torch_geometric.loader import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/headless"))
sys.path.insert(0, str(ROOT / "vendor/ACANet"))
from clsar import ACANet  # noqa: E402
from clsar.feature import Gen39AtomFeatures  # noqa: E402
from clsar.model.train import predict, test, train  # noqa: E402
from invariant_features import InvariantACANetFeatures  # noqa: E402
from resonance import forms  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--variant",
        choices=("canonical", "repeat", "resonance", "invariant_aug", "invariant"),
        required=True,
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prep-root", type=Path)
    parser.add_argument("--config-dataset")
    parser.add_argument("--expected-visible-gpu", default="")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--fail-after-epoch", type=int)
    parser.add_argument("--sleep-before", type=float, default=0.0)
    return parser.parse_args()


def atomic_torch(payload: dict[str, object], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def atomic_json(payload: dict[str, object], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def training_frame(prep: Path, variant: str) -> pd.DataFrame:
    base = pd.read_csv(prep / "base_train_val.csv")
    if variant in {"canonical", "invariant"}:
        return base
    augmented = pd.read_csv(prep / "aug_train_val.csv")
    if variant in {"resonance", "invariant_aug"}:
        return augmented
    canonical = base.set_index("row_index")["SMILES"]
    repeated = augmented.copy()
    train_mask = repeated["split"].eq("train")
    repeated.loc[train_mask, "SMILES"] = (
        repeated.loc[train_mask, "row_index"].map(canonical).astype(str)
    )
    if repeated.loc[train_mask, "SMILES"].isna().any():
        raise RuntimeError("canonical mapping failed")
    return repeated


def capture_rng() -> dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state: dict[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def main() -> None:
    args = parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if args.device == "cuda":
        if not visible or visible != args.expected_visible_gpu or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one explicitly selected CUDA device is required")
    elif visible not in {"", "-1"} or torch.cuda.device_count() != 0:
        raise RuntimeError("CPU mode must not expose any CUDA devices")
    torch.set_num_threads(args.cpu_threads)
    if args.epochs < 1 or args.checkpoint_every < 1:
        raise ValueError("epochs and checkpoint-every must be positive")
    if args.sleep_before:
        time.sleep(args.sleep_before)

    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    if summary_path.is_file():
        print(f"RESUME_SKIP {summary_path}")
        return
    for temporary in output.glob("*.tmp"):
        temporary.unlink()

    prep = (
        args.prep_root / f"seed_{args.seed}"
        if args.prep_root is not None
        else ROOT / f"data/processed/{args.dataset}/seed_{args.seed}"
    )
    frame = training_frame(prep, args.variant)
    fit = frame.loc[frame["split"].eq("train")].reset_index(drop=True)
    validation = frame.loc[frame["split"].eq("val")].drop_duplicates("row_index").reset_index(drop=True)
    validation_stress_path = prep / "validation_stress.csv"
    if validation_stress_path.is_file():
        stress = pd.read_csv(validation_stress_path)
    else:
        if "cliff_mol" in validation:
            cliff_by_index = validation.set_index("row_index")["cliff_mol"].to_dict()
        else:
            source = pd.read_csv(
                ROOT / f"data/sources/moleculeace/{args.dataset}.csv.gz",
                usecols=["cliff_mol"],
            )
            cliff_by_index = source["cliff_mol"].to_dict()
        stress_rows = []
        for row in validation.itertuples(index=False):
            for form_index, value in enumerate(forms(str(row.SMILES), 8)):
                stress_rows.append({
                    "SMILES": value, "row_index": int(row.row_index),
                    "form_index": form_index, "y": float(row.y),
                    "cliff_mol": bool(cliff_by_index[int(row.row_index)]),
                })
        stress = pd.DataFrame(stress_rows)
    expected_index = validation["row_index"].to_numpy(int)
    grouped_index = stress.groupby("row_index", sort=False)["row_index"].first().to_numpy(int)
    if not np.array_equal(expected_index, grouped_index):
        raise RuntimeError("validation stress row order mismatch")

    config_path = (
        ROOT / "configs/acanet" / f"{args.config_dataset or args.dataset}.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    loss, training = config["loss"], config["training"]
    model = ACANet(
        epochs=args.epochs,
        batch_size=int(training["batch_size"]),
        lr=float(training["lr"]),
        alpha=float(loss["alpha"]),
        cliff_lower=float(loss["cliff_lower"]),
        cliff_upper=float(loss["cliff_upper"]),
        squared=bool(loss["squared"]),
        p=float(loss["p"]),
        gpuid=0,
        work_dir=str(output),
        pre_transform=InvariantACANetFeatures() if args.variant in {"invariant_aug", "invariant"} else Gen39AtomFeatures(),
    )
    # ACANet initializes with its fixed seed. Reset here so declared seeds also govern
    # parameter initialization and minibatch order in this new controlled experiment.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_dataset = model._Xy_to_dataset(fit["SMILES"].astype(str).tolist(), fit["y"].to_numpy(float))
    validation_dataset = model._Xy_to_dataset(
        validation["SMILES"].astype(str).tolist(), validation["y"].to_numpy(float)
    )
    train_loader = DataLoader(train_dataset, batch_size=model.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=model.batch_size)
    network, optimizer, aca_loss, _ = model._setup(
        train_dataset, model.alpha, model.cliff_lower, model.cliff_upper
    )

    last_path = output / "last_checkpoint.pt"
    start_epoch = 1
    history: list[dict[str, float | int]] = []
    best_validation_rmse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    if last_path.is_file():
        checkpoint = torch.load(last_path, map_location=model.device, weights_only=False)
        identity = (checkpoint["dataset"], int(checkpoint["seed"]), checkpoint["variant"])
        if identity != (args.dataset, args.seed, args.variant):
            raise RuntimeError(f"checkpoint identity mismatch: {identity}")
        network.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = list(checkpoint["history"])
        best_validation_rmse = float(checkpoint["best_validation_rmse"])
        best_epoch = int(checkpoint["best_epoch"])
        best_state = checkpoint["best_model_state_dict"]
        start_epoch = int(checkpoint["epoch"]) + 1
        restore_rng(checkpoint["rng_state"])
        print(f"RESUME_FROM_EPOCH {start_epoch}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train(train_loader, network, optimizer, aca_loss, model.device)
        validation_rmse = test(validation_loader, network, model.device)
        history.append({"epoch": epoch, "train_loss": float(train_loss), "validation_rmse": float(validation_rmse)})
        if validation_rmse < best_validation_rmse:
            best_validation_rmse = float(validation_rmse)
            best_epoch = epoch
            best_state = copy.deepcopy(network.state_dict())
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs or epoch == args.fail_after_epoch:
            atomic_torch(
                {
                    "dataset": args.dataset, "seed": args.seed, "variant": args.variant,
                    "epoch": epoch, "model_state_dict": network.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(), "history": history,
                    "best_validation_rmse": best_validation_rmse, "best_epoch": best_epoch,
                    "best_model_state_dict": best_state, "rng_state": capture_rng(),
                },
                last_path,
            )
        print(
            f"epoch={epoch} train_loss={train_loss:.6f} validation_rmse={validation_rmse:.6f}",
            flush=True,
        )
        if args.fail_after_epoch is not None and epoch == args.fail_after_epoch:
            raise RuntimeError("injected failure after atomic epoch checkpoint")

    if best_state is None:
        raise RuntimeError("no best model state")
    network.load_state_dict(best_state, strict=True)
    network.eval()
    model.model, model.optimizer, model.aca_loss = network, optimizer, aca_loss
    predictions = model.predict(stress["SMILES"].astype(str).tolist())
    if len(predictions) != len(stress) or not np.isfinite(predictions).all():
        raise RuntimeError("invalid validation predictions")
    pred_frame = stress[["row_index", "form_index", "y", "cliff_mol"]].copy()
    pred_frame["prediction"] = predictions
    prediction_path = output / "validation_form_predictions.csv"
    prediction_tmp = prediction_path.with_suffix(".csv.tmp")
    pred_frame.to_csv(prediction_tmp, index=False, lineterminator="\n")
    os.replace(prediction_tmp, prediction_path)

    checkpoint_path = output / "best_model.pt"
    atomic_torch(
        {
            "model_state_dict": best_state,
            "dataset": args.dataset, "seed": args.seed, "variant": args.variant,
            "epochs": args.epochs, "best_epoch": best_epoch,
            "source_config": str(config_path.relative_to(ROOT)),
        },
        checkpoint_path,
    )
    history_frame = pd.DataFrame(history)
    history_tmp = (output / "history.csv.tmp")
    history_frame.to_csv(history_tmp, index=False, lineterminator="\n")
    os.replace(history_tmp, output / "history.csv")

    grouped = pred_frame.groupby("row_index", sort=False)
    truth = grouped["y"].first().to_numpy(float)
    cliff = grouped["cliff_mol"].first().to_numpy(bool)
    tta = grouped["prediction"].mean().to_numpy(float)
    canonical = pred_frame.loc[pred_frame["form_index"].eq(0), "prediction"].to_numpy(float)
    payload = {
        "dataset": args.dataset, "seed": args.seed, "variant": args.variant,
        "epochs": args.epochs, "best_epoch": best_epoch,
        "best_validation_rmse_during_training": best_validation_rmse,
        "train_rows": int(len(fit)), "unique_train_molecules": int(fit["row_index"].nunique()),
        "batch_size": int(model.batch_size),
        "gradient_updates": int(math.ceil(len(fit) / model.batch_size) * args.epochs),
        "RMSE_canonical": float(mean_squared_error(truth, canonical) ** 0.5),
        "RMSE_TTA": float(mean_squared_error(truth, tta) ** 0.5),
        "RMSE_cliff_canonical": float(mean_squared_error(truth[cliff], canonical[cliff]) ** 0.5),
        "RMSE_cliff_TTA": float(mean_squared_error(truth[cliff], tta[cliff]) ** 0.5),
        "parameter_count": int(model.count_parameters()),
        "resume_capability": "atomic epoch checkpoint including optimizer and RNG states",
    }
    atomic_json(payload, summary_path)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
