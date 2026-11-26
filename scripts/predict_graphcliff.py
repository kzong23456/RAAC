#!/usr/bin/env python3
"""Resumable form-stress prediction for controlled GraphCliff checkpoints."""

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
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/GraphCliff"))
from dataset import collate_graphs  # noqa: E402
from dataset_utils import smiles_to_graph  # noqa: E402
from model import GraphCliffRegressor  # noqa: E402


class StressDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        labels = frame.y if "y" in frame else np.zeros(len(frame), dtype=float)
        self.samples = [smiles_to_graph(str(s), float(y)) for s, y in zip(frame.SMILES, labels)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prep-root", type=Path)
    parser.add_argument("--stress-file", type=Path)
    parser.add_argument("--expected-visible-gpu", default="")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--fail-after-batches", type=int)
    parser.add_argument("--sleep-before", type=float, default=0)
    args = parser.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if args.device == "cuda":
        if not visible or visible != args.expected_visible_gpu or torch.cuda.device_count() != 1:
            raise RuntimeError(f"unsafe GPU mask: {visible!r}, count={torch.cuda.device_count()}")
        device = torch.device("cuda:0")
    else:
        if visible not in {"", "-1"} or torch.cuda.device_count() != 0:
            raise RuntimeError(f"CPU run can see a GPU: mask={visible!r}, count={torch.cuda.device_count()}")
        torch.set_num_threads(args.cpu_threads)
        device = torch.device("cpu")
    if args.sleep_before:
        time.sleep(args.sleep_before)
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    if summary_path.is_file():
        print(f"RESUME_SKIP {summary_path}")
        return

    prep = (args.prep_root / f"seed_{args.seed}" if args.prep_root else ROOT / f"data/processed/{args.dataset}/seed_{args.seed}")
    stress = pd.read_csv(args.stress_file if args.stress_file else prep / "test_stress.csv")
    checkpoint_dir = args.checkpoint_dir if args.checkpoint_dir.is_absolute() else ROOT / args.checkpoint_dir
    checkpoint = torch.load(checkpoint_dir / "best_model.pt", map_location=device, weights_only=False)
    architecture = checkpoint["architecture"]
    model = GraphCliffRegressor(**architecture).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    dataset = StressDataset(stress)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_graphs)

    partial_path = output / "prediction_partial.pt"
    predictions = []
    start_batch = 0
    if partial_path.is_file():
        partial = torch.load(partial_path, map_location="cpu", weights_only=False)
        predictions = list(partial["predictions"])
        start_batch = int(partial["next_batch"])
        print(f"RESUME_FROM_BATCH {start_batch}", flush=True)
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if batch_index < start_batch:
                continue
            output_tensor = model(
                x_f=batch["x"].to(device), edge_index=batch["edge_index"].to(device),
                edge_attr=batch["edge_attr"].to(device), batch=batch["batch"].to(device),
            )
            predictions.extend(output_tensor.detach().cpu().view(-1).numpy().tolist())
            temporary = partial_path.with_suffix(".pt.tmp")
            torch.save({"predictions": predictions, "next_batch": batch_index + 1}, temporary)
            os.replace(temporary, partial_path)
            if args.fail_after_batches == batch_index + 1:
                raise RuntimeError("injected failure after atomic prediction batch")
    if len(predictions) != len(stress) or not np.isfinite(predictions).all():
        raise RuntimeError(f"prediction length/finite failure: {len(predictions)} vs {len(stress)}")
    result_columns = ["row_index", "form_index"]
    result_columns += [column for column in ["y", "cliff_mol"] if column in stress]
    result = stress[result_columns].copy()
    result["prediction"] = predictions
    result.to_csv(output / "form_predictions.csv", index=False)
    payload = {
        "dataset": args.dataset, "seed": args.seed, "method": "GraphCliff_controlled_multiseed",
        "molecules": int(result.row_index.nunique()), "forms": len(result),
        "labels_available": "y" in result, "official_labels_read_during_prediction": False,
    }
    if "y" in result and "cliff_mol" in result:
        grouped = result.groupby("row_index", sort=False)
        truth = grouped.y.first().to_numpy(float)
        cliff = grouped.cliff_mol.first().to_numpy(bool)
        tta = grouped.prediction.mean().to_numpy(float)
        canonical = result.loc[result.form_index.eq(0), "prediction"].to_numpy(float)
        with_error = result.assign(abs_error=(result.prediction - result.y).abs())
        worst_indices = with_error.groupby("row_index", sort=False).abs_error.idxmax()
        worst = result.loc[worst_indices, "prediction"].to_numpy(float)
        payload.update({
            "RMSE_canonical": float(mean_squared_error(truth, canonical) ** 0.5),
            "RMSE_TTA": float(mean_squared_error(truth, tta) ** 0.5),
            "RMSE_worst_form": float(mean_squared_error(truth, worst) ** 0.5),
            "RMSE_cliff_canonical": float(mean_squared_error(truth[cliff], canonical[cliff]) ** 0.5),
            "RMSE_cliff_TTA": float(mean_squared_error(truth[cliff], tta[cliff]) ** 0.5),
            "RMSE_cliff_worst_form": float(mean_squared_error(truth[cliff], worst[cliff]) ** 0.5),
            "orbit_SD": float(grouped.prediction.std(ddof=0).fillna(0).mean()),
        })
    atomic_json(payload, summary_path)
    partial_path.unlink(missing_ok=True)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
