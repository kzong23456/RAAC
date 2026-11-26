#!/usr/bin/env python3
"""Leakage-free, resumable GraphCliff training on the frozen ACANET splits."""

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
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/GraphCliff"))
from dataset import collate_graphs  # noqa: E402
from dataset_utils import smiles_to_graph  # noqa: E402
from model import GraphCliffRegressor  # noqa: E402


class FrameDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.samples = [
            smiles_to_graph(str(smiles), float(label))
            for smiles, label in zip(frame.SMILES, frame.y)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]


def args_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--prep-root", type=Path)
    parser.add_argument("--expected-visible-gpu", default="")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight-decay", default=1e-5, type=float)
    parser.add_argument("--warmup-epochs", default=10, type=int)
    parser.add_argument("--min-lr", default=1e-6, type=float)
    parser.add_argument("--patience", default=15, type=int)
    parser.add_argument("--min-delta", default=1e-4, type=float)
    parser.add_argument("--checkpoint-every", default=1, type=int)
    parser.add_argument("--fail-after-epoch", type=int)
    parser.add_argument("--sleep-before", default=0.0, type=float)
    return parser.parse_args()


def seed_all(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def atomic_torch(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def learning_rate(epoch: int, args: argparse.Namespace) -> float:
    if epoch <= args.warmup_epochs:
        return args.lr * epoch / args.warmup_epochs
    progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, predictions = [], []
    for batch in loader:
        output = model(
            x_f=batch["x"].to(device), edge_index=batch["edge_index"].to(device),
            edge_attr=batch["edge_attr"].to(device), batch=batch["batch"].to(device),
        )
        labels.extend(batch["y"].view(-1).numpy().tolist())
        predictions.extend(output.detach().cpu().view(-1).numpy().tolist())
    return np.asarray(labels), np.asarray(predictions)


def main() -> None:
    args = args_parser()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if args.device == "cuda":
        if not visible or visible != args.expected_visible_gpu:
            raise RuntimeError(f"GPU mask mismatch: {visible!r} != {args.expected_visible_gpu!r}")
        if torch.cuda.device_count() != 1:
            raise RuntimeError(f"expected one visible CUDA device, got {torch.cuda.device_count()}")
    else:
        if visible not in {"", "-1"} or torch.cuda.device_count() != 0:
            raise RuntimeError(f"CPU run can see a GPU: mask={visible!r}, count={torch.cuda.device_count()}")
        torch.set_num_threads(args.cpu_threads)
    if args.sleep_before:
        time.sleep(args.sleep_before)
    seed_all(args.seed)
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    if summary_path.is_file():
        print(f"RESUME_SKIP {summary_path}")
        return
    for temporary in output.glob("*.tmp"):
        temporary.unlink()

    prep = (args.prep_root / f"seed_{args.seed}" if args.prep_root else ROOT / f"data/processed/{args.dataset}/seed_{args.seed}")
    frame = pd.read_csv(prep / "base_train_val.csv")
    train_frame = frame.loc[frame.split.eq("train")].reset_index(drop=True)
    validation_frame = frame.loc[frame.split.eq("val")].reset_index(drop=True)
    train_dataset, validation_dataset = FrameDataset(train_frame), FrameDataset(validation_frame)
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_graphs,
    )
    sample = train_dataset[0]
    model = GraphCliffRegressor(
        sample.x.size(1), sample.edge_attr.size(1), hidden_size=256,
        num_layers=3, groups=4, mid_K=3, dropout=0,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    best_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    best_state = None
    history = []
    start_epoch = 1
    checkpoint_path = output / "last_checkpoint.pt"
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        identity = (checkpoint["dataset"], int(checkpoint["seed"]))
        if identity != (args.dataset, args.seed):
            raise RuntimeError(f"checkpoint identity mismatch: {identity}")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_loss, best_epoch = float(checkpoint["best_loss"]), int(checkpoint["best_epoch"])
        no_improve = int(checkpoint["no_improve"])
        best_state, history = checkpoint["best_model_state_dict"], list(checkpoint["history"])
        start_epoch = int(checkpoint["epoch"]) + 1
        if "rng_state" not in checkpoint:
            raise RuntimeError("Checkpoint lacks RNG state; use a fresh run folder")
        rng = checkpoint["rng_state"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in rng["cuda"]])
        print(f"RESUME_FROM_EPOCH {start_epoch}", flush=True)

    remaining_epochs = range(start_epoch, args.epochs + 1) if no_improve < args.patience else []
    for epoch in remaining_epochs:
        generator = torch.Generator().manual_seed(args.seed * 100000 + epoch)
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_graphs,
            generator=generator,
        )
        lr = learning_rate(epoch, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(
                x_f=batch["x"].to(device), edge_index=batch["edge_index"].to(device),
                edge_attr=batch["edge_attr"].to(device), batch=batch["batch"].to(device),
            )
            loss = F.mse_loss(prediction, batch["y"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        labels, predictions = evaluate(model, validation_loader, device)
        validation_mse = float(np.mean((predictions - labels) ** 2))
        train_loss = float(np.mean(losses))
        improved = best_loss - validation_mse > args.min_delta
        if improved:
            best_loss, best_epoch, no_improve = validation_mse, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            no_improve += 1
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "validation_mse": validation_mse, "lr": lr,
        })
        if epoch % args.checkpoint_every == 0 or epoch == args.fail_after_epoch:
            atomic_torch({
                "dataset": args.dataset, "seed": args.seed, "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_loss": best_loss, "best_epoch": best_epoch, "no_improve": no_improve,
                "best_model_state_dict": best_state, "history": history,
                "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                              "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
            }, checkpoint_path)
        print(
            f"epoch={epoch} train_loss={train_loss:.6f} validation_mse={validation_mse:.6f} lr={lr:.3g}",
            flush=True,
        )
        if args.fail_after_epoch == epoch:
            raise RuntimeError("injected failure after atomic epoch checkpoint")
        if no_improve >= args.patience:
            print(f"EARLY_STOP epoch={epoch}", flush=True)
            break

    if best_state is None:
        raise RuntimeError("no best checkpoint")
    best_path = output / "best_model.pt"
    atomic_torch({
        "dataset": args.dataset, "seed": args.seed, "model_state_dict": best_state,
        "best_epoch": best_epoch, "architecture": {
            "hidden_size": 256, "num_layers": 3, "groups": 4, "mid_K": 3, "dropout": 0,
            "atom_in_dim": sample.x.size(1), "edge_dim": sample.edge_attr.size(1),
        },
    }, best_path)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    payload = {
        "dataset": args.dataset, "seed": args.seed, "epochs_requested": args.epochs,
        "epochs_completed": int(history[-1]["epoch"]), "best_epoch": best_epoch,
        "best_validation_rmse": float(math.sqrt(best_loss)),
        "train_molecules": len(train_dataset), "validation_molecules": len(validation_dataset),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "split_source": str((prep / "base_train_val.csv").relative_to(ROOT)) if (prep / "base_train_val.csv").is_relative_to(ROOT) else "supplied prepared inputs",
        "resume_capability": "atomic epoch checkpoint with optimizer and deterministic epoch shuffles",
        "device": args.device,
    }
    atomic_json(payload, summary_path)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
