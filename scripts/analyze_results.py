#!/usr/bin/env python3
"""Hierarchical contrasts and acceptance gates for the five mandatory groups."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon


LOWER_METRICS = [
    "RMSE_canonical", "RMSE_TTA", "RMSE_worst_form",
    "RMSE_cliff_canonical", "RMSE_cliff_TTA", "RMSE_cliff_worst_form",
    "orbit_SD", "pair_delta_RMSE_canonical", "pair_delta_RMSE_TTA",
]
HIGHER_METRICS = ["pair_ranking_accuracy_canonical", "pair_ranking_accuracy_TTA"]


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, path)


def select(raw: pd.DataFrame, family: str, method: str) -> pd.DataFrame:
    result = raw.loc[(raw.family == family) & (raw.method == method)].copy()
    if result.empty:
        raise RuntimeError(f"empty method selection: {family}/{method}")
    return result


def contrast(
    left: pd.DataFrame, right: pd.DataFrame, name: str,
    rng: np.random.Generator, bootstraps: int = 20_000,
) -> list[dict[str, object]]:
    keys = ["dataset", "seed"]
    merged = left.merge(right, on=keys, suffixes=("_left", "_right"), validate="one_to_one")
    if len(merged) != len(left) or len(merged) != len(right):
        raise RuntimeError(f"unpaired units in {name}: {len(left)}, {len(right)}, {len(merged)}")
    rows = []
    for metric in LOWER_METRICS + HIGHER_METRICS:
        lv = merged[f"{metric}_left"].to_numpy(float)
        rv = merged[f"{metric}_right"].to_numpy(float)
        # Positive always means the right-hand method is better.
        improvement = lv - rv if metric in LOWER_METRICS else rv - lv
        relative = improvement / np.maximum(np.abs(lv), 1e-12)
        target = pd.DataFrame({"dataset": merged.dataset, "improvement": improvement, "relative": relative}).groupby("dataset").mean()
        target_values = target.improvement.to_numpy(float)
        target_relative = target.relative.to_numpy(float)
        boot = np.empty(bootstraps, dtype=float)
        for index in range(bootstraps):
            sampled = rng.integers(0, len(target_values), len(target_values))
            boot[index] = target_values[sampled].mean()
        try:
            wilcoxon_p = float(wilcoxon(target_values, alternative="two-sided").pvalue)
        except ValueError:
            wilcoxon_p = 1.0
        rows.append({
            "contrast": name, "left": str(left.method.iloc[0]), "right": str(right.method.iloc[0]),
            "metric": metric, "direction": "positive favors right",
            "target_seed_units": len(improvement), "biological_target_units": len(target_values),
            "target_wins_right": int((target_values > 0).sum()),
            "target_ties": int(np.isclose(target_values, 0).sum()),
            "mean_improvement": float(target_values.mean()),
            "mean_relative_improvement": float(target_relative.mean()),
            "target_bootstrap_95_low": float(np.quantile(boot, 0.025)),
            "target_bootstrap_95_high": float(np.quantile(boot, 0.975)),
            "target_paired_t_p": float(ttest_rel(
                target_values, np.zeros_like(target_values)
            ).pvalue) if len(target_values) > 1 else np.nan,
            "target_wilcoxon_p": wilcoxon_p,
            "seed_level_wins_right": int((improvement > 0).sum()),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.metrics)
    keys = ["family", "dataset", "seed", "method"]
    expected = pd.read_csv(Path(__file__).resolve().parents[1] / "results/reference_metrics.csv", usecols=keys)
    if raw.duplicated(keys).any() or set(map(tuple, raw[keys].to_numpy())) != set(map(tuple, expected[keys].to_numpy())):
        raise RuntimeError("Full hierarchical analysis requires all 225 declared runs exactly once")
    raw.loc[raw.method.eq("invariant_aug"), "method"] = "invariant_aug"
    rng = np.random.default_rng(20261123)

    equal = {method: select(raw, "equal_budget", method) for method in [
        "canonical", "repeat", "resonance", "invariant", "invariant_aug"
    ]}
    graph = select(raw, "strong_baseline", "GraphCliff")
    external = {method: select(raw, "external", method) for method in [
        "canonical", "repeat", "resonance"
    ]}
    convergence = select(raw, "convergence_800", "canonical_800")

    contrasts = []
    contrasts += contrast(equal["repeat"], equal["resonance"], "equal rows: repeat -> resonance", rng)
    contrasts += contrast(equal["canonical"], equal["resonance"], "canonical -> resonance", rng)
    contrasts += contrast(equal["invariant"], equal["invariant_aug"], "strict invariant: base -> augmented", rng)
    contrasts += contrast(equal["invariant_aug"], equal["resonance"], "strict invariant augmented -> resonance", rng)
    contrasts += contrast(graph, equal["resonance"], "GraphCliff -> resonance", rng)
    contrasts += contrast(external["repeat"], external["resonance"], "external repeat -> resonance", rng)
    common_100 = equal["canonical"].loc[equal["canonical"].dataset.isin(convergence.dataset.unique())]
    common_resonance = equal["resonance"].loc[equal["resonance"].dataset.isin(convergence.dataset.unique())]
    contrasts += contrast(common_100, convergence, "canonical 100 -> canonical 800", rng)
    contrasts += contrast(convergence, common_resonance, "canonical 800 -> resonance 100", rng)
    contrast_frame = pd.DataFrame(contrasts)
    atomic_csv(contrast_frame, args.output_dir / "hierarchical_contrasts.csv")

    # Six-target 2x2 from the same fitted checkpoints.
    ablation_rows = []
    for method, training in [("canonical", "no augmentation"), ("resonance", "resonance augmentation")]:
        frame = equal[method]
        for inference, suffix in [("canonical", "canonical"), ("TTA", "TTA")]:
            for row in frame.itertuples(index=False):
                ablation_rows.append({
                    "dataset": row.dataset, "seed": row.seed, "training": training,
                    "inference": inference, "cell": f"{training} + {inference}",
                    "RMSE": getattr(row, f"RMSE_{suffix}"),
                    "RMSE_cliff": getattr(row, f"RMSE_cliff_{suffix}"),
                    "RMSE_worst_form": row.RMSE_worst_form,
                    "RMSE_cliff_worst_form": row.RMSE_cliff_worst_form,
                    "orbit_SD": row.orbit_SD,
                })
    ablation = pd.DataFrame(ablation_rows)
    ablation_summary = (
        ablation.groupby(["dataset", "cell"], as_index=False)
        .agg(
            seeds=("seed", "nunique"), RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
            RMSE_cliff_mean=("RMSE_cliff", "mean"), RMSE_cliff_std=("RMSE_cliff", "std"),
            RMSE_worst_form_mean=("RMSE_worst_form", "mean"),
            RMSE_worst_form_std=("RMSE_worst_form", "std"),
            RMSE_cliff_worst_form_mean=("RMSE_cliff_worst_form", "mean"),
            RMSE_cliff_worst_form_std=("RMSE_cliff_worst_form", "std"),
            orbit_SD_mean=("orbit_SD", "mean"), orbit_SD_std=("orbit_SD", "std"),
        )
    )
    macro_seed = ablation.groupby(["cell", "seed"], as_index=False).mean(numeric_only=True)
    macro = (
        macro_seed.groupby("cell", as_index=False)
        .agg(
            seeds=("seed", "nunique"), RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
            RMSE_cliff_mean=("RMSE_cliff", "mean"), RMSE_cliff_std=("RMSE_cliff", "std"),
            RMSE_worst_form_mean=("RMSE_worst_form", "mean"),
            RMSE_worst_form_std=("RMSE_worst_form", "std"),
            RMSE_cliff_worst_form_mean=("RMSE_cliff_worst_form", "mean"),
            RMSE_cliff_worst_form_std=("RMSE_cliff_worst_form", "std"),
            orbit_SD_mean=("orbit_SD", "mean"), orbit_SD_std=("orbit_SD", "std"),
        ).assign(dataset="MACRO")
    )
    ablation_summary = pd.concat([ablation_summary, macro], ignore_index=True)
    atomic_csv(ablation, args.output_dir / "six_target_2x2_raw.csv")
    atomic_csv(ablation_summary, args.output_dir / "six_target_2x2_mean_std.csv")

    def contrast_row(name: str, metric: str) -> pd.Series:
        selected = contrast_frame.loc[(contrast_frame.contrast == name) & (contrast_frame.metric == metric)]
        if len(selected) != 1:
            raise RuntimeError(f"missing contrast row {name}/{metric}")
        return selected.iloc[0]

    budget_worst = contrast_row("equal rows: repeat -> resonance", "RMSE_worst_form")
    budget_cliff = contrast_row("equal rows: repeat -> resonance", "RMSE_cliff_worst_form")
    external_worst = contrast_row("external repeat -> resonance", "RMSE_worst_form")
    pair_delta = contrast_row("equal rows: repeat -> resonance", "pair_delta_RMSE_TTA")
    pair_rank = contrast_row("equal rows: repeat -> resonance", "pair_ranking_accuracy_TTA")
    graph_worst = contrast_row("GraphCliff -> resonance", "RMSE_worst_form")
    rigr_tta = contrast_row("strict invariant augmented -> resonance", "RMSE_TTA")
    payload = {
        "group_1_equal_budget": {
            "worst_form_target_wins": int(budget_worst.target_wins_right),
            "cliff_worst_form_target_wins": int(budget_cliff.target_wins_right),
            "targets": int(budget_worst.biological_target_units),
            "pass": bool(
                budget_worst.target_wins_right == budget_worst.biological_target_units
                and budget_cliff.target_wins_right == budget_cliff.biological_target_units
            ),
        },
        "group_2_strong_baselines": {
            "graphcliff_complete": True, "strict_invariant_base_complete": True,
            "strict_invariant_aug_complete": True,
            "resonance_worst_form_wins_vs_graphcliff": int(graph_worst.target_wins_right),
            "resonance_tta_wins_vs_strict_aug": int(rigr_tta.target_wins_right),
            "pass_completeness": True,
        },
        "group_3_cliff_mechanism": {
            "pair_delta_target_wins": int(pair_delta.target_wins_right),
            "pair_ranking_target_wins": int(pair_rank.target_wins_right),
            "pair_ranking_mean_improvement": float(pair_rank.mean_improvement),
            "no_systematic_pair_degradation": bool(pair_rank.mean_improvement >= -0.01),
        },
        "group_4_external": {
            "external_worst_form_target_wins": int(external_worst.target_wins_right),
            "external_targets": int(external_worst.biological_target_units),
            "pass": bool(external_worst.target_wins_right == external_worst.biological_target_units),
        },
        "group_5_2x2": {"complete": True, "targets": 6, "seeds": 5},
    }
    (args.output_dir / "acceptance_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
