"""Aggregate registered seed-battery and trusted-reference replication artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    from nchi_seed_report import hierarchical_ci, per_clip_difference
except ModuleNotFoundError:
    from scripts.nchi_seed_report import hierarchical_ci, per_clip_difference


ROOT = Path(__file__).resolve().parent.parent
AAAI = ROOT / "results" / "aaai27"
PIPES = ("mulaw", "lowpass4k", "alias8k")
DATASETS = ("us8k", "fsd50k", "gtzan")


def bootstrap_difference(a: np.ndarray, b: np.ndarray, n_boot=5000, seed=0):
    if len(a) != len(b):
        raise ValueError("paired vectors have different lengths")
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n_boot, len(d)))
    draws = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def repair_vector(path: Path, signal: str, k=20):
    z = np.load(path)
    snrs = (0.0, 6.0, 10.0)
    base = np.stack([z[f"{snr}|base|0"] for snr in snrs]).astype(float)
    repaired = np.stack([z[f"{snr}|{signal}|{k}"] for snr in snrs]).astype(float)
    return (repaired - base).mean(0) * 100.0


def validate_pairing(a_path: Path, b_path: Path, a_meta_path: Path, b_meta_path: Path) -> dict:
    """Require identical observations and protocol before paired subtraction."""
    with np.load(a_path) as a, np.load(b_path) as b:
        checks = {
            "targets_equal": bool(np.array_equal(a["ys"], b["ys"])),
        }
        for snr in (0.0, 6.0, 10.0):
            checks[f"base_equal_snr_{snr:g}"] = bool(
                np.array_equal(a[f"{snr}|base|0"], b[f"{snr}|base|0"])
            )

    a_meta = json.loads(a_meta_path.read_text())
    b_meta = json.loads(b_meta_path.read_text())
    fields = (
        "dataset", "arch", "backbone", "pipeline_corrupt", "corrupt_scope",
        "cal_noise", "test_noise", "seeds", "calibration_clip_ids", "test_clip_ids",
        "n_test", "prompt_template", "classification_score", "rank_r", "top_ks", "snrs",
    )
    for field in fields:
        checks[f"metadata_{field}_equal"] = a_meta.get(field) == b_meta.get(field)

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"paired artifacts do not share identical observations/protocol: {failed}")
    def display_path(path: Path) -> str:
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)

    return {
        "status": "passed",
        "checks": checks,
        "artifacts": {
            "arm_a_npz": display_path(a_path),
            "arm_b_npz": display_path(b_path),
            "arm_a_metadata": display_path(a_meta_path),
            "arm_b_metadata": display_path(b_meta_path),
        },
    }


def seed_cell_clip_ci(seed_cells, n_boot=5000, seed=0):
    """Resample seeds, retain fixed cells, then resample clips per seed-cell."""
    if len(seed_cells) < 2:
        raise ValueError("seed-cell-clip inference requires at least two complete seeds")
    cell_keys = tuple(seed_cells[0])
    if not cell_keys:
        raise ValueError("seed blocks must contain at least one cell")
    if any(tuple(block) != cell_keys for block in seed_cells[1:]):
        raise ValueError("every seed must contain the same fixed cells in the same order")
    for block in seed_cells:
        for key in cell_keys:
            row = np.asarray(block[key])
            if row.ndim != 1 or len(row) == 0:
                raise ValueError(f"invalid clip vector for cell {key}")

    point = float(np.mean([[np.asarray(block[key]).mean() for key in cell_keys]
                           for block in seed_cells]))
    rng = np.random.RandomState(seed)
    draws = np.empty(n_boot, dtype=float)
    for iteration in range(n_boot):
        selected = rng.randint(0, len(seed_cells), size=len(seed_cells))
        seed_means = []
        for seed_index in selected:
            block = seed_cells[seed_index]
            cell_means = []
            for key in cell_keys:
                row = np.asarray(block[key], dtype=float)
                clips = rng.randint(0, len(row), size=len(row))
                cell_means.append(row[clips].mean())
            seed_means.append(np.mean(cell_means))
        draws[iteration] = np.mean(seed_means)
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def seed_report() -> dict:
    root = AAAI / "seed_battery"
    cells = {}
    seed_blocks = [dict() for _ in (0, 1, 2)]
    cell_order = [f"{pipeline}|{dataset}" for pipeline in PIPES for dataset in DATASETS]
    for pipeline in PIPES:
        for dataset in DATASETS:
            key = f"{pipeline}|{dataset}"
            paths = [root / f"seed{seed}" / "evaluations" / f"glap_{pipeline}_{dataset}.npz"
                     for seed in (0, 1, 2)]
            rows = [per_clip_difference(path, 20, 10.0) for path in paths]
            mean, lo, hi = hierarchical_ci(rows, 5000, 0)
            cells[key] = {
                "files": [str(path.relative_to(ROOT)) for path in paths],
                "per_seed": [float(row.mean()) for row in rows],
                "mean": mean, "ci_lower": lo, "ci_upper": hi,
            }
            for seed_index, row in enumerate(rows):
                seed_blocks[seed_index][key] = row
    mean, lo, hi = seed_cell_clip_ci(seed_blocks, 5000, 0)
    output = {
        "estimand": "text-score minus unimodal repair difference in accuracy points",
        "cell_bootstrap": "seed-then-clip hierarchical percentile bootstrap",
        "aggregate_bootstrap": "resample 3 complete seeds; retain all 9 fixed cells; resample clips within each seed-cell; average cells equally within seed, then seeds",
        "n_boot": 5000, "bootstrap_seed": 0, "n_top_level_seeds": 3,
        "fixed_cell_order": cell_order, "cells": cells,
        "all_registered_seed_cells": {"mean": mean, "ci_lower": lo, "ci_upper": hi,
                                      "note": "equal-weight fixed-design summary over nine cells; only three top-level seeds"},
    }
    path = root / "seed_battery_report.json"
    path.write_text(json.dumps(output, indent=2))
    return output


def ranking_stats(text_path: Path, unimodal_path: Path):
    text = pd.read_csv(text_path).set_index(["layer", "head"])["mean_delta"]
    uni = pd.read_csv(unimodal_path).set_index(["layer", "head"])["mean_delta"]
    common = text.index.intersection(uni.index)
    rho = float(spearmanr(text.loc[common], uni.loc[common]).statistic)
    top_text = set(text.nlargest(20).index); top_uni = set(uni.nlargest(20).index)
    return rho, len(top_text & top_uni) / len(top_text | top_uni)


def trusted_report() -> dict:
    trusted = AAAI / "trusted_reference"
    primary = ROOT / "results" / "nchi"
    paired = trusted / "paired"
    specs = {
        "mulaw|us8k": {
            "text": primary / "margin_glap_pc-mulaw_esc50.csv",
            "corrupted_rank": primary / "full_glap_pc-mulaw_esc50.csv",
            "trusted_rank": trusted / "rankings" / "unimodal_glap_mulaw_trusted.csv",
            "corrupted_eval": paired / "glap_mulaw_us8k_corrupted.npz",
            "trusted_eval": paired / "glap_mulaw_us8k_trusted.npz",
            "corrupted_meta": paired / "glap_mulaw_us8k_corrupted.metadata.json",
            "trusted_meta": paired / "glap_mulaw_us8k_trusted.metadata.json",
        },
        "alias8k|us8k": {
            "text": primary / "margin_glap_pc-alias8k_esc50.csv",
            "corrupted_rank": primary / "full_glap_pc-alias8k_esc50.csv",
            "trusted_rank": trusted / "rankings" / "unimodal_glap_alias8k_trusted.csv",
            "corrupted_eval": paired / "glap_alias8k_us8k_corrupted.npz",
            "trusted_eval": trusted / "evaluations" / "glap_alias8k_us8k_trusted.npz",
            "corrupted_meta": paired / "glap_alias8k_us8k_corrupted.metadata.json",
            "trusted_meta": trusted / "evaluations" / "glap_alias8k_us8k_trusted.metadata.json",
        },
        "mulaw|fsd50k": {
            "text": primary / "margin_glap_pc-mulaw_esc50.csv",
            "corrupted_rank": primary / "full_glap_pc-mulaw_esc50.csv",
            "trusted_rank": trusted / "rankings" / "unimodal_glap_mulaw_trusted.csv",
            "corrupted_eval": paired / "glap_mulaw_fsd50k_corrupted.npz",
            "trusted_eval": trusted / "evaluations" / "glap_mulaw_fsd50k_trusted.npz",
            "corrupted_meta": paired / "glap_mulaw_fsd50k_corrupted.metadata.json",
            "trusted_meta": trusted / "evaluations" / "glap_mulaw_fsd50k_trusted.metadata.json",
        },
    }
    cells = {}
    for key, spec in specs.items():
        pairing = validate_pairing(
            spec["corrupted_eval"], spec["trusted_eval"],
            spec["corrupted_meta"], spec["trusted_meta"],
        )
        rho_corrupt, jac_corrupt = ranking_stats(spec["text"], spec["corrupted_rank"])
        rho_trusted, jac_trusted = ranking_stats(spec["text"], spec["trusted_rank"])
        corrupted = repair_vector(spec["corrupted_eval"], "unimodal-cons")
        trusted_vec = repair_vector(spec["trusted_eval"], "unimodal-cons")
        point, lo, hi = bootstrap_difference(trusted_vec, corrupted)
        cells[key] = {
            "pairing_validation": pairing,
            "ranking": {"corrupted_reference": {"spearman": rho_corrupt, "top20_jaccard": jac_corrupt},
                        "trusted_reference": {"spearman": rho_trusted, "top20_jaccard": jac_trusted}},
            "repair_accuracy_points": {"corrupted_reference": float(corrupted.mean()),
                                       "trusted_reference": float(trusted_vec.mean()),
                                       "trusted_minus_corrupted": point,
                                       "ci_lower": lo, "ci_upper": hi},
            "artifacts": {name: str(path.relative_to(ROOT)) for name, path in spec.items()},
        }
    output = {
        "n_boot": 5000,
        "inference": "paired clip bootstrap after exact observation and protocol validation",
        "cells": cells,
    }
    (trusted / "trusted_reference_report.json").write_text(json.dumps(output, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", choices=("seed", "trusted", "all"))
    args = parser.parse_args()
    output = {}
    if args.report in ("seed", "all"): output["seed"] = seed_report()
    if args.report in ("trusted", "all"): output["trusted"] = trusted_report()
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
