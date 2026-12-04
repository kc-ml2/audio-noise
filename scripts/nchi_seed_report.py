"""Hierarchical seed-then-clip inference for repeated NCHI cells."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def per_clip_difference(path, k, snr_max):
    z = np.load(path)
    snrs = sorted({float(key.split("|")[0]) for key in z.files
                   if key != "ys" and float(key.split("|")[0]) <= snr_max})
    margin = np.stack([z[f"{snr}|xmodal-margin|{k}"] for snr in snrs]).astype(float)
    unimodal = np.stack([z[f"{snr}|unimodal-cons|{k}"] for snr in snrs]).astype(float)
    return (margin - unimodal).mean(axis=0) * 100.0


def hierarchical_ci(seed_rows, n_boot=5000, seed=0):
    """Resample complete calibration/noise seeds, then clips within each seed."""
    if len(seed_rows) < 2:
        raise ValueError("hierarchical seed inference requires at least two complete seeds")
    rng = np.random.RandomState(seed)
    point = float(np.mean([row.mean() for row in seed_rows]))
    values = np.empty(n_boot, dtype=float)
    for iteration in range(n_boot):
        chosen = rng.randint(0, len(seed_rows), size=len(seed_rows))
        seed_means = []
        for index in chosen:
            row = seed_rows[index]
            clips = rng.randint(0, len(row), size=len(row))
            seed_means.append(row[clips].mean())
        values[iteration] = np.mean(seed_means)
    return point, float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", nargs="+", help="one per-clip NPZ per complete calibration/noise seed")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--snr_max", type=float, default=10.0)
    parser.add_argument("--n_boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

    rows = [per_clip_difference(path, args.k, args.snr_max) for path in args.npz]
    point, lower, upper = hierarchical_ci(rows, args.n_boot, args.seed)
    output = {
        "estimand": "mean paired margin-minus-unimodal repair difference (accuracy points)",
        "bootstrap": "resample complete calibration/noise seeds, then evaluation clips",
        "k": args.k,
        "snr_max": args.snr_max,
        "n_seeds": len(rows),
        "seed_files": args.npz,
        "per_seed": [float(row.mean()) for row in rows],
        "mean": point,
        "ci_lower": lower,
        "ci_upper": upper,
        "n_boot": args.n_boot,
        "bootstrap_seed": args.seed,
    }
    Path(args.out_json).write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
