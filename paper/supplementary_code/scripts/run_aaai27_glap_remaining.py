"""Orchestrate registered GLAP seed and trusted-reference experiments."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
AAAI = ROOT / "results" / "aaai27"
SEED_ROOT = AAAI / "seed_battery"
TRUSTED_ROOT = AAAI / "trusted_reference"
PIPELINES = ("mulaw", "lowpass4k", "alias8k")
DATASETS = ("us8k", "fsd50k", "gtzan")
EXPECTED_N = {"us8k": 8732, "fsd50k": 10231, "gtzan": 999}


def run(cmd: list[str], log: Path, gpu: int) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4")
    with log.open("w") as handle:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle,
                       stderr=subprocess.STDOUT, check=True)


def ranking_paths(seed: int, pipeline: str) -> tuple[Path, Path, Path]:
    root = SEED_ROOT / f"seed{seed}" / "rankings"
    return (root / f"text_glap_{pipeline}.csv",
            root / f"unimodal_glap_{pipeline}.csv",
            SEED_ROOT / f"seed{seed}" / "ranking_calibration_ids.json")


def probe(seed: int, pipeline: str, signal: str, gpu: int) -> None:
    text, unimodal, ids = ranking_paths(seed, pipeline)
    out = text if signal == "text" else unimodal
    out.parent.mkdir(parents=True, exist_ok=True)
    if not ids.exists():
        ids.write_text(json.dumps([]))
        ids.unlink()
    cmd = [PYTHON, "scripts/nchi_glap.py", "--mode", "probe", "--objective",
           "margin" if signal == "text" else "audio", "--score_kind", "true_class_logprob",
           "--pipeline_corrupt", pipeline, "--n_per_class", "5", "--seed", str(seed),
           "--out_csv", str(out)]
    if ids.exists():
        cmd += ["--cal_clip_ids", str(ids)]
    else:
        cmd += ["--save_cal_clip_ids", str(ids)]
    run(cmd, SEED_ROOT / "logs" / f"probe_seed{seed}_{pipeline}_{signal}.log", gpu)
    frame = pd.read_csv(out)
    if len(frame) != 144 or set(frame["n"]) != {250}:
        raise RuntimeError(f"invalid ranking {out}: rows={len(frame)}, n={frame['n'].unique()}")
    if len(json.loads(ids.read_text())) != 250:
        raise RuntimeError(f"invalid calibration IDs in {ids}")


def evaluate(seed: int, pipeline: str, dataset: str, gpu: int) -> None:
    text, unimodal, ranking_ids = ranking_paths(seed, pipeline)
    root = SEED_ROOT / f"seed{seed}" / "evaluations"
    root.mkdir(parents=True, exist_ok=True)
    drift_ids = SEED_ROOT / f"seed{seed}" / f"drift_calibration_ids_{pipeline}.json"
    stem = f"glap_{pipeline}_{dataset}"
    cmd = [PYTHON, "scripts/nchi_attrbattery.py", "--arch", "glap", "--backbone", "mispeech/GLAP",
           "--tag", "glap", "--dataset", dataset, "--n_per_class", "100000",
           "--pipeline_corrupt", pipeline, "--signals", "xmodal-margin,unimodal-cons,random",
           "--margin_csv", str(text), "--consistency_csv", str(unimodal),
           "--top_ks", "20", "--snrs", "0", "6", "10", "--cal_clips", "500",
           "--rank_r", "2", "--batch_size", "256", "--seed", str(seed), "--calibration_seed", str(seed),
           "--drift_noise_seed", str(seed), "--noise_seed", str(seed),
           "--test_item_seed", str(seed), "--random_seed", str(seed + 1),
           "--out_csv", str(root / f"{stem}.csv"),
           "--per_clip_npz", str(root / f"{stem}.npz"),
           "--metadata_json", str(root / f"{stem}.metadata.json")]
    if drift_ids.exists():
        cmd += ["--cal_clip_ids", str(drift_ids)]
    else:
        cmd += ["--save_cal_clip_ids", str(drift_ids)]
    run(cmd, SEED_ROOT / "logs" / f"eval_seed{seed}_{pipeline}_{dataset}.log", gpu)
    metadata = json.loads((root / f"{stem}.metadata.json").read_text())
    z = np.load(root / f"{stem}.npz")
    if metadata["n_test"] != EXPECTED_N[dataset] or len(z["ys"]) != EXPECTED_N[dataset]:
        raise RuntimeError(f"wrong full-set count for {stem}: {metadata['n_test']}/{len(z['ys'])}")
    for snr in (0.0, 6.0, 10.0):
        for key in (f"{snr}|base|0", f"{snr}|xmodal-margin|20", f"{snr}|unimodal-cons|20"):
            if key not in z.files:
                raise RuntimeError(f"missing {key} in {stem}")


def trusted_probe(pipeline: str, gpu: int) -> None:
    root = TRUSTED_ROOT / "rankings"
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"unimodal_glap_{pipeline}_trusted.csv"
    ids = TRUSTED_ROOT / "calibration_ids.json"
    cmd = [PYTHON, "scripts/nchi_glap.py", "--mode", "probe", "--objective", "audio",
           "--score_kind", "true_class_logprob", "--pipeline_corrupt", pipeline,
           "--corrupt_reference", "noisy_only", "--n_per_class", "5", "--seed", "0",
           "--out_csv", str(out)]
    cmd += (["--cal_clip_ids", str(ids)] if ids.exists()
            else ["--save_cal_clip_ids", str(ids)])
    run(cmd, TRUSTED_ROOT / "logs" / f"probe_{pipeline}_trusted.log", gpu)
    if len(pd.read_csv(out)) != 144:
        raise RuntimeError(f"invalid trusted ranking {out}")


def trusted_eval(pipeline: str, dataset: str, arm: str, gpu: int) -> None:
    root = TRUSTED_ROOT / "paired"
    root.mkdir(parents=True, exist_ok=True)
    ranking_root = TRUSTED_ROOT / "rankings"
    consistency = (ranking_root / f"unimodal_glap_{pipeline}_trusted.csv"
                   if arm == "trusted"
                   else ROOT / "results" / "nchi" / f"full_glap_pc-{pipeline}_esc50.csv")
    drift_ids = TRUSTED_ROOT / f"drift_calibration_ids_{pipeline}.json"
    stem = f"glap_{pipeline}_{dataset}_{arm}"
    cmd = [PYTHON, "scripts/nchi_attrbattery.py", "--arch", "glap", "--backbone", "mispeech/GLAP",
           "--tag", "glap", "--dataset", dataset, "--n_per_class", "100000",
           "--pipeline_corrupt", pipeline, "--signals", "unimodal-cons",
           "--consistency_csv", str(consistency), "--top_ks", "20",
           "--snrs", "0", "6", "10", "--cal_clips", "500", "--rank_r", "2", "--batch_size", "256",
           "--seed", "0", "--calibration_seed", "0", "--drift_noise_seed", "0",
           "--noise_seed", "0", "--test_item_seed", "0", "--random_seed", "1",
           "--out_csv", str(root / f"{stem}.csv"), "--per_clip_npz", str(root / f"{stem}.npz"),
           "--metadata_json", str(root / f"{stem}.metadata.json")]
    cmd += (["--cal_clip_ids", str(drift_ids)] if drift_ids.exists()
            else ["--save_cal_clip_ids", str(drift_ids)])
    run(cmd, TRUSTED_ROOT / "logs" / f"paired_{pipeline}_{dataset}_{arm}.log", gpu)
    z = np.load(root / f"{stem}.npz")
    if len(z["ys"]) != EXPECTED_N[dataset]:
        raise RuntimeError(f"wrong paired full-set count for {stem}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--seed", type=int, required=True); p.add_argument("--pipeline", choices=PIPELINES, required=True)
    p.add_argument("--signal", choices=("text", "unimodal"), required=True); p.add_argument("--gpu", type=int, default=0)
    e = sub.add_parser("evaluate")
    e.add_argument("--seed", type=int, required=True); e.add_argument("--pipeline", choices=PIPELINES, required=True)
    e.add_argument("--dataset", choices=DATASETS, required=True); e.add_argument("--gpu", type=int, default=0)
    tp = sub.add_parser("trusted-probe"); tp.add_argument("--pipeline", choices=("mulaw", "alias8k"), required=True); tp.add_argument("--gpu", type=int, default=0)
    te = sub.add_parser("trusted-evaluate"); te.add_argument("--pipeline", choices=("mulaw", "alias8k"), required=True); te.add_argument("--dataset", choices=DATASETS, required=True); te.add_argument("--arm", choices=("corrupted", "trusted"), required=True); te.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.command == "probe": probe(args.seed, args.pipeline, args.signal, args.gpu)
    elif args.command == "evaluate": evaluate(args.seed, args.pipeline, args.dataset, args.gpu)
    elif args.command == "trusted-probe": trusted_probe(args.pipeline, args.gpu)
    else: trusted_eval(args.pipeline, args.dataset, args.arm, args.gpu)


if __name__ == "__main__":
    main()
