"""Build an immutable primary bundle with actor-disjoint RAVDESS replacements."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
ARCHES = ("glap", "mas", "gen", "msc")
PIPES = ("none", "mulaw", "lowpass4k", "clip", "alias8k")
FULL_DATASETS = ("us8k", "fsd50k", "gtzan", "tau", "nsynth", "ravdess")
PARTIAL_DATASETS = ("gtzan", "nsynth", "ravdess")


def expected_cells() -> set[str]:
    full = {
        f"fullds_{arch}_{pipeline}_{dataset}.npz"
        for arch in ("glap", "mas", "gen")
        for pipeline in PIPES
        for dataset in FULL_DATASETS
    }
    partial = {
        f"fullds_msc_{pipeline}_{dataset}.npz"
        for pipeline in PIPES
        for dataset in PARTIAL_DATASETS
    }
    cells = full | partial
    if len(full) != 90 or len(partial) != 15 or len(cells) != 105:
        raise AssertionError("invalid 90+15 primary-grid specification")
    return cells


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "results" / "aaai27" / "primary_bundle"))
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        if not args.replace:
            raise FileExistsError(f"{out} exists; pass --replace to rebuild")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    source = ROOT / "results" / "nchi"
    expected = expected_cells()
    ravdess_cells = {name for name in expected if name.endswith("_ravdess.npz")}
    source_expected = expected - ravdess_cells
    source_found = {path.name for path in source.glob("fullds_*.npz")
                    if path.name in source_expected}
    missing_source = sorted(source_expected - source_found)
    if missing_source:
        raise FileNotFoundError(
            "missing frozen primary cells:\n" + "\n".join(missing_source)
        )
    for name in sorted(source_expected):
        shutil.copy2(source / name, out / name)

    evaluation = ROOT / "results" / "aaai27" / "ravdess_eval"
    metadata_paths = []
    for arch in ARCHES:
        for pipeline in PIPES:
            stem = f"fullds_{arch}_{pipeline}_ravdess"
            npz = evaluation / f"{stem}.npz"
            metadata = evaluation / f"{stem}.metadata.json"
            if not npz.exists() or not metadata.exists():
                raise FileNotFoundError(f"incomplete actor-disjoint cell: {stem}")
            z = np.load(npz)
            meta = json.loads(metadata.read_text())
            if len(z["ys"]) != 1080 or meta["n_test"] != 1080:
                raise ValueError(f"wrong evaluation count in {stem}")
            if meta["test_actors"] != list(range(7, 25)):
                raise ValueError(f"wrong actor split in {stem}")
            shutil.copy2(npz, out / npz.name)
            shutil.copy2(metadata, out / metadata.name)
            metadata_paths.append(metadata.name)

    built = {path.name for path in out.glob("fullds_*.npz")}
    missing = sorted(expected - built)
    unexpected = sorted(built - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"bundle cell mismatch; missing={missing}, unexpected={unexpected}"
        )

    report = out / "fullds_report.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "nchi_fullds_report.py"),
            "--glob", str(out / "fullds_*.npz"),
            "--K", "20",
            "--snr_max", "10",
            "--n_boot", "5000",
            "--seed", "0",
            "--ravdess_n", "1080",
            "--out_json", str(report),
        ],
        cwd=ROOT,
        check=True,
    )

    artifact_paths = sorted(
        [*out.glob("fullds_*.npz"), *out.glob("fullds_*_ravdess.metadata.json"), report],
        key=lambda path: path.name,
    )
    manifest = {
        "classification_score": "true_class_logprob",
        "design": {
            "full_grid": {
                "architectures": ["glap", "mas", "gen"],
                "pipelines": list(PIPES),
                "datasets": list(FULL_DATASETS),
                "cell_count": 90,
            },
            "partial_grid": {
                "architecture": "msc",
                "pipelines": list(PIPES),
                "datasets": list(PARTIAL_DATASETS),
                "cell_count": 15,
            },
            "total_cell_count": 105,
        },
        "ravdess": {
            "prompt_development_actors": list(range(1, 7)),
            "evaluation_actors": list(range(7, 25)),
            "evaluation_n": 1080,
            "metadata": metadata_paths,
        },
        "npz_count": len(built),
        "report": report.name,
        "sha256": {path.name: sha256(path) for path in artifact_paths},
    }
    (out / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
