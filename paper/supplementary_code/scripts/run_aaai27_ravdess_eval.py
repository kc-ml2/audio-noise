"""Run the actor-disjoint RAVDESS cells for the AAAI-27 result bundle.

Prompt development is frozen on actors 1--6. This launcher evaluates actors 7--24
only and writes to a separate bundle so incomplete runs cannot overwrite the
historical 1,440-clip artifacts.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "nchi"
AAAI = ROOT / "results" / "aaai27"
PIPES = ("none", "mulaw", "lowpass4k", "clip", "alias8k")
BACKBONES = {
    "glap": {
        "arch": "glap",
        "backbone": "mispeech/GLAP",
        "prompt_metadata": "ravdess_prompt_dev_glap.json",
        "clean_ranking": "poly_esc50_snr0",
    },
    "mas": {
        "arch": "laion",
        "backbone": "laion/larger_clap_music_and_speech",
        "prompt_metadata": "ravdess_prompt_dev_clap_ms.json",
        "clean_ranking": "poly_esc50_snr0",
    },
    "gen": {
        "arch": "laion",
        "backbone": "laion/larger_clap_general",
        "prompt_metadata": "ravdess_prompt_dev_clap_g.json",
        "clean_ranking": "poly_esc50_snr0",
    },
    "msc": {
        "arch": "msclap",
        "backbone": "microsoft/msclap",
        "prompt_metadata": "ravdess_prompt_dev_msc.json",
        "clean_ranking": "poly_esc50",
    },
}


def ranking(arch: str, signal: str, pipeline: str, clean_tag: str) -> Path:
    if pipeline == "none":
        return RESULTS / f"{signal}_{arch}_{clean_tag}.csv"
    return RESULTS / f"{signal}_{arch}_pc-{pipeline}_esc50.csv"


def command(python: str, arch: str, pipeline: str, gpu: int) -> tuple[list[str], dict[str, str]]:
    spec = BACKBONES[arch]
    metadata_path = ROOT / "metadata" / spec["prompt_metadata"]
    metadata = json.loads(metadata_path.read_text())
    output_dir = AAAI / "ravdess_eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"fullds_{arch}_{pipeline}_ravdess"
    cmd = [
        python, str(ROOT / "scripts" / "nchi_attrbattery.py"),
        "--arch", spec["arch"], "--backbone", spec["backbone"],
        "--tag", arch, "--dataset", "ravdess_eval", "--n_per_class", "9999",
        "--pipeline_corrupt", pipeline, "--signals", "xmodal-margin,unimodal-cons,random",
        "--margin_csv", str(ranking(arch, "margin", pipeline, spec["clean_ranking"])),
        "--consistency_csv", str(ranking(arch, "full", pipeline, spec["clean_ranking"])),
        "--prompt_template", metadata["selected_template"],
        "--top_ks", "10", "20", "40", "--snrs", "0", "6", "10",
        "--cal_clips", "500", "--rank_r", "2", "--seed", "0",
        "--out_csv", str(output_dir / f"{stem}.csv"),
        "--per_clip_npz", str(output_dir / f"{stem}.npz"),
        "--metadata_json", str(output_dir / f"{stem}.metadata.json"),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4")
    return cmd, env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--arch", choices=BACKBONES, required=True)
    parser.add_argument("--pipeline", choices=PIPES, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cmd, env = command(args.python, args.arch, args.pipeline, args.gpu)
    for path in (cmd[cmd.index("--margin_csv") + 1], cmd[cmd.index("--consistency_csv") + 1]):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    if args.dry_run:
        print(" ".join(cmd))
        return
    log = AAAI / "logs" / f"ravdess_eval_{args.arch}_{args.pipeline}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)

    metadata_path = Path(cmd[cmd.index("--metadata_json") + 1])
    metadata = json.loads(metadata_path.read_text())
    if metadata["n_test"] != 1080 or metadata["test_actors"] != list(range(7, 25)):
        raise RuntimeError(f"invalid RAVDESS evaluation split in {metadata_path}")
    print(metadata_path)


if __name__ == "__main__":
    main()
