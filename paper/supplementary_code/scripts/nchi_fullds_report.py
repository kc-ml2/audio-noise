# -*- coding: utf-8 -*-
"""Multi-dataset report for the full-dataset eval (fullds_{arch}_{pc}_{dataset}.npz).

Per cell (backbone x pipeline x dataset): mean-Delta per signal at each K (SNR<=snr_max), and the
paired per-clip difference D = Delta[margin] - Delta[unimodal] with a clip bootstrap CI. Aggregates
CLIP-PAIRED within a dataset (same clips across its pipeline/backbone cells) and, across datasets,
with a two-level bootstrap (resample cells, then clips). Emits a JSON for the paper tables.
"""
from __future__ import annotations
import argparse, glob, json, re
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "nchi"
ARCHES = {"glap": "GLAP", "mas": "CLAP-MS", "gen": "CLAP-G", "msc": "MS-CLAP"}
PIPES = ["none", "mulaw", "lowpass4k", "clip", "alias8k"]
DATASETS = ["us8k", "gtzan", "tau", "fsd50k", "nsynth", "ravdess"]


def parse_name(p):
    m = re.match(r"fullds_(glap|mas|gen|msc)_(none|mulaw|lowpass4k|clip|alias8k)_(us8k|gtzan|tau|fsd50k|nsynth|ravdess)\.npz$", Path(p).name)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def snr_keys(z, snr_max):
    return sorted({float(k.split("|")[0]) for k in z.files if k != "ys" and float(k.split("|")[0]) <= snr_max})


def delta(z, sig, K, snr_max):
    snrs = snr_keys(z, snr_max)
    if any(f"{s}|{sig}|{K}" not in z.files for s in snrs):
        return None
    base = np.stack([z[f"{s}|base|0"] for s in snrs]).astype(np.float64)
    A = np.stack([z[f"{s}|{sig}|{K}"] for s in snrs]).astype(np.float64)
    return (A - base).mean(0)                       # per-clip mean-over-SNR delta (fraction)


def per_clip_D(z, K, snr_max, a="xmodal-margin", b="unimodal-cons"):
    dA, dB = delta(z, a, K, snr_max), delta(z, b, K, snr_max)
    if dA is None or dB is None:
        return None
    return (dA - dB) * 100


def boot_ci(D_rows, n_boot, seed):
    """D_rows: [n_cells, n_clips] with the SAME clips across rows. Grand mean + clip-paired CI."""
    rng = np.random.RandomState(seed)
    M = np.atleast_2d(D_rows); n = M.shape[1]
    idx = rng.randint(0, n, size=(n_boot, n))
    b = M[:, idx].mean(axis=(0, 2))
    return float(M.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def two_level_ci(D_list, n_boot, seed):
    """Across cells with DIFFERENT clips: resample cells (with replacement), then clips within each."""
    rng = np.random.RandomState(seed); C = len(D_list)
    means = []
    for _ in range(n_boot):
        cells = rng.randint(0, C, size=C)
        vals = [D_list[c][rng.randint(0, len(D_list[c]), size=len(D_list[c]))].mean() for c in cells]
        means.append(np.mean(vals))
    point = float(np.mean([d.mean() for d in D_list]))
    return point, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def dataset_cluster_ci(mats, n_boot, seed):
    """CONSERVATIVE cross-dataset CI (auditor's fix): pipeline cells within a dataset share clips,
    so the exchangeable top-level unit is the DATASET, not the cell. Resample datasets with
    replacement, then clips within each; cells within a dataset stay clip-paired."""
    rng = np.random.RandomState(seed); Dn = len(mats)
    point = float(np.mean([M.mean() for M in mats]))
    means = []
    for _ in range(n_boot):
        picks = rng.randint(0, Dn, size=Dn)
        vals = []
        for di in picks:
            M = mats[di]; n = M.shape[1]
            vals.append(M[:, rng.randint(0, n, size=n)].mean())
        means.append(np.mean(vals))
    return point, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def verdict(lo, hi):
    return "margin>uni" if lo > 0 else ("uni>margin" if hi < 0 else "n.s.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=str(RESULTS_DIR / "fullds_*.npz"))
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--snr_max", type=float, default=10.0)
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "fullds_report.json"))
    ap.add_argument("--ravdess_n", type=int, default=None,
                    help="require this many RAVDESS clips in every included cell")
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    cells = {}
    for f in files:
        tag = parse_name(f)
        if tag is None:
            continue
        z = np.load(f)
        if tag[2] == "ravdess" and args.ravdess_n is not None and len(z["ys"]) != args.ravdess_n:
            raise ValueError(f"{f}: expected {args.ravdess_n} RAVDESS clips, found {len(z['ys'])}")
        cells[tag] = z
    print(f"loaded {len(cells)}/105 expected cells\n")

    report = {"K": args.K, "snr_max": args.snr_max, "ravdess_n": args.ravdess_n,
              "per_cell": {}, "aggregates": {}}

    # ---------- per cell ----------
    hdr = f"{'cell':26s} {'base%':>6s} {'margin':>8s} {'unimod':>8s} {'random':>8s}  {'paired D [95% CI]':>22s}"
    print(hdr); print("-" * len(hdr))
    for arch in ["glap", "mas", "gen", "msc"]:
        for pc in PIPES:
            for ds in DATASETS:
                key = (arch, pc, ds)
                if key not in cells:
                    continue
                z = cells[key]
                snrs = snr_keys(z, args.snr_max)
                base = np.stack([z[f"{s}|base|0"] for s in snrs]).astype(float).mean() * 100
                dm = delta(z, "xmodal-margin", args.K, args.snr_max)
                du = delta(z, "unimodal-cons", args.K, args.snr_max)
                dr = delta(z, "random", args.K, args.snr_max)
                mM = dm.mean() * 100 if dm is not None else float("nan")
                mU = du.mean() * 100 if du is not None else float("nan")
                mR = dr.mean() * 100 if dr is not None else float("nan")
                D = per_clip_D(z, args.K, args.snr_max)
                pt, lo, hi = boot_ci(D, args.n_boot, args.seed) if D is not None else (float("nan"),) * 3
                name = f"{ARCHES[arch]} {pc}/{ds}"
                print(f"{name:26s} {base:6.1f} {mM:+8.2f} {mU:+8.2f} {mR:+8.2f}  {pt:+6.2f} [{lo:+6.2f},{hi:+6.2f}] {verdict(lo,hi)}")
                report["per_cell"][f"{arch}|{pc}|{ds}"] = dict(base=base, margin=mM, unimodal=mU,
                                                               random=mR, paired=pt, lo=lo, hi=hi)

    # ---------- aggregates ----------
    def clip_paired_group(members):
        present = [m for m in members if m in cells]
        Ds = [per_clip_D(cells[m], args.K, args.snr_max) for m in present]
        keep = [(m, d) for m, d in zip(present, Ds) if d is not None]
        if not keep:
            return None
        # clip-paired ONLY if the ys arrays are element-wise identical (auditor: length equality
        # alone would silently mispool two different datasets that happen to share n)
        ys0 = cells[keep[0][0]]["ys"]
        same_clips = all(len(cells[m]["ys"]) == len(ys0) and np.array_equal(cells[m]["ys"], ys0)
                         for m, _ in keep[1:])
        D_list = [d for _, d in keep]
        if same_clips:
            return boot_ci(np.stack(D_list), args.n_boot, args.seed)
        return two_level_ci(D_list, args.n_boot, args.seed)     # different clips -> two-level

    print("\n=== AGGREGATES (paired margin-unimodal) ===")
    groups = {}
    # per dataset: GLAP-corruption, and all cells
    for ds in DATASETS:
        groups[f"{ds}: GLAP corruption"] = [("glap", pc, ds) for pc in ["mulaw", "lowpass4k", "alias8k"]]
        groups[f"{ds}: all 10 cells"] = [(a, pc, ds) for a in ["glap", "mas"] for pc in PIPES]
        groups[f"{ds}: all cells (3bb)"] = [(a, pc, ds) for a in ["glap", "mas", "gen"] for pc in PIPES]
    # cross-dataset headline groups
    groups["ALL GLAP-corruption (6 datasets)"] = [("glap", pc, ds) for pc in ["mulaw", "lowpass4k", "alias8k"] for ds in DATASETS]
    groups["ALL GLAP-corruption incl. clip (24)"] = [("glap", pc, ds) for pc in ["mulaw", "lowpass4k", "clip", "alias8k"] for ds in DATASETS]
    groups["GLAP all 30 cells"] = [("glap", pc, ds) for pc in PIPES for ds in DATASETS]
    groups["HTSAT all 30 cells"] = [("mas", pc, ds) for pc in PIPES for ds in DATASETS]
    groups["HTSAT-G all cells"] = [("gen", pc, ds) for pc in PIPES for ds in DATASETS]
    groups["HTSAT-G corruption (mu/low/alias)"] = [("gen", pc, ds) for pc in ["mulaw", "lowpass4k", "alias8k"] for ds in DATASETS]
    groups["ALL cells (60, 2bb)"] = [(a, pc, ds) for a in ["glap", "mas"] for pc in PIPES for ds in DATASETS]
    groups["ALL cells (3 backbones)"] = [(a, pc, ds) for a in ["glap", "mas", "gen"] for pc in PIPES for ds in DATASETS]
    groups["MS-CLAP all cells"] = [("msc", pc, ds) for pc in PIPES for ds in DATASETS]
    groups["ALL cells (4 backbones)"] = [(a, pc, ds) for a in ["glap", "mas", "gen", "msc"] for pc in PIPES for ds in DATASETS]
    CROSS_DS = {"ALL GLAP-corruption (6 datasets)", "ALL GLAP-corruption incl. clip (24)",
                "GLAP all 30 cells", "HTSAT all 30 cells", "ALL cells (60, 2bb)",
                "HTSAT-G all cells", "HTSAT-G corruption (mu/low/alias)", "ALL cells (3 backbones)",
                "MS-CLAP all cells", "ALL cells (4 backbones)"}
    for gname, members in groups.items():
        r = clip_paired_group(members)
        if r is None:
            continue
        pt, lo, hi = r
        entry = dict(paired=pt, lo=lo, hi=hi, n_cells=len([m for m in members if m in cells]))
        line = f"  {gname:38s} {pt:+6.2f} [{lo:+6.2f},{hi:+6.2f}]  {verdict(lo,hi)}"
        if gname in CROSS_DS:
            # conservative dataset-cluster CI alongside the cell-level two-level bootstrap
            mats = []
            for ds in DATASETS:
                mem = [m for m in members if m in cells and m[2] == ds]
                if mem:
                    mats.append(np.stack([per_clip_D(cells[m], args.K, args.snr_max) for m in mem]))
            if len(mats) >= 2:
                p2, l2, h2 = dataset_cluster_ci(mats, args.n_boot, args.seed)
                entry.update(ds_cluster_lo=l2, ds_cluster_hi=h2)
                line += f"  | ds-cluster [{l2:+6.2f},{h2:+6.2f}] {verdict(l2,h2)}"
        print(line)
        report["aggregates"][gname] = entry

    # ---------- "safer default": cross-cell mean/worst/std per signal (fixed K) ----------
    print(f"\n=== SAFER-DEFAULT summary (fixed K={args.K}, cross-cell mean/worst/std) ===")
    def summarize(members, label):
        vals = {s: [] for s in ("xmodal-margin", "unimodal-cons", "random")}
        for m in members:
            if m not in cells:
                continue
            for s in vals:
                d = delta(cells[m], s, args.K, args.snr_max)
                if d is not None:
                    vals[s].append(d.mean() * 100)
        if not vals["xmodal-margin"]:
            return
        print(f"  [{label}]  (n={len(vals['xmodal-margin'])} cells)")
        row = {}
        for s, nm in [("xmodal-margin", "margin"), ("unimodal-cons", "unimodal"), ("random", "random")]:
            a = np.array(vals[s])
            print(f"    {nm:9s}: mean {a.mean():+.2f}  worst {a.min():+.2f}  std {a.std(ddof=1):.2f}")
            row[nm] = dict(mean=float(a.mean()), worst=float(a.min()), std=float(a.std(ddof=1)))
        report.setdefault("safer_default", {})[label] = row
    for ds in DATASETS:
        summarize([(a, pc, ds) for a in ["glap", "mas"] for pc in PIPES], ds)
    summarize([(a, pc, ds) for a in ["glap", "mas"] for pc in PIPES for ds in DATASETS], "ALL 40 cells")
    summarize([(a, pc, ds) for a in ["glap", "mas", "gen"] for pc in PIPES for ds in DATASETS], "ALL cells 3bb")

    json.dump(report, open(args.out_json, "w"), indent=2)
    print(f"\nwrote {args.out_json}")


if __name__ == "__main__":
    main()
