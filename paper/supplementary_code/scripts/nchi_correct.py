# -*- coding: utf-8 -*-
"""NCHI 'CORRECT, don't DELETE' — instead of zeroing the ranked noise heads, replace each
head's output with a training-free correction that keeps its useful (clean) behavior and strips
only the noise excursion:

  zero    : x_h <- 0                                  (current hard NCHI; baseline)
  mean    : x_h <- mean_clean(x_h)                    (mean-substitution: keep baseline, drop input-driven noise)
  project : x_h <- x_h - sum_i <x_h,v_i> v_i          (remove the noise SUBSPACE, keep the rest)

The clean mean and the noise directions v_i (top-r PCA of clean->noisy drift) are precomputed
ONCE from the same ESC-50 clean/noisy calibration pairs NCHI already uses. NO gradient, NO
learned layer — closed-form. Same ranked head set (margin ranking, top-K) for every mode, so
this isolates 'what you do to the head' from 'which heads'.

LAION (ClapModel) path. Reports accuracy across an SNR sweep incl near-clean, so the clean cost
of each correction is visible (the whole point: does 'correct' beat 'delete' on the Pareto?).
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
RESULTS_DIR = PROJECT_ROOT / "results" / "nchi"; RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from dalp_methods import (load_esc50_items, load_us8k_items, load_gtzan_items, load_cremad_items,
                          load_nsynth_items, load_esc50_heldout, load_noise_clip_corpus, mix_at_snr)
from nchi_validate import collect_block_meta


class CC:
    phase = "off"            # off | capture | apply
    mode = "zero"            # zero | mean | project
    proj_rank = 2            # how many noise directions to project out (project mode)
    targets = {}             # gidx -> list[head]
    nh = {}                  # gidx -> n_heads
    cap = {}                 # (g,h) -> captured mean vector (capture phase)
    mean = {}                # (g,h) -> torch clean-mean vector [d]
    ndir = {}                # (g,h) -> torch noise directions [r,d] (orthonormal)


def make_hook(g):
    def hook(module, args):
        if CC.phase == "off" or g not in CC.targets:
            return None
        x = args[0]; nh = CC.nh[g]; d = x.shape[-1] // nh
        if CC.phase == "capture":
            for h in CC.targets[g]:
                CC.cap[(g, h)] = x[..., h*d:(h+1)*d].reshape(-1, d).mean(0).detach()
            return None
        # apply
        x = x.clone()
        for h in CC.targets[g]:
            sl = slice(h*d, (h+1)*d)
            if CC.mode == "zero":
                x[..., sl] = 0.0
            elif CC.mode == "mean":
                x[..., sl] = CC.mean[(g, h)]
            else:  # project out noise subspace
                V = CC.ndir[(g, h)][:CC.proj_rank]        # [r,d]
                seg = x[..., sl]                          # [...,d]
                coeff = seg @ V.t()                       # [...,r]
                x[..., sl] = seg - coeff @ V
        return (x,) + args[1:]
    return hook


LOADERS = {"us8k": load_us8k_items, "gtzan": load_gtzan_items, "cremad": load_cremad_items,
           "nsynth": load_nsynth_items, "esc50ho": load_esc50_heldout}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="laion", choices=["laion", "m2d"])
    ap.add_argument("--backbone", default="laion/larger_clap_music_and_speech")
    ap.add_argument("--weight_file", default=str(PROJECT_ROOT / "data" / "m2d" /
                    "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025" / "checkpoint-30.pth"))
    ap.add_argument("--dataset", default="us8k", choices=list(LOADERS))
    ap.add_argument("--ranking_csv", required=True)
    ap.add_argument("--top_ks", type=int, nargs="+", default=[20, 40])
    ap.add_argument("--modes", nargs="+", default=["zero", "mean", "project"])
    ap.add_argument("--proj_ranks", type=int, nargs="+", default=[1, 2, 4, 8],
                    help="noise-subspace ranks to sweep (project mode); rank->head_dim approaches zeroing")
    ap.add_argument("--cal_clips", type=int, default=100, help="ESC-50 clean/noisy pairs for stats")
    ap.add_argument("--cal_noise", default="demand")
    ap.add_argument("--n_per_class", type=int, default=50)
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 6, 10, 20, 40])
    ap.add_argument("--test_noise", default="demand")
    ap.add_argument("--prompt_template", default="the sound of {}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_csv", default=str(RESULTS_DIR / "correct.csv"))
    args = ap.parse_args()

    import torch, soundfile as sf
    torch.backends.cudnn.enabled = False
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # ---- load model + define embed()/encode_text() per architecture ----
    if args.arch == "laion":
        from transformers import AutoProcessor, ClapModel
        proc = AutoProcessor.from_pretrained(args.backbone)
        model = ClapModel.from_pretrained(args.backbone).to(device).eval()
        blocks = collect_block_meta(model)
        sr = 48000
        @torch.inference_mode()
        def embed(wav):
            inp = proc(audios=[wav], sampling_rate=sr, return_tensors="pt").to(device)
            e = model.get_audio_features(**inp)[0].float()
            return e / e.norm().clamp_min(1e-9)
        @torch.inference_mode()
        def encode_text(texts):
            tok = proc.tokenizer(texts, padding=True, return_tensors="pt").to(device)
            t = model.get_text_features(**tok).float()
            return (t / t.norm(dim=-1, keepdim=True).clamp_min(1e-9)).cpu().numpy()
    else:  # m2d
        from portable_m2d import PortableM2D
        from nchi_m2d import collect_m2d_blocks
        model = PortableM2D(weight_file=args.weight_file).to(device).eval()
        model.cfg.flat_features = True
        blocks = collect_m2d_blocks(model)
        sr = 16000
        @torch.inference_mode()
        def embed(wav):
            e = model.encode_clap_audio(torch.tensor(wav, dtype=torch.float32, device=device).unsqueeze(0))[0].float()
            return e / e.norm().clamp_min(1e-9)
        @torch.inference_mode()
        def encode_text(texts):
            t = model.encode_clap_text(texts).float()
            return (t / t.norm(dim=-1, keepdim=True).clamp_min(1e-9)).cpu().numpy()

    label_to_g = {b[1]: b[0] for b in blocks}
    for (g, lbl, nh, mod) in blocks:
        CC.nh[g] = nh; mod.register_forward_pre_hook(make_hook(g))
    clip_len = sr * 5

    def load_wav(path):
        wav, srr = sf.read(path)
        if getattr(wav, "ndim", 1) > 1: wav = wav.mean(axis=1)
        if srr != sr:
            ratio = sr / srr; nl = int(len(wav) * ratio)
            wav = wav[(np.arange(nl) / ratio).astype(np.int64).clip(0, len(wav) - 1)]
        wav = wav.astype(np.float32)
        return np.tile(wav, clip_len // len(wav) + 1)[:clip_len] if len(wav) < clip_len else wav[:clip_len]

    @torch.inference_mode()
    def embed_np(wav):
        return embed(wav).cpu().numpy()

    # text prototypes
    items0 = LOADERS[args.dataset](n_per_class=args.n_per_class, seed=args.seed)
    cls = items0.drop_duplicates("target").sort_values("target")["category"].tolist()
    names = [c.replace("_", " ").lower() for c in cls]
    tproto = encode_text([args.prompt_template.format(c) for c in names])

    # ranked head set (max K)
    rdf = pd.read_csv(args.ranking_csv).sort_values("mean_delta", ascending=False)
    maxK = max(args.top_ks)
    full_targets = {}
    ordered = []                                  # preserve rank order for per-K subsets
    for _, r in rdf.head(maxK).iterrows():
        g = label_to_g[r["layer"]]; h = int(r["head"]); full_targets.setdefault(g, []).append(h); ordered.append((g, h))

    # -------- PHASE 1: capture clean-mean + noise directions on calibration pairs --------
    print(f"Calibrating head stats on {args.cal_clips} ESC-50 pairs ({args.cal_noise}@0dB)...", flush=True)
    cal = load_esc50_items(n_per_class=max(1, args.cal_clips // 50), seed=args.seed).head(args.cal_clips)
    CC.targets = full_targets
    csum = {gh: None for gh in ordered}; drifts = {gh: [] for gh in ordered}; ncal = 0
    for k, (_, r) in enumerate(cal.iterrows()):
        try:
            wav = load_wav(r["abs_path"])
            nz = load_noise_clip_corpus(args.cal_noise, clip_len, np.random.RandomState(k*131+7), sr=sr)
            noisy = mix_at_snr(wav, nz, 0.0)
            CC.phase = "capture"; CC.cap = {}; embed(wav); capc = dict(CC.cap)
            CC.cap = {}; embed(noisy); capn = dict(CC.cap)
            CC.phase = "off"
        except Exception as e:
            if k < 3: print(f"  [cal fail] {type(e).__name__}: {e}", flush=True)
            continue
        for gh in ordered:
            c = capc[gh].float(); n = capn[gh].float()
            csum[gh] = c.clone() if csum[gh] is None else csum[gh] + c
            drifts[gh].append((n - c).cpu().numpy())
        ncal += 1
    print(f"  captured {ncal} pairs", flush=True)
    for gh in ordered:
        CC.mean[gh] = (csum[gh] / ncal).to(device)
        D = np.stack(drifts[gh], 0)                       # [ncal, d] — clean->noisy drift vectors
        # UNCENTERED SVD: the dominant right singular vectors are the consistent noise directions
        # (the mean drift IS the signal; do NOT center it out).
        U, S, Vt = np.linalg.svd(D, full_matrices=False)
        CC.ndir[gh] = torch.tensor(Vt[:max(args.proj_ranks)], dtype=torch.float32, device=device)  # [maxr,d]

    # -------- PHASE 2: cache test audio --------
    print(f"Caching {args.dataset} test audio...", flush=True)
    items = []
    for _, r in items0.iterrows():
        try:
            items.append((load_wav(r["abs_path"]), int(r["target"])))   # skip corrupt files (e.g. GTZAN jazz.00054)
        except Exception:
            pass
    noisy_cache = {snr: [] for snr in args.snrs}
    for i, (wav, y) in enumerate(items):
        for snr in args.snrs:
            sid = (args.seed*7919 + int(round(snr*1000)) + i*31) % (2**31-1)
            nz = load_noise_clip_corpus(args.test_noise, clip_len, np.random.RandomState(sid), sr=sr)
            noisy_cache[snr].append(mix_at_snr(wav, nz, snr))
    ys = np.array([y for _, y in items])

    def acc_for(snr, mode, K, rank=None):
        if mode is None:
            CC.phase = "off"; CC.targets = {}
        else:
            CC.phase = "apply"; CC.mode = mode
            if rank is not None: CC.proj_rank = rank
            # top-K subset of the ranked heads
            sub = {}
            for g, h in ordered[:K]: sub.setdefault(g, []).append(h)
            CC.targets = sub
        Z = np.stack([embed_np(w) for w in noisy_cache[snr]], 0)
        CC.phase = "off"; CC.targets = full_targets
        sims = Z @ tproto.T
        return float((sims.argmax(1) == ys).mean())

    # -------- PHASE 3: evaluate base + each mode x K --------
    rows = []
    print("\nSNR sweep (acc):", flush=True)
    base = {snr: acc_for(snr, None, 0) for snr in args.snrs}
    for snr in args.snrs:
        rows.append({"snr": snr, "mode": "base", "rank": 0, "K": 0, "acc": base[snr], "delta": 0.0})
        print(f"  base SNR={snr:+.0f}: {base[snr]*100:.2f}%", flush=True)
    for mode in args.modes:
        rank_list = args.proj_ranks if mode == "project" else [None]
        for rank in rank_list:
            for K in args.top_ks:
                line = []
                for snr in args.snrs:
                    a = acc_for(snr, mode, K, rank); d = a - base[snr]
                    rows.append({"snr": snr, "mode": mode, "rank": rank or 0, "K": K, "acc": a, "delta": d})
                    line.append(f"{snr:+.0f}:{d*100:+.1f}")
                tag = mode + (f"-r{rank}" if rank is not None else "")
                md = np.mean([r2["delta"] for r2 in rows
                              if r2["mode"] == mode and r2["K"] == K and r2["rank"] == (rank or 0)])
                print(f"  {tag:11s} K{K:<3} Δ: " + ", ".join(line) + f"   | mean {md*100:+.2f}", flush=True)
    out = pd.DataFrame(rows); out.to_csv(args.out_csv, index=False)
    print(f"\nWrote {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
