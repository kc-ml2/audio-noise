# -*- coding: utf-8 -*-
"""NCHI suppression validation: zero top-K noise-channel heads jointly across
HTSAT layers, measure cos(clean, noisy) + class-prototype accuracy gain.

Ranking source: results/nchi/full_music_and_speech_esc50_snr0.csv (top mean_delta).
We multi-hook ALL attention.output modules (one per block); each hook checks
whether ITS block contains any target-heads and zeros only those slices.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
RESULTS_DIR = PROJECT_ROOT / "results" / "nchi"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from dalp_methods import (
    load_esc50_items, load_us8k_items, load_noise_clip, mix_at_snr,
    DEFAULT_CLAP_ID,
)


class MultiAblateCtl:
    active = False
    head_dim = 32                # legacy default; overridden per-block by nheads (dim // n_heads)
    nheads = {}                  # global_block_idx -> n_heads (HTSAT-base=32, HTSAT-tiny=24)
    targets_by_global_idx = {}   # {global_block_idx: list[head_indices]}
    scale = 0.0                  # head-output multiplier: 0.0 = hard ablation (default), in (0,1) = soft suppression


def make_output_pre_hook(global_block_idx):
    def hook(module, args):
        if not MultiAblateCtl.active: return None
        heads = MultiAblateCtl.targets_by_global_idx.get(global_block_idx)
        if not heads: return None
        x = args[0]
        nh = MultiAblateCtl.nheads.get(global_block_idx)
        d = x.shape[-1] // nh if nh else MultiAblateCtl.head_dim   # dynamic head_dim — never hardcode
        x_mod = x.clone()
        for h in heads:
            x_mod[..., h*d:(h+1)*d] *= MultiAblateCtl.scale
        return (x_mod,) + args[1:]
    return hook


def collect_block_meta(model):
    enc = model.audio_model.audio_encoder
    out = []
    g = 0
    for li, stage in enumerate(enc.layers):
        for bi, blk in enumerate(stage.blocks):
            n_heads = blk.attention.self.num_attention_heads
            out.append((g, f"S{li}B{bi}", n_heads, blk.attention.output))
            g += 1
    return out


def make_targets(ranking_csv, top_k, label_to_gidx):
    """Read NCHI ranking CSV; return {global_block_idx: [head_indices]} for top_k."""
    df = pd.read_csv(ranking_csv).sort_values("mean_delta", ascending=False)
    top = df.head(top_k)
    targets = {}
    for _, r in top.iterrows():
        g = label_to_gidx[r["layer"]]
        targets.setdefault(g, []).append(int(r["head"]))
    return targets, [(r["layer"], int(r["head"])) for _, r in top.iterrows()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_CLAP_ID)
    ap.add_argument("--dataset", default="esc50", choices=["esc50", "us8k"])
    ap.add_argument("--n_per_class", type=int, default=5)
    ap.add_argument("--snrs", type=float, nargs="+", default=[-5, 0, 6, 10, 20])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ranking_csv", required=True,
                    help="NCHI head ranking csv (from nchi_probe.py)")
    ap.add_argument("--top_ks", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--out_csv", default=str(RESULTS_DIR / "nchi_validate.csv"))
    args = ap.parse_args()

    import torch
    torch.backends.cudnn.enabled = False
    import soundfile as sf
    from transformers import AutoProcessor, ClapModel
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.backbone} on {device}...", flush=True)
    proc = AutoProcessor.from_pretrained(args.backbone)
    model = ClapModel.from_pretrained(args.backbone).to(device).eval()
    blocks = collect_block_meta(model)
    label_to_gidx = {b[1]: b[0] for b in blocks}
    print(f"  HTSAT: {[(lab, n_h) for _, lab, n_h, _ in blocks]}", flush=True)

    # Hook every block
    MultiAblateCtl.nheads = {b[0]: b[2] for b in blocks}   # per-block n_heads → dynamic head_dim
    handles = [b[3].register_forward_pre_hook(make_output_pre_hook(b[0])) for b in blocks]

    # Load items
    items = load_esc50_items(n_per_class=args.n_per_class, seed=args.seed) \
            if args.dataset == "esc50" else \
            load_us8k_items(n_per_class=args.n_per_class, seed=args.seed)
    print(f"  {args.dataset}: {len(items)} clips", flush=True)

    sr_target = 48000
    clip_len = sr_target * 5

    @torch.inference_mode()
    def forward(audio_np):
        inp = proc(audios=audio_np, sampling_rate=48000, return_tensors="pt").to(device)
        emb = model.get_audio_features(**inp)[0].detach().float().cpu().numpy()
        return emb / (np.linalg.norm(emb) + 1e-10)

    # Step 1: cache all wavs
    print("\nCaching audio + noise wavs...", flush=True)
    wav_clean, wav_noisy = {}, {snr: {} for snr in args.snrs}
    labels = []
    t0 = time.time()
    for i, r in items.iterrows():
        try:
            wav, sr = sf.read(r["abs_path"])
            if wav.ndim > 1: wav = wav.mean(axis=1)
            if sr != sr_target:
                ratio = sr_target / sr
                new_len = int(len(wav) * ratio)
                idx = (np.arange(new_len) / ratio).astype(np.int64).clip(0, len(wav)-1)
                wav = wav[idx]
            if len(wav) < clip_len:
                wav = np.tile(wav, clip_len // len(wav) + 1)[:clip_len]
            else:
                wav = wav[:clip_len]
            wav = wav.astype(np.float32)
            wav_clean[i] = wav
            for snr in args.snrs:
                seed_id = (args.seed * 7919 + int(round(snr * 1000)) + i * 31) % (2**31 - 1)
                noise = load_noise_clip(clip_len, np.random.RandomState(seed_id), sr=sr_target)
                wav_noisy[snr][i] = mix_at_snr(wav, noise, snr)
            labels.append(int(r["target"]))
        except Exception as e:
            print(f"  [fail {i}]: {type(e).__name__}: {e}", flush=True)

    labels = np.array(labels)
    valid_idx = list(wav_clean.keys())
    print(f"  cached {len(valid_idx)} clips, {time.time()-t0:.0f}s", flush=True)

    # Step 2: baseline forward (no ablation) — clean + noisy at every SNR
    print("\nBaseline forwards (no ablation)...", flush=True)
    MultiAblateCtl.active = False
    z_clean, z_noisy = {}, {snr: {} for snr in args.snrs}
    t1 = time.time()
    for j, i in enumerate(valid_idx):
        z_clean[i] = forward(wav_clean[i])
        for snr in args.snrs:
            z_noisy[snr][i] = forward(wav_noisy[snr][i])
        if (j + 1) % 50 == 0:
            print(f"  baseline {j+1}/{len(valid_idx)} ({time.time()-t1:.0f}s)", flush=True)

    # Class prototypes from CLEAN
    classes = sorted(np.unique(labels))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    label_idx = np.array([cls_to_idx[l] for l in labels])
    clean_arr = np.stack([z_clean[i] for i in valid_idx])
    P = np.stack([clean_arr[labels == c].mean(axis=0) for c in classes])
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-10)

    rows = []
    # Baseline accuracy + cos per SNR
    for snr in args.snrs:
        noisy_arr = np.stack([z_noisy[snr][i] for i in valid_idx])
        cos_cn = (clean_arr * noisy_arr).sum(axis=1)
        pred = np.argmax(noisy_arr @ P.T, axis=1)
        rows.append(dict(snr=snr, K=0, top_k_heads_used="baseline",
                         mean_cos=float(cos_cn.mean()),
                         acc=float((pred == label_idx).mean())))

    # Step 3: per-K ablation sweep
    for K in args.top_ks:
        targets, head_list = make_targets(args.ranking_csv, K, label_to_gidx)
        head_list_str = ", ".join([f"{lab}h{h}" for lab, h in head_list])
        MultiAblateCtl.targets_by_global_idx = targets
        MultiAblateCtl.active = True
        print(f"\n=== Suppressing top-{K} heads: {head_list_str}", flush=True)
        t2 = time.time()
        z_noisy_ab = {snr: {} for snr in args.snrs}
        for j, i in enumerate(valid_idx):
            for snr in args.snrs:
                z_noisy_ab[snr][i] = forward(wav_noisy[snr][i])
            if (j + 1) % 50 == 0:
                print(f"  ablate {j+1}/{len(valid_idx)} ({time.time()-t2:.0f}s)", flush=True)
        MultiAblateCtl.active = False
        for snr in args.snrs:
            noisy_arr = np.stack([z_noisy_ab[snr][i] for i in valid_idx])
            cos_cn = (clean_arr * noisy_arr).sum(axis=1)
            pred = np.argmax(noisy_arr @ P.T, axis=1)
            rows.append(dict(snr=snr, K=K, top_k_heads_used=head_list_str,
                             mean_cos=float(cos_cn.mean()),
                             acc=float((pred == label_idx).mean())))

    for h in handles: h.remove()
    df = pd.DataFrame(rows); df.to_csv(args.out_csv, index=False)
    print(f"\nWrote {args.out_csv}")
    print()
    pivot_acc = df.pivot_table(index="snr", columns="K", values="acc").reset_index()
    pivot_cos = df.pivot_table(index="snr", columns="K", values="mean_cos").reset_index()
    print("=== Accuracy by SNR × K ===")
    print(pivot_acc.to_string(index=False, float_format="%.4f"))
    print("\n=== mean cos(clean, noisy_ablated) by SNR × K ===")
    print(pivot_cos.to_string(index=False, float_format="%.4f"))
    # Δ vs baseline
    print("\n=== Δ accuracy vs baseline (K=0) per SNR ===")
    for K in args.top_ks:
        delta = (pivot_acc[K] - pivot_acc[0]).values * 100
        print(f"  K={K:3d}: " + "  ".join([f"SNR={s:+.0f}: {d:+.2f}pt" for s, d in zip(pivot_acc["snr"].values, delta)])
              + f"   mean: {delta.mean():+.2f}pt")


if __name__ == "__main__":
    main()
