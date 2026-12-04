# -*- coding: utf-8 -*-
"""NCHI suppression validation on FSD50K (multi-label, 200 classes, mAP scoring).

Reuses the head-rank CSV from nchi_probe.py and the suppression hook from
nchi_validate.py. Difference: multi-label → mAP scoring.

Per-class prototype = mean of CLEAN clip embeddings whose label set includes
that class. Per clip, score = z_clip · P_c for all c. AP per class is computed
on the ranked list (multi-label: positive if class in true labels of clip).
mAP = mean AP across 200 classes.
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

from dalp_methods import load_noise_clip, mix_at_snr, DEFAULT_CLAP_ID
from nchi_validate import MultiAblateCtl, make_output_pre_hook, collect_block_meta, make_targets

FSD50K_AUDIO = PROJECT_ROOT / "data" / "FSD50K.eval_audio"
FSD50K_GT    = PROJECT_ROOT / "data" / "FSD50K.ground_truth" / "eval.csv"
FSD50K_VOCAB = PROJECT_ROOT / "data" / "FSD50K.ground_truth" / "vocabulary.csv"


def load_fsd50k_items(n_clips=None, seed=0):
    """Return list of dicts with abs_path + label_set (frozenset of class indices)."""
    vocab = pd.read_csv(FSD50K_VOCAB, header=None, names=["idx", "name", "mid"])
    name_to_idx = {r["name"]: int(r["idx"]) for _, r in vocab.iterrows()}
    eval_df = pd.read_csv(FSD50K_GT)
    rng = np.random.RandomState(seed)
    if n_clips is not None and len(eval_df) > n_clips:
        sel_idx = rng.choice(len(eval_df), size=n_clips, replace=False)
        eval_df = eval_df.iloc[sel_idx].reset_index(drop=True)
    rows = []
    for _, r in eval_df.iterrows():
        labels = [name_to_idx[x] for x in str(r["labels"]).split(",") if x in name_to_idx]
        abs_path = str(FSD50K_AUDIO / f"{r['fname']}.wav")
        rows.append(dict(fname=r["fname"], abs_path=abs_path,
                         label_set=frozenset(labels)))
    return pd.DataFrame(rows), name_to_idx


def per_class_ap(scores, positives):
    """Compute AP for a single class. scores: [N] floats, positives: [N] bool.

    Standard AP: sum_k Precision_at_k * Δrecall_at_k.
    """
    order = np.argsort(-scores)
    p = positives[order]
    if p.sum() == 0:
        return float('nan')  # no positives → skip in mean
    tp_cum = np.cumsum(p.astype(np.float32))
    rank = np.arange(1, len(p) + 1, dtype=np.float32)
    precision = tp_cum / rank
    ap = float((precision * p).sum() / p.sum())
    return ap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_CLAP_ID)
    ap.add_argument("--n_clips", type=int, default=2000,
                    help="subsample FSD50K eval (None = all 10231)")
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 6, 10])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ranking_csv", required=True)
    ap.add_argument("--top_ks", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--out_csv", default=str(RESULTS_DIR / "validate_fsd50k.csv"))
    ap.add_argument("--clip_len_s", type=float, default=5.0,
                    help="truncate/pad FSD50K clips to this length in seconds (DAS uses ~5s)")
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

    handles = [b[3].register_forward_pre_hook(make_output_pre_hook(b[0])) for b in blocks]

    df_items, name_to_idx = load_fsd50k_items(n_clips=args.n_clips, seed=args.seed)
    print(f"  FSD50K eval: {len(df_items)} clips, {len(name_to_idx)} classes", flush=True)

    sr_target = 48000
    clip_len = int(args.clip_len_s * sr_target)

    @torch.inference_mode()
    def forward(audio_np):
        inp = proc(audios=audio_np, sampling_rate=48000, return_tensors="pt").to(device)
        emb = model.get_audio_features(**inp)[0].detach().float().cpu().numpy()
        return emb / (np.linalg.norm(emb) + 1e-10)

    # 1) Cache wavs (clean + noisy per SNR)
    print("\nCaching wavs...", flush=True)
    wav_clean, wav_noisy = {}, {snr: {} for snr in args.snrs}
    valid_idx, label_sets = [], []
    t0 = time.time()
    for i, r in df_items.iterrows():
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
            valid_idx.append(i)
            label_sets.append(r["label_set"])
        except Exception as e:
            if i < 5: print(f"  [fail {i}]: {type(e).__name__}: {e}", flush=True)

    print(f"  cached {len(valid_idx)} clips, {time.time()-t0:.0f}s", flush=True)

    # 2) Baseline forwards (no ablation)
    print("\nBaseline forwards (no ablation)...", flush=True)
    MultiAblateCtl.active = False
    z_clean = np.zeros((len(valid_idx), 512), dtype=np.float32)
    z_noisy = {snr: np.zeros((len(valid_idx), 512), dtype=np.float32) for snr in args.snrs}
    t1 = time.time()
    for j, i in enumerate(valid_idx):
        z_clean[j] = forward(wav_clean[i])
        for snr in args.snrs:
            z_noisy[snr][j] = forward(wav_noisy[snr][i])
        if (j + 1) % 200 == 0:
            print(f"  baseline {j+1}/{len(valid_idx)} ({time.time()-t1:.0f}s)", flush=True)

    # 3) Build per-class prototypes from CLEAN
    n_classes = len(name_to_idx)
    proto = np.zeros((n_classes, z_clean.shape[1]), dtype=np.float32)
    cnt = np.zeros(n_classes, dtype=np.int32)
    for j, lset in enumerate(label_sets):
        for c in lset:
            proto[c] += z_clean[j]
            cnt[c] += 1
    valid_classes = (cnt > 0)
    proto[valid_classes] /= cnt[valid_classes, None]
    proto[valid_classes] /= (np.linalg.norm(proto[valid_classes], axis=1, keepdims=True) + 1e-10)
    print(f"  prototypes built: {valid_classes.sum()}/{n_classes} classes had ≥1 clip", flush=True)

    # positives matrix [N, C]
    positives = np.zeros((len(valid_idx), n_classes), dtype=bool)
    for j, lset in enumerate(label_sets):
        for c in lset:
            positives[j, c] = True

    def compute_map(z_query):
        """z_query: [N, D]. Returns mAP."""
        scores = z_query @ proto.T  # [N, C]
        aps = []
        for c in range(n_classes):
            if not valid_classes[c]: continue
            ap = per_class_ap(scores[:, c], positives[:, c])
            if not np.isnan(ap): aps.append(ap)
        return float(np.mean(aps))

    # 4) Baseline mAP per SNR
    rows = []
    for snr in args.snrs:
        m = compute_map(z_noisy[snr])
        rows.append(dict(snr=snr, K=0, mAP=m))
        print(f"  baseline SNR={snr:+.0f}: mAP={m*100:.2f}%", flush=True)

    # 5) Per-K ablation sweep
    for K in args.top_ks:
        targets, head_list = make_targets(args.ranking_csv, K, label_to_gidx)
        MultiAblateCtl.targets_by_global_idx = targets
        MultiAblateCtl.active = True
        print(f"\n=== Suppressing top-{K} heads ===", flush=True)
        t2 = time.time()
        z_ab = {snr: np.zeros((len(valid_idx), 512), dtype=np.float32) for snr in args.snrs}
        for j, i in enumerate(valid_idx):
            for snr in args.snrs:
                z_ab[snr][j] = forward(wav_noisy[snr][i])
            if (j + 1) % 200 == 0:
                print(f"  ablate K={K} {j+1}/{len(valid_idx)} ({time.time()-t2:.0f}s)", flush=True)
        MultiAblateCtl.active = False
        for snr in args.snrs:
            m = compute_map(z_ab[snr])
            base = next(r["mAP"] for r in rows if r["K"] == 0 and r["snr"] == snr)
            rows.append(dict(snr=snr, K=K, mAP=m))
            print(f"  K={K} SNR={snr:+.0f}: mAP={m*100:.2f}% (Δ={100*(m-base):+.2f}pt)", flush=True)
        # incremental dump
        pd.DataFrame(rows).to_csv(args.out_csv, index=False)

    for h in handles: h.remove()
    df = pd.DataFrame(rows); df.to_csv(args.out_csv, index=False)
    print(f"\nWrote {args.out_csv}")
    print()
    pivot = df.pivot_table(index="snr", columns="K", values="mAP").reset_index()
    print("=== mAP by SNR × K ===")
    print(pivot.to_string(index=False, float_format="%.4f"))
    print("\n=== Δ mAP vs baseline (K=0) per SNR ===")
    for K in args.top_ks:
        delta = (pivot[K] - pivot[0]).values * 100
        print(f"  K={K:3d}: " + "  ".join([f"SNR={s:+.0f}: {d:+.2f}pt" for s, d in zip(pivot["snr"].values, delta)])
              + f"   mean: {delta.mean():+.2f}pt")


if __name__ == "__main__":
    main()
