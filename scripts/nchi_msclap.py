# -*- coding: utf-8 -*-
"""NCHI on MS-CLAP-2023 (Microsoft CLAP, HTSAT audio tower, different API from LAION).

MS-CLAP-2023 uses the ORIGINAL HTSAT impl (not HuggingFace's port):
  - block.attn (not block.attention)
  - attn.proj (Linear after attn output) (not attn.output.dense)
  - num_heads (not num_attention_heads)

Same head-zero ablation protocol; just different module names.

Two phases:
  1. Head identification on ESC-50 (250 clips, SNR=0, DEMAND noise)
  2. Validation: text-prototype scoring on FSD50K / US8K / GTZAN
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

from dalp_methods import (load_esc50_items, load_us8k_items, load_gtzan_items,
                           load_noise_clip, load_noise_clip_corpus, mix_at_snr,
                           resample_wav, pipeline_corrupt)
from nchi_validate_fsd50k import load_fsd50k_items, per_class_ap


class MSCAblateCtl:
    """Per-head ablation for MS-CLAP HTSAT (attn.proj pre-hook)."""
    active = False
    target_layer_id = -1
    target_head = -1
    targets_by_layer = {}    # for multi-head suppression
    head_dim = 24            # HTSAT-tiny (embed 96): 96/4=192/8=384/16=768/32=24 (NOT 32 = LAION HTSAT-base)


def make_proj_pre_hook(layer_idx):
    """Hook MS-CLAP's block.attn.proj (the output linear). Input is [B, T, n_heads*head_dim]."""
    def hook(module, args):
        if not MSCAblateCtl.active:
            return None
        x = args[0]
        d = MSCAblateCtl.head_dim
        # Single-head mode (head ID phase)
        if MSCAblateCtl.target_layer_id == layer_idx and MSCAblateCtl.target_head >= 0:
            h = MSCAblateCtl.target_head
            x_mod = x.clone()
            x_mod[..., h*d:(h+1)*d] = 0.0
            return (x_mod,) + args[1:]
        # Multi-head mode (validation phase)
        heads = MSCAblateCtl.targets_by_layer.get(layer_idx)
        if heads:
            x_mod = x.clone()
            for h in heads:
                x_mod[..., h*d:(h+1)*d] = 0.0
            return (x_mod,) + args[1:]
        return None
    return hook


def collect_msc_blocks(msc_model):
    """Return list of (global_idx, label, n_heads, proj_module) for each MS-CLAP HTSAT block."""
    enc = msc_model.audio_encoder.base.htsat
    out = []
    g = 0
    for li, stage in enumerate(enc.layers):
        for bi, blk in enumerate(stage.blocks):
            n_heads = blk.attn.num_heads
            out.append((g, f"S{li}B{bi}", n_heads, blk.attn.proj))
            g += 1
    return out


def make_targets(ranking_csv, top_k, label_to_gidx):
    """Read NCHI ranking CSV; return {global_block_idx: [head_indices]} for top_k."""
    df = pd.read_csv(ranking_csv).sort_values("mean_delta", ascending=False).head(top_k)
    targets = {}
    head_list = []
    for _, r in df.iterrows():
        g = label_to_gidx[r["layer"]]
        targets.setdefault(g, []).append(int(r["head"]))
        head_list.append((r["layer"], int(r["head"])))
    return targets, head_list


def setup_msclap(device):
    """Load MS-CLAP-2023, register hooks on all attn.proj modules."""
    from msclap import CLAP
    print("Loading MS-CLAP-2023 (HTSAT audio tower)...", flush=True)
    msc = CLAP(version="2023", use_cuda=(device == "cuda:0"))
    blocks = collect_msc_blocks(msc.clap)
    print(f"  HTSAT blocks: {[(l, n) for _, l, n, _ in blocks]}", flush=True)
    handles = [b[3].register_forward_pre_hook(make_proj_pre_hook(b[0])) for b in blocks]
    label_to_gidx = {b[1]: b[0] for b in blocks}
    return msc, blocks, handles, label_to_gidx


def get_audio_emb_msc(msc, audio_np_or_paths):
    """Get MS-CLAP audio embedding. Accept either numpy waveform array or list of file paths."""
    import soundfile as sf
    import tempfile
    # MS-CLAP's get_audio_embeddings_per_batch expects file paths. Write to tmp wav.
    if isinstance(audio_np_or_paths, np.ndarray):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        sf.write(tmp_path, audio_np_or_paths, 44100)  # MS-CLAP uses 44.1 kHz
        try:
            emb = msc.get_audio_embeddings([tmp_path]).detach().float().cpu().numpy()[0]
        finally:
            os.unlink(tmp_path)
        return emb / (np.linalg.norm(emb) + 1e-10)
    else:
        embs = msc.get_audio_embeddings(audio_np_or_paths).detach().float().cpu().numpy()
        return embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10)


def get_text_proto_msc(msc, class_names, prompt_template):
    texts = [prompt_template.format(c) for c in class_names]
    tf = msc.get_text_embeddings(texts).detach().float().cpu().numpy()
    return tf / (np.linalg.norm(tf, axis=1, keepdims=True) + 1e-10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["probe", "validate"])
    ap.add_argument("--dataset", default="esc50", choices=["esc50", "us8k", "fsd50k", "gtzan", "cremad", "nsynth", "esc50ho"])
    ap.add_argument("--n_per_class", type=int, default=5, help="for esc50/us8k/gtzan")
    ap.add_argument("--n_clips", type=int, default=1000, help="for fsd50k subsample")
    ap.add_argument("--snr_db", type=float, default=0.0, help="for probe mode")
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 6, 10], help="for validate mode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ranking_csv", default=None, help="required for validate mode")
    ap.add_argument("--top_ks", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--prompt_template", default="the sound of {}")
    ap.add_argument("--test_noise", default="demand", choices=["demand", "musan", "tau", "gaussian", "babble", "music"],
                    help="noise corpus for TEST clips in validate mode (head-ID stays DEMAND-calibrated)")
    ap.add_argument("--pipeline_corrupt", default="none",
                    choices=["none", "mulaw", "lowpass4k", "clip", "alias8k"],
                    help="degrade the WHOLE input pipeline (clean reference included)")
    ap.add_argument("--objective", default="audio", choices=["audio", "margin"],
                    help="probe calibration objective (probe mode only)")
    ap.add_argument("--tau", type=float, default=0.05, help="margin temperature")
    ap.add_argument("--out_csv_centered", default=None,
                    help="probe mode: also write the centered unimodal ranking, Delta (r_i - r_bar) . z, where "
                         "r_bar = mean of the calibration references (no labels, no test items); as in nchi_glap.py")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    import torch
    torch.backends.cudnn.enabled = False
    import soundfile as sf
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    msc, blocks, handles, label_to_gidx = setup_msclap(device)
    MSCAblateCtl.head_dim = 24  # HTSAT-tiny head_dim (was wrongly 32 = LAION HTSAT-base; caused misaligned head slices)

    sr_target = 44100  # MS-CLAP native rate

    @torch.inference_mode()
    def forward(audio_np):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        sf.write(tmp_path, audio_np, sr_target)
        try:
            emb = msc.get_audio_embeddings([tmp_path])
            emb_np = emb.detach().float().cpu().numpy()[0]
        finally:
            os.unlink(tmp_path)
        return emb_np / (np.linalg.norm(emb_np) + 1e-10)

    # margin helper (eval-aligned, distractor-aware): tau INSIDE logsumexp over ALL classes
    def margin(z, y, text_proto, tau):
        sims = text_proto @ z
        a = sims / tau
        amax = a.max()
        lse = amax + np.log(np.exp(a - amax).sum())
        return float(a[y] - lse)

    # ========== PROBE MODE ==========
    if args.mode == "probe":
        items = load_esc50_items(n_per_class=args.n_per_class, seed=args.seed)
        clip_len = sr_target * 5
        print(f"\nProbe on ESC-50 (n={len(items)}, SNR={args.snr_db}, objective={args.objective})...", flush=True)

        # text prototypes for margin objective
        text_proto = None
        if args.objective == "margin":
            meta = pd.read_csv(PROJECT_ROOT / "data" / "ESC-50-master" / "meta" / "esc50.csv")
            cls_names = meta.sort_values("target")["category"].drop_duplicates().tolist()
            cls_pretty = [n.replace("_", " ").lower() for n in cls_names]
            print(f"Encoding {len(cls_pretty)} ESC-50 text prototypes (margin, tau={args.tau})...", flush=True)
            text_proto = get_text_proto_msc(msc, cls_pretty, args.prompt_template)
            print(f"  text proto: {text_proto.shape}", flush=True)

        # 1) Baseline clean + noisy embeddings
        MSCAblateCtl.active = False
        clean_embs, noisy_embs, wavs_noisy, true_class, base_margin = [], [], [], [], []
        t0 = time.time()
        for i, r in items.iterrows():
            try:
                wav, sr = sf.read(r["abs_path"])
                if wav.ndim > 1: wav = wav.mean(axis=1)
                if sr != sr_target:
                    wav = resample_wav(wav, sr, sr_target)
                if len(wav) < clip_len:
                    wav = np.tile(wav, clip_len // len(wav) + 1)[:clip_len]
                else:
                    wav = wav[:clip_len]
                wav = wav.astype(np.float32)
                seed_id = (args.seed * 7919 + i * 31) % (2**31 - 1)
                noise = load_noise_clip(clip_len, np.random.RandomState(seed_id), sr=sr_target)
                noisy = mix_at_snr(wav, noise, args.snr_db)
                if args.pipeline_corrupt != "none":
                    wav = pipeline_corrupt(wav, args.pipeline_corrupt, sr_target)
                    noisy = pipeline_corrupt(noisy, args.pipeline_corrupt, sr_target)
                ec = forward(wav); en = forward(noisy)
                clean_embs.append(ec); noisy_embs.append(en); wavs_noisy.append(noisy)
                ct = int(r["target"]); true_class.append(ct)
                base_margin.append(margin(en, ct, text_proto, args.tau) if text_proto is not None else np.nan)
            except Exception as e:
                clean_embs.append(None); noisy_embs.append(None); wavs_noisy.append(None)
                true_class.append(-1); base_margin.append(np.nan)
                if i < 5: print(f"  [fail {i}]: {type(e).__name__}: {e}", flush=True)
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)

        valid = [i for i in range(len(items)) if clean_embs[i] is not None]
        base_cos = np.array([float((clean_embs[i] * noisy_embs[i]).sum()) for i in valid])
        base_margin_arr = np.array(base_margin)
        base_cos_full = float(base_cos.mean())
        print(f"  Valid {len(valid)}/{len(items)}; baseline cos(clean,noisy)={base_cos.mean():.4f}", flush=True)
        if args.objective == "margin":
            print(f"  baseline mean margin = {np.nanmean(base_margin_arr[valid]):.4f}", flush=True)

        # 2) Per-head ablation
        total = sum(n_h for _, _, n_h, _ in blocks)
        print(f"\nPer-head ablation: {total} heads × {len(valid)} clips (objective={args.objective})", flush=True)
        rows, t1 = [], time.time()
        n_done = 0
        if args.out_csv_centered:
            Rv = np.stack([clean_embs[i] for i in valid]).astype(np.float64)
            r_bar = Rv.mean(0); Rc = Rv - r_bar
            base_cen = (Rc * np.stack([noisy_embs[i] for i in valid]).astype(np.float64)).sum(1)
            rows_cen = []
        for g_idx, label, n_heads, _ in blocks:
            MSCAblateCtl.target_layer_id = g_idx
            for h in range(n_heads):
                MSCAblateCtl.target_head = h
                MSCAblateCtl.active = True
                score_ab = np.full(len(valid), np.nan, dtype=np.float64)
                cen_ab = np.full(len(valid), np.nan, dtype=np.float64)
                for vi, i in enumerate(valid):
                    try:
                        z_ab = forward(wavs_noisy[i])
                        if args.out_csv_centered:
                            cen_ab[vi] = float(Rc[vi] @ z_ab.astype(np.float64)) - base_cen[vi]
                        if args.objective == "margin":
                            score_ab[vi] = margin(z_ab, true_class[i], text_proto, args.tau)
                        else:
                            score_ab[vi] = float((clean_embs[i] * z_ab).sum())
                    except Exception:
                        score_ab[vi] = np.nan
                MSCAblateCtl.active = False
                mask = ~np.isnan(score_ab)
                base_v = base_margin_arr[valid] if args.objective == "margin" else base_cos
                delta = score_ab[mask] - base_v[mask]
                rows.append(dict(layer=label, head=h, global_block=g_idx, n=int(mask.sum()),
                                 mean_delta=float(delta.mean()),
                                 sem_delta=float(delta.std() / np.sqrt(max(1, len(delta)))),
                                 base_cos=base_cos_full,
                                 ablate_score=float(score_ab[mask].mean())))
                if args.out_csv_centered:
                    cm = ~np.isnan(cen_ab)
                    rows_cen.append(dict(layer=label, head=h, global_block=g_idx, n=int(cm.sum()),
                                         mean_delta=float(cen_ab[cm].mean()),
                                         sem_delta=float(cen_ab[cm].std() / np.sqrt(max(1, cm.sum())))))
                n_done += 1
                if n_done % 16 == 0:
                    el = time.time() - t1
                    print(f"  ablations {n_done}/{total}  elapsed {el:.0f}s  ({el/n_done:.2f}s/head)", flush=True)
                    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
        MSCAblateCtl.active = False
        MSCAblateCtl.target_head = -1
        for h in handles: h.remove()
        df = pd.DataFrame(rows); df.to_csv(args.out_csv, index=False)
        print(f"\nWrote {args.out_csv}")
        if args.out_csv_centered:
            pd.DataFrame(rows_cen).to_csv(args.out_csv_centered, index=False)
            np.save(str(Path(args.out_csv_centered).with_suffix(".rbar.npy")), r_bar)
            print(f"Wrote centered ranking -> {args.out_csv_centered}", flush=True)
        df["t_stat"] = df.mean_delta / (df.sem_delta + 1e-10)
        print(f"sig noise-channel: {((df.mean_delta > 0) & (df.t_stat > 2)).sum()}")
        print(f"sig signal heads:  {((df.mean_delta < 0) & (df.t_stat < -2)).sum()}")
        print("\nTop 15 noise-channel heads:")
        print(df.sort_values("mean_delta", ascending=False).head(15)[["layer","head","mean_delta","sem_delta"]].to_string(index=False, float_format="%+.5f"))
        return

    # ========== VALIDATE MODE ==========
    assert args.ranking_csv, "--ranking_csv required for validate mode"

    # Load eval data + class info
    if args.dataset == "fsd50k":
        df_items, name_to_idx = load_fsd50k_items(n_clips=args.n_clips, seed=args.seed)
        class_names_raw = sorted(name_to_idx.keys(), key=lambda k: name_to_idx[k])
        class_names_pretty = [n.replace("_", " ").lower() for n in class_names_raw]
        n_classes = len(class_names_raw)
        is_multilabel = True
        items_iter = [(i, r) for i, r in df_items.iterrows()]
        positives_idx = [list(r["label_set"]) for _, r in df_items.iterrows()]
    elif args.dataset == "us8k":
        items_df = load_us8k_items(n_per_class=args.n_per_class, seed=args.seed)
        class_names_raw = items_df.drop_duplicates("target").sort_values("target")["category"].tolist()
        class_names_pretty = [n.replace("_", " ").lower() for n in class_names_raw]
        n_classes = len(class_names_raw); is_multilabel = False
        items_iter = [(i, r) for i, r in items_df.iterrows()]
        positives_idx = [[int(r["target"])] for _, r in items_df.iterrows()]
    elif args.dataset in ("gtzan", "cremad", "nsynth", "esc50ho"):
        from dalp_methods import load_cremad_items, load_nsynth_items, load_esc50_heldout
        loader = {"gtzan": load_gtzan_items, "cremad": load_cremad_items,
                  "nsynth": load_nsynth_items, "esc50ho": load_esc50_heldout}[args.dataset]
        items_df = loader(n_per_class=args.n_per_class, seed=args.seed)
        class_names_raw = items_df.drop_duplicates("target").sort_values("target")["category"].tolist()
        class_names_pretty = [n.replace("_", " ").lower() for n in class_names_raw]
        n_classes = len(class_names_raw); is_multilabel = False
        items_iter = [(i, r) for i, r in items_df.iterrows()]
        positives_idx = [[int(r["target"])] for _, r in items_df.iterrows()]
    else:  # esc50
        items_df = load_esc50_items(n_per_class=args.n_per_class, seed=args.seed)
        meta = pd.read_csv(PROJECT_ROOT / "data" / "ESC-50-master" / "meta" / "esc50.csv")
        class_names_raw = meta.sort_values("target")["category"].drop_duplicates().tolist()
        class_names_pretty = [n.replace("_", " ").lower() for n in class_names_raw]
        n_classes = len(class_names_raw); is_multilabel = False
        items_iter = [(i, r) for i, r in items_df.iterrows()]
        positives_idx = [[int(r["target"])] for _, r in items_df.iterrows()]
    print(f"  {args.dataset}: {len(items_iter)} clips, {n_classes} classes, multilabel={is_multilabel}", flush=True)

    # Build text prototypes
    print(f"\nEncoding text prototypes ('{args.prompt_template}')...", flush=True)
    text_proto = get_text_proto_msc(msc, class_names_pretty, args.prompt_template)
    print(f"  text proto shape: {text_proto.shape}", flush=True)

    # Cache audio
    clip_len = sr_target * 5
    print("\nCaching audio + noise...", flush=True)
    wav_clean, wav_noisy = {}, {snr: {} for snr in args.snrs}
    valid_idx, positives_list = [], []
    t0 = time.time()
    for j, (i, r) in enumerate(items_iter):
        try:
            wav, sr = sf.read(r["abs_path"])
            if wav.ndim > 1: wav = wav.mean(axis=1)
            if sr != sr_target:
                wav = resample_wav(wav, sr, sr_target)
            if len(wav) < clip_len:
                wav = np.tile(wav, clip_len // len(wav) + 1)[:clip_len]
            else:
                wav = wav[:clip_len]
            wav = wav.astype(np.float32)
            wav_clean[i] = wav
            for snr in args.snrs:
                seed_id = (args.seed * 7919 + int(round(snr * 1000)) + i * 31) % (2**31 - 1)
                noise = load_noise_clip_corpus(args.test_noise, clip_len, np.random.RandomState(seed_id), sr=sr_target)
                wav_noisy[snr][i] = mix_at_snr(wav, noise, snr)
            valid_idx.append(i); positives_list.append(positives_idx[j])
        except Exception as e:
            if j < 3: print(f"  [fail {i}]: {type(e).__name__}: {e}", flush=True)
        if (j + 1) % 200 == 0:
            print(f"  cached {j+1}/{len(items_iter)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"  cached {len(valid_idx)} clips, {time.time()-t0:.0f}s", flush=True)

    # Build positives matrix
    positives = np.zeros((len(valid_idx), n_classes), dtype=bool)
    label_idx_single = np.zeros(len(valid_idx), dtype=int)
    for j, pl in enumerate(positives_list):
        for c in pl: positives[j, c] = True
        if not is_multilabel: label_idx_single[j] = pl[0]

    def score_to_metric(z_arr):
        z_arr = z_arr / (np.linalg.norm(z_arr, axis=1, keepdims=True) + 1e-10)
        sims = z_arr @ text_proto.T
        if is_multilabel:
            aps = []
            for c in range(n_classes):
                if not positives[:, c].any(): continue
                ap = per_class_ap(sims[:, c], positives[:, c])
                if not np.isnan(ap): aps.append(ap)
            return float(np.mean(aps))
        else:
            pred = np.argmax(sims, axis=1)
            return float((pred == label_idx_single).mean())

    # Baseline (no ablation)
    print("\nBaseline forwards (no NCHI)...", flush=True)
    MSCAblateCtl.active = False
    MSCAblateCtl.target_head = -1
    MSCAblateCtl.targets_by_layer = {}
    z_base = {snr: np.zeros((len(valid_idx), 1024), dtype=np.float32) for snr in args.snrs}
    t1 = time.time()
    for j, i in enumerate(valid_idx):
        for snr in args.snrs:
            emb = forward(wav_noisy[snr][i])
            if z_base[snr].shape[1] != emb.shape[0]:
                # Resize on first observation
                D = emb.shape[0]
                for s in args.snrs:
                    z_base[s] = np.zeros((len(valid_idx), D), dtype=np.float32)
            z_base[snr][j] = emb
        if (j + 1) % 200 == 0:
            print(f"  baseline {j+1}/{len(valid_idx)} ({time.time()-t1:.0f}s)", flush=True)
    metric_name = "mAP" if is_multilabel else "acc"
    rows = []
    for snr in args.snrs:
        m = score_to_metric(z_base[snr])
        rows.append(dict(snr=snr, K=0, metric=m))
        print(f"  baseline SNR={snr:+.0f}: {metric_name}={m*100:.2f}%", flush=True)

    # K sweep
    for K in args.top_ks:
        targets, head_list = make_targets(args.ranking_csv, K, label_to_gidx)
        MSCAblateCtl.targets_by_layer = targets
        MSCAblateCtl.active = True
        MSCAblateCtl.target_head = -1
        print(f"\n=== Suppressing top-{K} heads ===", flush=True)
        t2 = time.time()
        z_ab = {snr: np.zeros_like(z_base[snr]) for snr in args.snrs}
        for j, i in enumerate(valid_idx):
            for snr in args.snrs:
                z_ab[snr][j] = forward(wav_noisy[snr][i])
            if (j + 1) % 200 == 0:
                print(f"  ablate K={K} {j+1}/{len(valid_idx)} ({time.time()-t2:.0f}s)", flush=True)
        MSCAblateCtl.active = False
        MSCAblateCtl.targets_by_layer = {}
        for snr in args.snrs:
            m = score_to_metric(z_ab[snr])
            base = next(r["metric"] for r in rows if r["K"] == 0 and r["snr"] == snr)
            rows.append(dict(snr=snr, K=K, metric=m))
            print(f"  K={K} SNR={snr:+.0f}: {metric_name}={m*100:.2f}% (Δ={100*(m-base):+.2f}pt)", flush=True)
        pd.DataFrame(rows).to_csv(args.out_csv, index=False)

    for h in handles: h.remove()
    df = pd.DataFrame(rows); df.to_csv(args.out_csv, index=False)
    print(f"\nWrote {args.out_csv}")
    pivot = df.pivot_table(index="snr", columns="K", values="metric").reset_index()
    print(f"\n=== {metric_name} by SNR × K ===")
    print(pivot.to_string(index=False, float_format="%.4f"))
    print(f"\n=== Δ {metric_name} vs baseline per SNR ===")
    for K in args.top_ks:
        delta = (pivot[K] - pivot[0]).values * 100
        print(f"  K={K:3d}: " + "  ".join([f"SNR={s:+.0f}: {d:+.2f}pt" for s, d in zip(pivot["snr"].values, delta)])
              + f"   mean: {delta.mean():+.2f}pt")


if __name__ == "__main__":
    main()
