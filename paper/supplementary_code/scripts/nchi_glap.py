# -*- coding: utf-8 -*-
"""NCHI on GLAP (Xiaomi Dasheng tower + SONAR text, 16kHz).

GLAP architecture:
  - audio_encoder.model = Dasheng (12 transformer blocks, 12 heads, 64-dim/head, 768 hidden)
  - audio_proj: projects 768 → 1024 (shared text-audio space)
  - text_encoder: SONAR multilingual; text_proj: → 1024

Hook target: m_impl.audio_encoder.model.blocks[layer].attn.proj (pre-linear input).
Total heads: 12 * 12 = 144.

Architecture is uniform ViT-style (not swin/hierarchical like HTSAT).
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
                           load_cremad_items, load_nsynth_items, load_esc50_heldout,
                           load_noise_clip, load_noise_clip_corpus, mix_at_snr, make_reverb,
                           resample_wav, pipeline_corrupt)
from nchi_validate_fsd50k import load_fsd50k_items, per_class_ap
from nchi_scores import classification_score


class GLAPAblateCtl:
    active = False
    target_layer_id = -1
    target_head = -1
    targets_by_layer = {}
    head_dim = 64


def make_proj_pre_hook(layer_idx):
    def hook(module, args):
        if not GLAPAblateCtl.active: return None
        x = args[0]
        d = GLAPAblateCtl.head_dim
        if GLAPAblateCtl.target_layer_id == layer_idx and GLAPAblateCtl.target_head >= 0:
            h = GLAPAblateCtl.target_head
            x_mod = x.clone()
            x_mod[..., h*d:(h+1)*d] = 0.0
            return (x_mod,) + args[1:]
        heads = GLAPAblateCtl.targets_by_layer.get(layer_idx)
        if heads:
            x_mod = x.clone()
            for h in heads:
                x_mod[..., h*d:(h+1)*d] = 0.0
            return (x_mod,) + args[1:]
        return None
    return hook


def collect_glap_blocks(m_impl):
    blocks = m_impl.audio_encoder.model.blocks
    out = []
    for i, blk in enumerate(blocks):
        n_heads = blk.attn.num_heads
        out.append((i, f"L{i}", n_heads, blk.attn.proj))
    return out


def make_targets(ranking_csv, top_k, label_to_gidx):
    df = pd.read_csv(ranking_csv).sort_values("mean_delta", ascending=False).head(top_k)
    targets = {}; head_list = []
    for _, r in df.iterrows():
        g = label_to_gidx[r["layer"]]
        targets.setdefault(g, []).append(int(r["head"]))
        head_list.append((r["layer"], int(r["head"])))
    return targets, head_list


def setup_glap(device, on_cpu=False):
    from glap_model.pretrained.pretrained import glap_inference
    print("Loading GLAP-inference...", flush=True)
    m = glap_inference()
    if not on_cpu:
        m = m.to(device)
    m = m.eval()
    m_impl = m.model_impl
    blocks = collect_glap_blocks(m_impl)
    handles = [b[3].register_forward_pre_hook(make_proj_pre_hook(b[0])) for b in blocks]
    label_to_gidx = {b[1]: b[0] for b in blocks}
    print(f"  Dasheng blocks: 12 (uniform), heads/block: 12, head_dim: 64, total: {sum(n for _,_,n,_ in blocks)}", flush=True)
    return m, m_impl, blocks, handles, label_to_gidx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["probe", "validate", "mechanism", "reverb"])
    ap.add_argument("--dataset", default="esc50", choices=["esc50", "us8k", "fsd50k", "gtzan", "cremad", "nsynth", "esc50ho"])
    ap.add_argument("--rt60s", type=float, nargs="+", default=[0.0, 0.3, 0.6, 0.9], help="reverb mode: RT60 sweep")
    ap.add_argument("--n_per_class", type=int, default=5)
    ap.add_argument("--probe_items_json", default=None,
                    help="probe mode: JSON {classes, items:[{abs_path,filename,target}]} replacing the ESC-50 "
                         "calibration items and class prototypes (amendment 2, R6 oracle ranking)")
    ap.add_argument("--cal_clip_ids", default=None,
                    help="optional JSON list of ESC-50 filenames; reuse across score definitions")
    ap.add_argument("--save_cal_clip_ids", default=None,
                    help="write selected ESC-50 filenames as JSON")
    ap.add_argument("--n_clips", type=int, default=1000)
    ap.add_argument("--snr_db", type=float, default=0.0)
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 6, 10])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ranking_csv", default=None)
    ap.add_argument("--top_ks", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--prompt_template", default="the sound of {}")
    ap.add_argument("--test_noise", default="demand", choices=["demand", "musan", "tau", "gaussian", "babble", "music"],
                    help="noise corpus for TEST clips in validate mode (head-ID stays DEMAND-calibrated)")
    ap.add_argument("--noise", default="demand",
                    help="calibration additive-noise corpus: demand|musan|babble|gaussian|music|mix")
    ap.add_argument("--objective", default="audio", choices=["audio", "margin", "margin_pseudo"],
                    help="probe calibration objective: audio-self-consistency or discriminative text margin")
    ap.add_argument("--score_kind", default="top1_margin",
                    choices=["top1_margin", "true_class_logprob"],
                    help="classification diagnostic; true_class_logprob reproduces historical rankings")
    ap.add_argument("--tau", type=float, default=0.05, help="temperature for classification score")
    ap.add_argument("--pipeline_corrupt", default="none", choices=["none", "mulaw", "lowpass4k", "clip", "alias8k"],
                    help="degrade the WHOLE input pipeline (probe mode) — corruption-necessity experiment")
    ap.add_argument("--corrupt_reference", default="both", choices=["both", "noisy_only"],
                    help="MECHANISM TEST: 'noisy_only' keeps the clean REFERENCE through the clean pipeline "
                         "(tests whether unimodal-consistency fails because its reference is corrupted)")
    ap.add_argument("--dump_npz", default=None,
                    help="probe mode: also save clean/noisy/per-head-ablated embeddings (float16) for offline scoring")
    ap.add_argument("--out_csv_centered", default=None,
                    help="probe mode: also write the centered unimodal ranking, Delta (r_i - r_bar) . z, where "
                         "r_bar = mean of the calibration references (no labels, no test items)")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    import torch
    torch.backends.cudnn.enabled = False
    import soundfile as sf

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # Workaround for SONAR text encoder CPU/CUDA mismatch:
    #   - Load model on CPU
    #   - Encode text prototypes on CPU (one-time)
    #   - Then move ONLY the audio encoder + audio_proj to CUDA
    m, m_impl, blocks, handles, label_to_gidx = setup_glap(device, on_cpu=True)
    GLAPAblateCtl.head_dim = 64

    sr_target = 16000   # Dasheng/GLAP native

    @torch.inference_mode()
    def forward_audio(wav_np):
        t = torch.tensor(wav_np, dtype=torch.float32, device=device).unsqueeze(0)
        emb = m_impl.encode_audio(t)
        e = emb[0].detach().float().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-10)

    @torch.inference_mode()
    def forward_audio_batch(wav_list, bs=64):
        """Batched, L2-normed GLAP audio embeddings [N,d] (uniform-length clips) — GPU-saturating."""
        out = []
        for s in range(0, len(wav_list), bs):
            t = torch.tensor(np.stack(wav_list[s:s+bs]), dtype=torch.float32, device=device)
            emb = m_impl.encode_audio(t).detach().float().cpu().numpy()
            out.append(emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10))
        return np.concatenate(out, 0)

    @torch.inference_mode()
    def forward_text(texts):
        # Run text encoder on CPU (SONAR has cpu-anchored token tensors)
        emb = m_impl.encode_text(texts, device=torch.device("cpu"))
        e = emb.detach().float().cpu().numpy()
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-10)

    # After text encoding, move only the audio side to GPU
    def move_audio_to_gpu():
        m_impl.audio_encoder.to(device)
        m_impl.audio_proj.to(device)

    # ==================== MECHANISM MODE ====================
    # Does NCHI restore the discriminative MARGIN (not clean-noisy consistency)? Replicates the
    # music+speech finding on GLAP: per ESC-50 clip @ DEMAND 0dB, compare vanilla vs top-K NCHI.
    if args.mode == "mechanism":
        assert args.ranking_csv
        items = load_esc50_items(n_per_class=args.n_per_class, seed=args.seed)
        clip_len = sr_target * 5
        meta = pd.read_csv(PROJECT_ROOT / "data" / "ESC-50-master" / "meta" / "esc50.csv")
        cls_names = meta.sort_values("target")["category"].drop_duplicates().tolist()
        cls_pretty = [n.replace("_", " ").lower() for n in cls_names]
        c2i = {c: i for i, c in enumerate(cls_names)}
        text_proto = forward_text([args.prompt_template.format(c) for c in cls_pretty])  # CPU
        move_audio_to_gpu()
        K = args.top_ks[0]
        targets, _ = make_targets(args.ranking_csv, K, label_to_gidx)

        def emb_audio(wav, ablate):
            GLAPAblateCtl.target_head = -1
            GLAPAblateCtl.targets_by_layer = targets if ablate else {}
            GLAPAblateCtl.active = ablate
            z = forward_audio(wav)
            GLAPAblateCtl.active = False
            return z

        dm, dc, up = [], [], []
        for j, (_, r) in enumerate(items.iterrows()):
            try:
                wav, s = sf.read(r["abs_path"]); wav = wav.mean(axis=1) if wav.ndim > 1 else wav
                if s != sr_target:
                    wav = resample_wav(wav, s, sr_target)
                wav = (np.tile(wav, clip_len // len(wav) + 1)[:clip_len] if len(wav) < clip_len else wav[:clip_len]).astype(np.float32)
                nz = load_noise_clip(clip_len, np.random.RandomState(j * 31), sr=sr_target)
                noisy = mix_at_snr(wav, nz, 0.0); y = c2i[r["category"]]
                zc = emb_audio(wav, False); zv = emb_audio(noisy, False); zn = emb_audio(noisy, True)
                mv = classification_score(zv, y, text_proto, args.tau, args.score_kind); mn = classification_score(zn, y, text_proto, args.tau, args.score_kind)
                dm.append(mn - mv); dc.append(float(zc @ zn) - float(zc @ zv)); up.append(mn > mv)
            except Exception as e:
                if j < 5: print(f"  [fail {j}] {type(e).__name__}: {e}", flush=True)
        dm, dc = np.array(dm), np.array(dc)
        print(f"\n=== GLAP MECHANISM (K={K}, DEMAND@0dB, n={len(dm)}) ===")
        print(f"  Δ margin (NCHI-vanilla):      {dm.mean():+.4f}   ({np.mean(up)*100:.0f}% clips up)")
        print(f"  Δ consistency cos(clean,·):   {dc.mean():+.4f}")
        pd.DataFrame(dict(d_margin=dm, d_consistency=dc)).to_csv(args.out_csv, index=False)
        print(f"Wrote {args.out_csv}")
        return

    # ==================== REVERB MODE ====================
    # NCHI under reverberation (non-additive corruption); heads stay additive-noise-calibrated.
    if args.mode == "reverb":
        assert args.ranking_csv
        if args.dataset == "us8k": items = load_us8k_items(n_per_class=args.n_per_class, seed=args.seed)
        elif args.dataset == "gtzan": items = load_gtzan_items(n_per_class=args.n_per_class, seed=args.seed)
        else: items = load_esc50_items(n_per_class=args.n_per_class, seed=args.seed)
        if args.dataset == "esc50":
            meta = pd.read_csv(PROJECT_ROOT / "data" / "ESC-50-master" / "meta" / "esc50.csv")
            classes = meta.sort_values("target")["category"].drop_duplicates().tolist()
        else:
            classes = items.drop_duplicates("target").sort_values("target")["category"].tolist()
        pretty = [c.replace("_", " ").lower() for c in classes]; c2i = {c: i for i, c in enumerate(classes)}
        text_proto = forward_text([args.prompt_template.format(c) for c in pretty])  # CPU
        move_audio_to_gpu()
        clip_len = sr_target * 5
        wav_rev = {rt: {} for rt in args.rt60s}; valid = []; lab = []
        for j, (_, r) in enumerate(items.iterrows()):
            try:
                w, s = sf.read(r["abs_path"]); w = w.mean(axis=1) if w.ndim > 1 else w
                if s != sr_target:
                    w = resample_wav(w, s, sr_target)
                w = (np.tile(w, clip_len // len(w) + 1)[:clip_len] if len(w) < clip_len else w[:clip_len]).astype(np.float32)
                for rt60 in args.rt60s:
                    sid = (args.seed * 7919 + int(rt60 * 1000) + j * 31) % (2**31 - 1)
                    wav_rev[rt60][j] = make_reverb(w, rt60, sr=sr_target, rng=np.random.RandomState(sid))
                valid.append(j); lab.append(c2i[r["category"]])
            except Exception as e:
                if j < 5: print(f"  [fail {j}] {type(e).__name__}: {e}", flush=True)
        lab = np.array(lab); print(f"  cached {len(valid)} clips", flush=True)

        def emb_r(wav, ablate, targets):
            GLAPAblateCtl.target_head = -1
            GLAPAblateCtl.targets_by_layer = targets if ablate else {}
            GLAPAblateCtl.active = ablate
            z = forward_audio(wav); GLAPAblateCtl.active = False; return z

        rows = []
        for rt60 in args.rt60s:
            Zv = np.stack([emb_r(wav_rev[rt60][j], False, None) for j in valid])
            base = float((np.argmax(Zv @ text_proto.T, 1) == lab).mean()); rows.append(dict(rt60=rt60, K=0, metric=base))
            line = f"  RT60={rt60:.1f} | base {base*100:.2f}"
            for K in args.top_ks:
                targets, _ = make_targets(args.ranking_csv, K, label_to_gidx)
                Zn = np.stack([emb_r(wav_rev[rt60][j], True, targets) for j in valid])
                a = float((np.argmax(Zn @ text_proto.T, 1) == lab).mean()); rows.append(dict(rt60=rt60, K=K, metric=a))
                line += f" | K{K} {a*100:.2f}({(a-base)*100:+.2f})"
            print(line, flush=True)
        pd.DataFrame(rows).to_csv(args.out_csv, index=False)
        b = pd.DataFrame(rows); base = b[b.K == 0].set_index("rt60")["metric"]; wet = [rt for rt in args.rt60s if rt > 1e-3]
        print(f"\nWrote {args.out_csv}\n=== Δ vs no-ablation (mean over wet RT60) ===")
        for K in args.top_ks:
            d = b[b.K == K].set_index("rt60")["metric"]; print(f"  K={K:>3d}: {np.mean([(d[rt]-base[rt])*100 for rt in wet]):+.2f}pt")
        return

    # ==================== PROBE MODE ====================
    if args.mode == "probe":
        items = load_esc50_items(n_per_class=args.n_per_class, seed=args.seed)
        probe_js = None
        if args.probe_items_json:
            import json
            probe_js = json.loads(Path(args.probe_items_json).read_text())
            items = pd.DataFrame(probe_js["items"])
        if args.cal_clip_ids:
            import json
            selected = json.loads(Path(args.cal_clip_ids).read_text())
            lookup = {name: order for order, name in enumerate(selected)}
            items = items[items["filename"].isin(lookup)].copy()
            items["_order"] = items["filename"].map(lookup)
            items = items.sort_values("_order").drop(columns="_order").reset_index(drop=True)
            if len(items) != len(selected):
                missing = sorted(set(selected) - set(items["filename"]))
                raise ValueError(f"calibration clip IDs unavailable under current loader: {missing[:5]}")
        if args.save_cal_clip_ids:
            import json
            Path(args.save_cal_clip_ids).write_text(json.dumps(items["filename"].tolist(), indent=2))
        clip_len = sr_target * 5

        # For margin objective: encode ESC-50 text prototypes on CPU FIRST, then move audio to GPU
        text_proto = None
        if args.objective in ("margin", "margin_pseudo"):
            meta = pd.read_csv(PROJECT_ROOT / "data" / "ESC-50-master" / "meta" / "esc50.csv")
            cls_names = meta.sort_values("target")["category"].drop_duplicates().tolist()
            cls_pretty = [n.replace("_", " ").lower() for n in cls_names]
            if probe_js is not None:
                cls_pretty = probe_js["classes"]
            texts = [args.prompt_template.format(c) for c in cls_pretty]
            print(f"\nEncoding {len(texts)} ESC-50 text prototypes (margin objective, tau={args.tau})...", flush=True)
            text_proto = forward_text(texts)  # CPU
            print(f"  text proto: {text_proto.shape}", flush=True)
        # Now audio side to GPU
        move_audio_to_gpu()
        print(f"\nProbe on ESC-50 n={len(items)}, SNR={args.snr_db}, objective={args.objective}...", flush=True)

        GLAPAblateCtl.active = False
        clean_embs, noisy_embs, wavs_noisy, true_class = [], [], [], []
        base_margin = []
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
                noise = load_noise_clip_corpus(args.noise, clip_len, np.random.RandomState((args.seed*7919 + i*31) % (2**31-1)), sr=sr_target)
                noisy = mix_at_snr(wav, noise, args.snr_db)
                # pipeline corruption: everything the encoder sees passes through the degraded chain
                # (mechanism test: corrupt_reference=noisy_only exempts the clean REFERENCE)
                if args.corrupt_reference == "both":
                    wav = pipeline_corrupt(wav, args.pipeline_corrupt, sr_target)
                noisy = pipeline_corrupt(noisy, args.pipeline_corrupt, sr_target)
                ec = forward_audio(wav); en = forward_audio(noisy)
                clean_embs.append(ec); noisy_embs.append(en); wavs_noisy.append(noisy)
                ct = int(r["target"])
                if args.objective == "margin_pseudo":                 # label-free: model's own prediction
                    ct = int(np.argmax(text_proto @ en))
                true_class.append(ct)
                base_margin.append(classification_score(en, ct, text_proto, args.tau, args.score_kind) if text_proto is not None else np.nan)
            except Exception as e:
                clean_embs.append(None); noisy_embs.append(None); wavs_noisy.append(None)
                true_class.append(-1); base_margin.append(np.nan)
                if i < 5: print(f"  [fail {i}]: {type(e).__name__}: {e}", flush=True)
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)

        valid = [i for i in range(len(items)) if clean_embs[i] is not None]
        base_cos = np.array([float((clean_embs[i] * noisy_embs[i]).sum()) for i in valid])
        base_margin_arr = np.array(base_margin)
        print(f"  Valid {len(valid)}/{len(items)}; baseline cos(clean,noisy)={base_cos.mean():.4f}", flush=True)
        if args.objective in ("margin", "margin_pseudo"):
            print(f"  baseline mean margin = {np.nanmean(base_margin_arr[valid]):.4f}", flush=True)

        total = sum(n_h for _, _, n_h, _ in blocks)
        print(f"\nPer-head ablation: {total} heads × {len(valid)} clips (objective={args.objective}, BATCHED)", flush=True)
        rows, t1, n_done = [], time.time(), 0
        base_cos_full = float(base_cos.mean())  # for gate
        valid_noisy = [wavs_noisy[i] for i in valid]        # uniform-length; batched once per head
        if args.out_csv_centered:
            Rv = np.stack([clean_embs[i] for i in valid]).astype(np.float64)
            r_bar = Rv.mean(0); Rc = Rv - r_bar
            base_cen = (Rc * np.stack([noisy_embs[i] for i in valid]).astype(np.float64)).sum(1)
            rows_cen = []
        dump_ab = [] if args.dump_npz else None
        for g_idx, label, n_heads, _ in blocks:
            GLAPAblateCtl.target_layer_id = g_idx
            for h in range(n_heads):
                GLAPAblateCtl.target_head = h
                GLAPAblateCtl.active = True
                score_ab = np.full(len(valid), np.nan, dtype=np.float64)
                try:
                    Zab = forward_audio_batch(valid_noisy)          # [V, d]
                    if args.out_csv_centered:
                        dcen = (Rc * np.asarray(Zab, dtype=np.float64)).sum(1) - base_cen
                        rows_cen.append(dict(layer=label, head=h, global_block=g_idx, n=len(valid),
                                             mean_delta=float(dcen.mean()),
                                             sem_delta=float(dcen.std() / np.sqrt(len(dcen)))))
                    if dump_ab is not None:
                        dump_ab.append(np.asarray(Zab, dtype=np.float16))
                    for vi, i in enumerate(valid):
                        if args.objective in ("margin", "margin_pseudo"):
                            score_ab[vi] = classification_score(Zab[vi], true_class[i], text_proto, args.tau, args.score_kind)
                        else:
                            score_ab[vi] = float((clean_embs[i] * Zab[vi]).sum())
                except Exception as e:
                    if n_done < 2: print(f"  [ablate batch fail] {type(e).__name__}: {e}", flush=True)
                GLAPAblateCtl.active = False
                mask = ~np.isnan(score_ab)
                if args.objective in ("margin", "margin_pseudo"):
                    base_v = base_margin_arr[valid]
                else:
                    base_v = base_cos
                delta = score_ab[mask] - base_v[mask]
                rows.append(dict(layer=label, head=h, global_block=g_idx, n=int(mask.sum()),
                                 mean_delta=float(delta.mean()),
                                 sem_delta=float(delta.std() / np.sqrt(max(1, len(delta)))),
                                 base_cos=base_cos_full,  # gate always uses audio cos
                                 ablate_score=float(score_ab[mask].mean())))
                n_done += 1
                if n_done % 12 == 0:
                    print(f"  ablations {n_done}/{total} elapsed {time.time()-t1:.0f}s ({(time.time()-t1)/n_done:.2f}s/head)", flush=True)
                    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
        GLAPAblateCtl.active = False
        GLAPAblateCtl.target_head = -1
        for h in handles: h.remove()
        df = pd.DataFrame(rows); df.to_csv(args.out_csv, index=False)
        if args.out_csv_centered:
            pd.DataFrame(rows_cen).to_csv(args.out_csv_centered, index=False)
            np.save(str(Path(args.out_csv_centered).with_suffix(".rbar.npy")), r_bar)
            print(f"Wrote centered ranking -> {args.out_csv_centered}", flush=True)
        if dump_ab is not None:
            np.savez_compressed(args.dump_npz, ablated=np.stack(dump_ab),
                                clean=np.stack([clean_embs[i] for i in valid]).astype(np.float32),
                                noisy=np.stack([noisy_embs[i] for i in valid]).astype(np.float32),
                                labels=np.array([int(items.iloc[i]["target"]) for i in valid]),
                                true_class=np.array([true_class[i] for i in valid]),
                                text_proto=(np.asarray(text_proto, dtype=np.float32) if text_proto is not None else np.zeros(0)),
                                heads=np.array([(r["global_block"], r["head"]) for r in rows]))
        df["t_stat"] = df.mean_delta / (df.sem_delta + 1e-10)
        print(f"\nWrote {args.out_csv}")
        print(f"sig noise-channel: {((df.mean_delta > 0) & (df.t_stat > 2)).sum()}")
        print(f"sig signal heads:  {((df.mean_delta < 0) & (df.t_stat < -2)).sum()}")
        print("\nTop 15 noise-channel heads:")
        print(df.sort_values("mean_delta", ascending=False).head(15)[["layer","head","mean_delta","sem_delta"]].to_string(index=False, float_format="%+.5f"))
        return

    # ==================== VALIDATE MODE ====================
    assert args.ranking_csv, "--ranking_csv required for validate"

    if args.dataset == "fsd50k":
        df_items, name_to_idx = load_fsd50k_items(n_clips=args.n_clips, seed=args.seed)
        class_names_raw = sorted(name_to_idx.keys(), key=lambda k: name_to_idx[k])
        class_names_pretty = [n.replace("_", " ").lower() for n in class_names_raw]
        n_classes = len(class_names_raw); is_multilabel = True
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

    print(f"\nEncoding text prototypes via '{args.prompt_template}'...", flush=True)
    texts = [args.prompt_template.format(c) for c in class_names_pretty]
    GLAPAblateCtl.active = False
    text_proto = forward_text(texts)  # runs on CPU
    print(f"  text proto: {text_proto.shape}", flush=True)
    # Now move audio side to GPU for fast forward
    move_audio_to_gpu()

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

    print("\nBaseline forwards (no NCHI)...", flush=True)
    GLAPAblateCtl.active = False
    GLAPAblateCtl.target_head = -1
    GLAPAblateCtl.targets_by_layer = {}
    D = 1024
    z_base = {snr: np.zeros((len(valid_idx), D), dtype=np.float32) for snr in args.snrs}
    t1 = time.time()
    for j, i in enumerate(valid_idx):
        for snr in args.snrs:
            z_base[snr][j] = forward_audio(wav_noisy[snr][i])
        if (j + 1) % 200 == 0:
            print(f"  baseline {j+1}/{len(valid_idx)} ({time.time()-t1:.0f}s)", flush=True)
    metric_name = "mAP" if is_multilabel else "acc"
    rows = []
    for snr in args.snrs:
        m_v = score_to_metric(z_base[snr])
        rows.append(dict(snr=snr, K=0, metric=m_v))
        print(f"  baseline SNR={snr:+.0f}: {metric_name}={m_v*100:.2f}%", flush=True)

    for K in args.top_ks:
        targets, head_list = make_targets(args.ranking_csv, K, label_to_gidx)
        GLAPAblateCtl.targets_by_layer = targets
        GLAPAblateCtl.active = True
        GLAPAblateCtl.target_head = -1
        print(f"\n=== Suppressing top-{K} heads ===", flush=True)
        t2 = time.time()
        z_ab = {snr: np.zeros_like(z_base[snr]) for snr in args.snrs}
        for j, i in enumerate(valid_idx):
            for snr in args.snrs:
                z_ab[snr][j] = forward_audio(wav_noisy[snr][i])
            if (j + 1) % 200 == 0:
                print(f"  ablate K={K} {j+1}/{len(valid_idx)} ({time.time()-t2:.0f}s)", flush=True)
        GLAPAblateCtl.active = False
        GLAPAblateCtl.targets_by_layer = {}
        for snr in args.snrs:
            m_v = score_to_metric(z_ab[snr])
            base = next(r["metric"] for r in rows if r["K"] == 0 and r["snr"] == snr)
            rows.append(dict(snr=snr, K=K, metric=m_v))
            print(f"  K={K} SNR={snr:+.0f}: {metric_name}={m_v*100:.2f}% (Δ={100*(m_v-base):+.2f}pt)", flush=True)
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
