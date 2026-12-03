# -*- coding: utf-8 -*-
"""NCHI vs MAGS (arXiv 2605.21770), ported to audio-text CLAP noise robustness.

MAGS ("Manifold-Guided Attention Steering") is an LLM-reasoning method (MATH/GSM8K/HumanEval) — it
cannot run on our benchmarks and we cannot run on theirs (no audio/noise). The two converge only on
the OPERATOR: per-head subspace projection at the attention-output input. So we port MAGS's RECIPE to
our setting and compare head-to-head on OUR benchmarks. The two design axes that differ:

  HEAD SELECTION:  NCHI = causal margin-ABLATION ranking;  MAGS = correlational AUROC of the per-head
                   error-subspace proximity score d=||B(a-μc)||² against the mis-classification label.
  SUBSPACE SOURCE: NCHI = clean→noisy DRIFT SVD (uncentered projection, top-r right singular vecs);
                   MAGS = (μ_error − μ_correct) CONTRASTIVE SVD per class (centered at μc, Eq.3-6,9-10).

2×2 (selection × subspace) isolates whether our causal ID and/or drift subspace beat MAGS's choices.
NCHI = (causal, drift); MAGS = (AUROC, err-corr). Same rank r, same K, same test protocol.
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
RESULTS_DIR = PROJECT_ROOT / "results" / "nchi"

from dalp_methods import (load_esc50_items, load_us8k_items, load_gtzan_items,
                          load_esc50_heldout, load_noise_clip_corpus, mix_at_snr)
from nchi_validate import collect_block_meta
LOADERS = {"us8k": load_us8k_items, "gtzan": load_gtzan_items, "esc50ho": load_esc50_heldout}


class PJ:
    capture = False
    active = False
    targets = {}          # g -> list[head]
    B = {}                # (g,h) -> np [r,d] orthonormal rows
    mu = {}               # (g,h) -> np [d]  (centering; zeros = uncentered)
    cap = {}              # (g,h) -> np [d]  (capture buffer, one clip)
    nh = {}


def make_hook(g):
    def hook(module, args):
        import torch
        x = args[0]; nh = PJ.nh[g]; d = x.shape[-1] // nh
        if PJ.capture:
            for h in range(nh):
                PJ.cap[(g, h)] = x[..., h*d:(h+1)*d].reshape(-1, d).mean(0).detach().float().cpu().numpy()
            return None
        if not PJ.active or g not in PJ.targets:
            return None
        x = x.clone()
        for h in PJ.targets[g]:
            key = (g, h)
            if key not in PJ.B:
                continue
            sl = slice(h*d, (h+1)*d)
            seg = x[..., sl]
            V = torch.tensor(PJ.B[key], dtype=seg.dtype, device=seg.device)     # [r,d]
            mu = torch.tensor(PJ.mu[key], dtype=seg.dtype, device=seg.device)    # [d]
            c = seg - mu
            x[..., sl] = seg - (c @ V.t()) @ V
        return (x,) + args[1:]
    return hook


def auroc(scores, labels):
    # labels: 1 = incorrect (positive). rank-based AUROC.
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    order = s.argsort(); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s)+1)
    return (ranks[y == 1].sum() - n1*(n1+1)/2) / (n1*n0)


def build_backbone(arch, backbone, weight_file, prompt_template, device):
    """Load a frozen CLAP backbone and return the callables + block metadata shared by the
    magscompare and attrbattery harnesses. Registers NO hooks (caller does that on `blocks`).

    Returns dict(embed, cap_embed, text_feats, blocks, sr) where
      embed(wav)      -> L2-normed audio embedding (intervention obeys the module-global PJ state)
      cap_embed(wav)  -> {(g,h): mean per-head activation at proj input}  (capture pass)
      text_feats(names) -> L2-normed text prototypes for prompt_template.format(name)
    """
    import torch
    embed_batch = None            # optional batched embed (test-path speedup); set by laion/glap
    featurize_batch = None        # optional mel-featurize (CPU, slow); split from transformer (laion)
    embed_from_features = None    # run transformer on cached mel features (GPU, fast, hook-active)
    if arch == "laion":
        from transformers import AutoProcessor, ClapModel
        proc = AutoProcessor.from_pretrained(backbone)
        model = ClapModel.from_pretrained(backbone).to(device).eval()
        blocks = collect_block_meta(model)
        sr = 48000

        @torch.inference_mode()
        def embed(wav):
            inp = proc(audios=[wav], sampling_rate=sr, return_tensors="pt").to(device)
            e = model.get_audio_features(**inp)[0].float().cpu().numpy()
            return e / (np.linalg.norm(e) + 1e-9)

        @torch.inference_mode()
        def embed_batch(wavs):
            # all clips are forced to identical length upstream -> no batch-dependent padding;
            # the projection hook is batch-safe (indexes x[..., h*d:(h+1)*d]).
            inp = proc(audios=[np.asarray(w, dtype=np.float32) for w in wavs],
                       sampling_rate=sr, return_tensors="pt").to(device)
            e = model.get_audio_features(**inp).float().cpu().numpy()
            return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)

        @torch.inference_mode()
        def featurize_batch(wavs):
            # the SLOW part: CPU log-mel extraction. Kept on CPU; independent of the intervention,
            # so it is computed ONCE per noisy set and reused across all (signal,K) conditions.
            inp = proc(audios=[np.asarray(w, dtype=np.float32) for w in wavs],
                       sampling_rate=sr, return_tensors="pt")
            return {"input_features": inp["input_features"], "is_longer": inp["is_longer"]}

        @torch.inference_mode()
        def embed_from_features(feat):
            # the FAST part: GPU transformer on cached mel; obeys the module-global PJ hook state.
            e = model.get_audio_features(input_features=feat["input_features"].to(device),
                                         is_longer=feat["is_longer"].to(device)).float().cpu().numpy()
            return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)

        @torch.inference_mode()
        def cap_embed(wav):
            PJ.capture = True; PJ.cap = {}
            inp = proc(audios=[wav], sampling_rate=sr, return_tensors="pt").to(device)
            model.get_audio_features(**inp)
            PJ.capture = False
            return dict(PJ.cap)

        @torch.inference_mode()
        def text_feats(names):
            tok = proc.tokenizer([prompt_template.format(n) for n in names], padding=True, return_tensors="pt").to(device)
            t = model.get_text_features(**tok).float().cpu().numpy()
            return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    elif arch == "msclap":  # HTSAT (Microsoft impl); hook = block.attn.proj pre-hook, head_dim 24
        from nchi_msclap import setup_msclap, collect_msc_blocks, get_audio_emb_msc, get_text_proto_msc, MSCAblateCtl
        MSCAblateCtl.active = False                      # disable msclap's own ablation hook (keep it a no-op)
        msc, _, _, _ = setup_msclap(device)
        blocks = collect_msc_blocks(msc.clap)
        sr = 44100

        def embed(wav):
            return get_audio_emb_msc(msc, wav.astype(np.float32))

        def cap_embed(wav):
            PJ.capture = True; PJ.cap = {}
            get_audio_emb_msc(msc, wav.astype(np.float32))
            PJ.capture = False
            return dict(PJ.cap)

        def text_feats(names):
            return get_text_proto_msc(msc, names, prompt_template)
    elif arch == "m2d":  # ViT-MAE (global attn); hook = blk.attn.proj pre-hook, head_dim 64
        from portable_m2d import PortableM2D
        from nchi_m2d import collect_m2d_blocks
        model = PortableM2D(weight_file=weight_file).to(device).eval()
        model.cfg.flat_features = True
        blocks = collect_m2d_blocks(model)
        sr = 16000

        @torch.inference_mode()
        def embed(wav):
            e = model.encode_clap_audio(torch.tensor(wav, dtype=torch.float32, device=device).unsqueeze(0))[0].float().cpu().numpy()
            return e / (np.linalg.norm(e) + 1e-9)

        @torch.inference_mode()
        def cap_embed(wav):
            PJ.capture = True; PJ.cap = {}
            model.encode_clap_audio(torch.tensor(wav, dtype=torch.float32, device=device).unsqueeze(0))
            PJ.capture = False
            return dict(PJ.cap)

        @torch.inference_mode()
        def text_feats(names):
            t = model.encode_clap_text([prompt_template.format(n) for n in names]).float().cpu().numpy()
            return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    else:  # glap — Dasheng-ViT + SONAR text (CPU); hook = blk.attn.proj pre-hook, head_dim 64
        from nchi_glap import setup_glap, collect_glap_blocks, GLAPAblateCtl
        GLAPAblateCtl.active = False
        m, m_impl, _, _, _ = setup_glap(device, on_cpu=True)
        blocks = collect_glap_blocks(m_impl)
        sr = 16000

        def text_feats(names):                            # SONAR text encoder runs on CPU
            t = m_impl.encode_text([prompt_template.format(n) for n in names],
                                   device=torch.device("cpu")).detach().float().cpu().numpy()
            return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
        m_impl.audio_encoder.to(device); m_impl.audio_proj.to(device)   # move audio side to GPU

        @torch.inference_mode()
        def embed(wav):
            e = m_impl.encode_audio(torch.tensor(wav, dtype=torch.float32, device=device).unsqueeze(0))[0].detach().float().cpu().numpy()
            return e / (np.linalg.norm(e) + 1e-9)

        @torch.inference_mode()
        def embed_batch(wavs):
            t = torch.tensor(np.stack([np.asarray(w, dtype=np.float32) for w in wavs]),
                             dtype=torch.float32, device=device)
            e = m_impl.encode_audio(t).detach().float().cpu().numpy()
            return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)

        @torch.inference_mode()
        def cap_embed(wav):
            PJ.capture = True; PJ.cap = {}
            m_impl.encode_audio(torch.tensor(wav, dtype=torch.float32, device=device).unsqueeze(0))
            PJ.capture = False
            return dict(PJ.cap)
    return dict(embed=embed, cap_embed=cap_embed, text_feats=text_feats, blocks=blocks, sr=sr,
                embed_batch=embed_batch, featurize_batch=featurize_batch,
                embed_from_features=embed_from_features)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="laion", choices=["laion", "msclap", "glap", "m2d"])
    ap.add_argument("--backbone", default="laion/larger_clap_music_and_speech")
    ap.add_argument("--weight_file", default=str(PROJECT_ROOT / "data" / "m2d" /
                    "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025" / "checkpoint-30.pth"))
    ap.add_argument("--dataset", default="us8k", choices=list(LOADERS))
    ap.add_argument("--ranking_csv", default=str(RESULTS_DIR / "margin_music_and_speech_esc50_snr0.csv"))
    ap.add_argument("--rank_r", type=int, default=2)
    ap.add_argument("--top_ks", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--cal_clips", type=int, default=500)
    ap.add_argument("--cal_noise", default="demand")
    ap.add_argument("--n_per_class", type=int, default=40)
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 6, 10, 20])
    ap.add_argument("--test_noise", default="demand")
    ap.add_argument("--prompt_template", default="the sound of {}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()

    import torch, soundfile as sf
    torch.backends.cudnn.enabled = False
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    bk = build_backbone(args.arch, args.backbone, args.weight_file, args.prompt_template, device)
    embed, cap_embed, text_feats = bk["embed"], bk["cap_embed"], bk["text_feats"]
    blocks, sr = bk["blocks"], bk["sr"]

    label_to_g = {b[1]: b[0] for b in blocks}
    for (g, lbl, nh, mod) in blocks:
        PJ.nh[g] = nh; mod.register_forward_pre_hook(make_hook(g))
    clip_len = sr * 5

    def load_wav(path):
        wav, srr = sf.read(path)
        if getattr(wav, "ndim", 1) > 1: wav = wav.mean(axis=1)
        if srr != sr:
            ratio = sr / srr; nl = int(len(wav) * ratio)
            wav = wav[(np.arange(nl) / ratio).astype(np.int64).clip(0, len(wav)-1)]
        wav = wav.astype(np.float32)
        return np.tile(wav, clip_len//len(wav)+1)[:clip_len] if len(wav) < clip_len else wav[:clip_len]

    allheads = [(g, h) for (g, _, nh, _) in blocks for h in range(nh)]

    # ================= CALIBRATION (ESC-50 noisy@0dB, labeled) =================
    print(f"Calibrating on {args.cal_clips} ESC-50 pairs ({args.cal_noise}@0dB)...", flush=True)
    cal = load_esc50_items(n_per_class=max(1, args.cal_clips//50), seed=args.seed).head(args.cal_clips)
    cal_names = cal.drop_duplicates("target").sort_values("target")["category"].tolist()
    cal_names = [c.replace("_", " ").lower() for c in cal_names]
    Ccal = text_feats(cal_names)
    lbl2idx = {t: i for i, t in enumerate(sorted(cal["target"].unique()))}

    drift = {gh: [] for gh in allheads}          # noisy-clean per clip
    noisy_acts = {gh: [] for gh in allheads}     # noisy activation per clip
    clip_lbl, clip_correct = [], []
    for k, (_, r) in enumerate(cal.iterrows()):
        try:
            wav = load_wav(r["abs_path"])
            nz = load_noise_clip_corpus(args.cal_noise, clip_len, np.random.RandomState(k*131+7), sr=sr)
            noisy = mix_at_snr(wav, nz, 0.0)
            capc = cap_embed(wav); capn = cap_embed(noisy)
            zc = embed(noisy)                        # base embedding of NOISY clip (intervention off)
        except Exception as e:
            if k < 3: print(f"  [cal fail] {type(e).__name__}: {e}", flush=True)
            continue
        for gh in allheads:
            drift[gh].append(capn[gh] - capc[gh]); noisy_acts[gh].append(capn[gh])
        yi = lbl2idx[r["target"]]; pred = int((zc @ Ccal.T).argmax())
        clip_lbl.append(yi); clip_correct.append(int(pred == yi))
    clip_lbl = np.array(clip_lbl); clip_correct = np.array(clip_correct)
    ncal = len(clip_lbl)
    print(f"  {ncal} calib clips; base calib acc={clip_correct.mean()*100:.1f}% "
          f"(correct={clip_correct.sum()}, incorrect={(1-clip_correct).sum()})", flush=True)

    # held-out split for AUROC (MAGS selection)
    rng = np.random.RandomState(args.seed); perm = rng.permutation(ncal)
    fit_idx, ho_idx = perm[:ncal*3//4], perm[ncal*3//4:]

    # ---- build BOTH subspaces + μc per head ----
    B_drift, B_err, MU_c = {}, {}, {}
    for gh in allheads:
        A = np.stack(noisy_acts[gh]); D = np.stack(drift[gh])           # [ncal,d]
        # NCHI drift subspace (uncentered SVD of drift)
        _, _, Vt = np.linalg.svd(D[fit_idx], full_matrices=False)
        B_drift[gh] = Vt[:args.rank_r]
        # MAGS error-correct subspace: per-class (μ_err − μ_corr), centered at global μc
        corr = clip_correct[fit_idx].astype(bool); lab = clip_lbl[fit_idx]; Af = A[fit_idx]
        muc = Af[corr].mean(0) if corr.any() else Af.mean(0)
        MU_c[gh] = muc
        diffs = []
        for c in np.unique(lab):
            m = (lab == c)
            ce = m & (~corr); cc = m & corr
            if ce.sum() >= 1 and cc.sum() >= 1:
                diffs.append(Af[ce].mean(0) - Af[cc].mean(0))
        if len(diffs) >= 1:
            Dd = np.stack(diffs)
            _, _, Vte = np.linalg.svd(Dd, full_matrices=False)
            B_err[gh] = Vte[:min(args.rank_r, Vte.shape[0])]
        else:
            B_err[gh] = B_drift[gh]                                     # fallback

    # ---- head SELECTIONS ----
    # NCHI causal ranking (from margin-ablation CSV)
    rdf = pd.read_csv(args.ranking_csv).sort_values("mean_delta", ascending=False)
    nchi_order = [(label_to_g[r["layer"]], int(r["head"])) for _, r in rdf.iterrows() if r["layer"] in label_to_g]
    # MAGS AUROC ranking: proximity d=||B_err(a-μc)||² on held-out; AUROC vs incorrect-label
    y_ho = 1 - clip_correct[ho_idx]
    auroc_head = {}
    for gh in allheads:
        Aho = np.stack([noisy_acts[gh][i] for i in ho_idx])
        cen = Aho - MU_c[gh]; d = np.sum((cen @ B_err[gh].T)**2, axis=1)
        auroc_head[gh] = auroc(d, y_ho)
    mags_order = [gh for gh, _ in sorted(auroc_head.items(), key=lambda kv: -kv[1])]
    print("  MAGS AUROC top-5 heads: " +
          ", ".join(f"S{g}h{h}:{auroc_head[(g,h)]:.2f}" for g, h in mags_order[:5]), flush=True)
    print("  NCHI causal top-5 heads: " + ", ".join(f"{l}" for l in [f'g{g}h{h}' for g,h in nchi_order[:5]]), flush=True)
    ov = len(set(nchi_order[:40]) & set(mags_order[:40]))
    print(f"  top-40 head overlap NCHI vs MAGS-AUROC: {ov}/40", flush=True)

    # ================= TEST =================
    items = LOADERS[args.dataset](n_per_class=args.n_per_class, seed=args.seed)
    cls = items.drop_duplicates("target").sort_values("target")["category"].tolist()
    names = [c.replace("_", " ").lower() for c in cls]
    C = text_feats(names)
    cache = []
    for _, r in items.iterrows():
        try: cache.append((load_wav(r["abs_path"]), int(r["target"])))
        except Exception: pass
    ys = np.array([y for _, y in cache])
    print(f"\n=== TEST {args.dataset}: {len(cache)} clips, {len(names)} classes ===", flush=True)

    def set_condition(order, subspace, K):
        PJ.targets = {}; PJ.B = {}; PJ.mu = {}
        sel = order[:K]
        for (g, h) in sel:
            PJ.targets.setdefault(g, []).append(h)
            if subspace == "drift":
                PJ.B[(g, h)] = B_drift[(g, h)]; PJ.mu[(g, h)] = np.zeros_like(B_drift[(g, h)][0])
            else:
                PJ.B[(g, h)] = B_err[(g, h)]; PJ.mu[(g, h)] = MU_c[(g, h)]

    def acc(cache_wavs):
        Z = np.stack([embed(w) for w in cache_wavs])
        return float((Z @ C.T).argmax(1).__eq__(ys).mean())

    conditions = {
        "NCHI(causal+drift)":   (nchi_order, "drift"),
        "MAGS(auroc+errcorr)":  (mags_order, "errcorr"),
        "causal+errcorr":       (nchi_order, "errcorr"),
        "auroc+drift":          (mags_order, "drift"),
    }
    rows = []
    for snr in args.snrs:
        noisy = []
        for i, (wav, y) in enumerate(cache):
            sid = (args.seed*7919 + int(round(snr*1000)) + i*31) % (2**31-1)
            nz = load_noise_clip_corpus(args.test_noise, clip_len, np.random.RandomState(sid), sr=sr)
            noisy.append(mix_at_snr(wav, nz, snr))
        PJ.active = False; base = acc(noisy)
        for K in args.top_ks:
            rec = {"dataset": args.dataset, "snr": snr, "K": K, "base": base}
            line = []
            for cname, (order, sub) in conditions.items():
                set_condition(order, sub, K); PJ.active = True
                a = acc(noisy); PJ.active = False
                rec[cname] = a; line.append(f"{cname.split('(')[0]}:{(a-base)*100:+.1f}")
            rows.append(rec)
            print(f"  SNR={snr:+.0f} K={K:<3} base {base*100:.1f} | " + " ".join(line), flush=True)

    out = pd.DataFrame(rows)
    outpath = args.out_csv or str(RESULTS_DIR / f"magscompare_{args.dataset}.csv")
    out.to_csv(outpath, index=False)
    print("\n=== MEAN Δ (SNR≤10) by K ===", flush=True)
    nz = out[out.snr <= 10]
    for K in args.top_ks:
        s = nz[nz.K == K]
        print(f"  K={K:<3}: " + " | ".join(f"{c.split('(')[0]} {(s[c]-s['base']).mean()*100:+.2f}" for c in conditions), flush=True)
    print(f"Wrote {outpath}", flush=True)


if __name__ == "__main__":
    main()
