# -*- coding: utf-8 -*-
"""Baseline: TransCLIP-style text-anchored spherical GMM-EM (arXiv 2606.17160) vs NCHI-proj, under NOISE.

TransCLIP-EM is a training-free / label-free / gradient-free TRANSDUCTIVE inference method on frozen
CLAP: it refines the zero-shot posteriors using the audio-embedding statistics of the whole test batch.
Reviewers will demand it as a baseline. It improves CLEAN accuracy (+4.6–9.2 on ESC-50/US8K) but is NOT
noise-aware. Question: under acoustic noise, does transductive EM recover robustness, does NCHI beat it,
do they STACK (EM on NCHI-cleaned embeddings)?

Exact TransCLIP-EM (Eq.1-3, β=0.5, 3 iters, τ=CLAP logit scale):
  z0_ic = softmax_c(τ · a_i·t_c)                         # zero-shot posterior (init z=z0)
  M: μ_c = normalize(Σ_i z_ic a_i)                       # spherical per-class mean
  E: z_ic ∝ exp(β·τ·a_i·μ_c + (1−β)·log z0_ic)           # audio likelihood + text-prior KL
  predict argmax_c z_ic

4 conditions: base | TransCLIP-EM | NCHI-proj | NCHI-proj+TransCLIP-EM. NCHI-proj = drift-subspace
projection on top-K causal heads (reuses nchi_correct CC/make_hook).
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
from nchi_correct import CC, make_hook
LOADERS = {"us8k": load_us8k_items, "gtzan": load_gtzan_items, "esc50ho": load_esc50_heldout}


def softmax(x, axis=1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-12)


def transclip_em(Z, C, tau, beta=0.5, iters=3):
    """Text-anchored spherical GMM-EM. Z [N,d] L2-norm, C [K,d] L2-norm. Returns predicted labels [N].
    TRANSDUCTIVE: uses the whole batch Z to estimate per-class means μ_c."""
    z0 = softmax(tau * (Z @ C.T), axis=1)          # zero-shot posterior
    logz0 = np.log(z0 + 1e-12)
    z = z0.copy()
    for _ in range(iters):
        mu = z.T @ Z                               # [K,d] M-step
        mu /= (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-12)
        z = softmax(beta * tau * (Z @ mu.T) + (1 - beta) * logz0, axis=1)   # E-step
    return z.argmax(1)


def transclip_inductive(Z, C, tau, beta=0.5, iters=3):
    """INDUCTIVE control: run the SAME EM per-clip (batch=1, no other test clips).
    With one sample the M-step gives μ_c=a_i ∀c → audio term constant across classes → collapses to
    the zero-shot argmax. Demonstrates TransCLIP's entire gain is TRANSDUCTIVE (test-batch structure),
    so it is NOT comparable to per-clip/inductive NCHI."""
    return np.array([transclip_em(Z[i:i+1], C, tau, beta, iters)[0] for i in range(len(Z))])


def emo_tta(Z, C, tau, alpha=0.2, beta=4.5):
    """EMO-TTA (arXiv 2509.25495, ICASSP'26): ONLINE per-sample GDA test-time adaptation, predict-then-adapt.
    Per-class Gaussian mean μ_y (init=text proto) online-updated by entropy-confidence w=exp(-β·H(CLAP
    posterior)); shared cov FIXED at Σ=I (the paper's Euclidean-GDA ablation — the full running-Σ update is
    numerically unstable from the n=1 start and Σ=I is the paper's own stable variant). Fused logits (Eq.12,
    Σ=I): t_y·F + α(μ_y·F + logπ_y − ½‖μ_y‖²). Streaming: accumulates test-stream stats (between inductive
    and transductive)."""
    N, d = Z.shape; K = C.shape[0]
    mu = C.astype(np.float64).copy(); Ny = np.full(K, 1.0/K)
    z0 = softmax(tau * (Z @ C.T), axis=1); preds = np.zeros(N, dtype=int)
    for t in range(N):
        F = Z[t].astype(np.float64); pi = Ny / Ny.sum()
        by = np.log(pi + 1e-12) - 0.5 * np.einsum('kd,kd->k', mu, mu)         # Σ=I → w_y=μ_y
        preds[t] = int(np.argmax((C @ F) + alpha * ((mu @ F) + by)))          # predict (pre-update, fused)
        maha = np.sum((F[None, :] - mu) ** 2, axis=1)                          # Σ=I → Euclidean
        g = softmax((np.log(pi + 1e-12) - 0.5 * maha)[None, :], axis=1)[0]
        H = -np.sum(z0[t] * np.log(z0[t] + 1e-12)); w = np.exp(-beta * H)      # entropy-confidence weight
        Ny_new = Ny + w * g
        mu = (Ny[:, None] * mu + w * g[:, None] * F[None, :]) / (Ny_new[:, None] + 1e-12)
        Ny = Ny_new
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="laion/larger_clap_music_and_speech")
    ap.add_argument("--datasets", nargs="+", default=["us8k", "esc50ho"])
    ap.add_argument("--ranking_csv", default=str(RESULTS_DIR / "margin_music_and_speech_esc50_snr0.csv"))
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--proj_rank", type=int, default=2)
    ap.add_argument("--cal_clips", type=int, default=150)
    ap.add_argument("--cal_noise", default="demand")
    ap.add_argument("--n_per_class", type=int, default=40)
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 6, 10, 20])
    ap.add_argument("--test_noise", default="demand")
    ap.add_argument("--prompt_template", default="the sound of {}")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--em_iters", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_csv", default=str(RESULTS_DIR / "transclip_compare.csv"))
    args = ap.parse_args()

    import torch, soundfile as sf
    torch.backends.cudnn.enabled = False
    from transformers import AutoProcessor, ClapModel
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(args.backbone)
    model = ClapModel.from_pretrained(args.backbone).to(device).eval()
    blocks = collect_block_meta(model)
    label_to_g = {b[1]: b[0] for b in blocks}
    for (g, lbl, nh, mod) in blocks:
        CC.nh[g] = nh; mod.register_forward_pre_hook(make_hook(g))
    tau = float(model.logit_scale_a.exp().detach().cpu()) if hasattr(model, "logit_scale_a") else 18.66
    sr = 48000; clip_len = sr * 5
    print(f"  τ (CLAP logit scale) = {tau:.2f}", flush=True)

    @torch.inference_mode()
    def embed(wav):
        inp = proc(audios=[wav], sampling_rate=sr, return_tensors="pt").to(device)
        e = model.get_audio_features(**inp)[0].float().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

    @torch.inference_mode()
    def text_feats(names):
        tok = proc.tokenizer([args.prompt_template.format(n) for n in names], padding=True, return_tensors="pt").to(device)
        t = model.get_text_features(**tok).float().cpu().numpy()
        return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)

    def load_wav(path):
        wav, srr = sf.read(path)
        if getattr(wav, "ndim", 1) > 1: wav = wav.mean(axis=1)
        if srr != sr:
            ratio = sr / srr; nl = int(len(wav) * ratio)
            wav = wav[(np.arange(nl) / ratio).astype(np.int64).clip(0, len(wav)-1)]
        wav = wav.astype(np.float32)
        return np.tile(wav, clip_len//len(wav)+1)[:clip_len] if len(wav) < clip_len else wav[:clip_len]

    # ---- NCHI-proj: build drift subspaces for top-K causal heads (uncentered SVD of clean→noisy drift) ----
    rdf = pd.read_csv(args.ranking_csv).sort_values("mean_delta", ascending=False).head(args.top_k)
    CC.targets = {}
    for _, r in rdf.iterrows(): CC.targets.setdefault(label_to_g[r["layer"]], []).append(int(r["head"]))
    CC.mode = "project"; CC.proj_rank = args.proj_rank
    cal = load_esc50_items(n_per_class=max(1, args.cal_clips//50), seed=args.seed).head(args.cal_clips)
    drifts = {}
    for k, (_, r) in enumerate(cal.iterrows()):
        try:
            wav = load_wav(r["abs_path"])
            nz = load_noise_clip_corpus(args.cal_noise, clip_len, np.random.RandomState(k*131+7), sr=sr)
            noisy = mix_at_snr(wav, nz, 0.0)
            CC.phase = "capture"; CC.cap = {}; embed(wav); capc = dict(CC.cap)
            CC.cap = {}; embed(noisy); capn = dict(CC.cap); CC.phase = "off"
        except Exception:
            continue
        for gh in capc:
            if gh in [(g, h) for g in CC.targets for h in CC.targets[g]]:
                drifts.setdefault(gh, []).append((capn[gh].float() - capc[gh].float()).cpu().numpy())
    for gh in drifts:
        D = np.stack(drifts[gh]); _, _, Vt = np.linalg.svd(D, full_matrices=False)
        CC.ndir[gh] = torch.tensor(Vt[:args.proj_rank], dtype=torch.float32, device=device)
    print(f"  built drift subspaces for {len(CC.ndir)} heads (K={args.top_k}, r={args.proj_rank})", flush=True)

    def emb_set(wavs, proj):
        CC.phase = "apply" if proj else "off"
        Z = np.stack([embed(w) for w in wavs]); CC.phase = "off"
        return Z

    rows = []
    for ds in args.datasets:
        items = LOADERS[ds](n_per_class=args.n_per_class, seed=args.seed)
        cls = items.drop_duplicates("target").sort_values("target")["category"].tolist()
        names = [c.replace("_", " ").lower() for c in cls]
        C = text_feats(names)
        cache = []
        for _, r in items.iterrows():
            try: cache.append((load_wav(r["abs_path"]), int(r["target"])))
            except Exception: pass
        ys = np.array([y for _, y in cache])
        print(f"\n=== {ds}: {len(cache)} clips, {len(names)} classes ===", flush=True)
        for snr in args.snrs:
            noisy = []
            for i, (wav, y) in enumerate(cache):
                sid = (args.seed*7919 + int(round(snr*1000)) + i*31) % (2**31-1)
                nz = load_noise_clip_corpus(args.test_noise, clip_len, np.random.RandomState(sid), sr=sr)
                noisy.append(mix_at_snr(wav, nz, snr))
            Zb = emb_set(noisy, proj=False); Zn = emb_set(noisy, proj=True)
            acc = lambda p: float(p.__eq__(ys).mean())
            emo_inductive = lambda Z: np.array([emo_tta(Z[i:i+1], C, tau)[0] for i in range(len(Z))])
            base = acc((Zb @ C.T).argmax(1))
            # --- INDUCTIVE panel (per-clip, no cross-clip info) ---
            nchi = acc((Zn @ C.T).argmax(1))
            tclip_ind = acc(transclip_inductive(Zb, C, tau, args.beta, args.em_iters))
            emo_ind = acc(emo_inductive(Zb))
            # --- TRANSDUCTIVE/streaming panel + NCHI merge ---
            tclip = acc(transclip_em(Zb, C, tau, args.beta, args.em_iters))
            emo = acc(emo_tta(Zb, C, tau))
            both_tc = acc(transclip_em(Zn, C, tau, args.beta, args.em_iters))
            both_emo = acc(emo_tta(Zn, C, tau))
            rows.append(dict(dataset=ds, snr=snr, base=base, nchi=nchi, transclip_ind=tclip_ind, emo_ind=emo_ind,
                             transclip=tclip, emo=emo, both=both_tc, nchi_emo=both_emo))
            print(f"  SNR={snr:+.0f}: base {base*100:.1f} || IND: NCHI {(nchi-base)*100:+.1f} / "
                  f"TCLIP-i {(tclip_ind-base)*100:+.1f} / EMO-i {(emo_ind-base)*100:+.1f} "
                  f"|| TRANS: TCLIP {(tclip-base)*100:+.1f}→+N {(both_tc-base)*100:+.1f} / "
                  f"EMO {(emo-base)*100:+.1f}→+N {(both_emo-base)*100:+.1f}", flush=True)

    out = pd.DataFrame(rows); out.to_csv(args.out_csv, index=False)
    print("\n=== MEAN Δ vs base (SNR≤10) ===", flush=True)
    for ds in args.datasets:
        s = out[(out.dataset == ds) & (out.snr <= 10)]
        d = lambda c: (s[c]-s.base).mean()*100
        print(f"  {ds}  INDUCTIVE: NCHI {d('nchi'):+.2f} | TransCLIP-ind {d('transclip_ind'):+.2f} | EMO-ind {d('emo_ind'):+.2f}", flush=True)
        print(f"  {ds}  TRANSDUCTIVE: TransCLIP {d('transclip'):+.2f} → +NCHI {d('both'):+.2f}  |  "
              f"EMO {d('emo'):+.2f} → +NCHI {d('nchi_emo'):+.2f}", flush=True)
    print(f"Wrote {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
