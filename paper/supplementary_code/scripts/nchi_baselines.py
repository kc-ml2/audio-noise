# -*- coding: utf-8 -*-
"""Baseline comparison harness for the NCHI paper (LAION CLAP backbones).

On the SAME noisy audio, per SNR, compares:
  baseline      : zero-shot cosine z·C_c                    (no intervention)
  prompt-ens    : z·C_c with prototypes averaged over standard templates  (prompt-engineering baseline)
  DAS           : z·C_c + β·(z·δ_c)   δ_c = unit mean text-drift          (scoring-level rival; arXiv 2606.04844)
  NCHI          : z_nchi·C_c          (suppress top-K margin/audio heads)  (ours)

baseline / prompt-ens / DAS use the vanilla audio embedding; NCHI uses the head-suppressed one.
Reuses the exact 52-phrase DAS machinery from eval_all_methods.py for a faithful DAS baseline.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
RESULTS_DIR = PROJECT_ROOT / "results" / "nchi"; RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from dalp_methods import (load_us8k_items, load_gtzan_items, load_noise_clip_corpus,
                           mix_at_snr, DEFAULT_CLAP_ID)
from nchi_validate import MultiAblateCtl, make_output_pre_hook, collect_block_meta, make_targets
from nchi_validate_fsd50k import load_fsd50k_items, per_class_ap

PROMPT_ENS = ["the sound of {}", "a sound of {}", "{}", "this is a sound of {}", "a recording of {}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_CLAP_ID)
    ap.add_argument("--dataset", required=True, choices=["us8k", "fsd50k", "gtzan"])
    ap.add_argument("--n_per_class", type=int, default=50)
    ap.add_argument("--n_clips", type=int, default=1000)
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 6, 10])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ranking_csv", required=True, help="NCHI head ranking (margin or audio)")
    ap.add_argument("--top_k", type=int, default=20, help="NCHI suppression K")
    ap.add_argument("--das_beta", type=float, default=0.25)
    ap.add_argument("--test_noise", default="demand", choices=["demand", "musan", "tau", "gaussian"])
    ap.add_argument("--prompt_template", default="the sound of {}")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    import torch
    torch.backends.cudnn.enabled = False
    import soundfile as sf
    from transformers import AutoProcessor, ClapModel
    import importlib
    eam = importlib.import_module("eval_all_methods")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.backbone}...", flush=True)
    proc = AutoProcessor.from_pretrained(args.backbone)
    model = ClapModel.from_pretrained(args.backbone).to(device).eval()
    blocks = collect_block_meta(model)
    label_to_gidx = {b[1]: b[0] for b in blocks}
    handles = [b[3].register_forward_pre_hook(make_output_pre_hook(b[0])) for b in blocks]

    # ----- data + class names -----
    if args.dataset == "fsd50k":
        df_items, name_to_idx = load_fsd50k_items(n_clips=args.n_clips, seed=args.seed)
        class_names = sorted(name_to_idx.keys(), key=lambda k: name_to_idx[k])
        pretty = [n.replace("_", " ").lower() for n in class_names]
        n_classes = len(class_names); multilabel = True
        items_iter = [(i, r) for i, r in df_items.iterrows()]
        positives_idx = [list(r["label_set"]) for _, r in df_items.iterrows()]
    else:
        items_df = (load_us8k_items if args.dataset == "us8k" else load_gtzan_items)(
            n_per_class=args.n_per_class, seed=args.seed)
        class_names = items_df.drop_duplicates("target").sort_values("target")["category"].tolist()
        pretty = [n.replace("_", " ").lower() for n in class_names]
        n_classes = len(class_names); multilabel = False
        items_iter = [(i, r) for i, r in items_df.iterrows()]
        positives_idx = [[int(r["target"])] for _, r in items_df.iterrows()]
    print(f"  {args.dataset}: {len(items_iter)} clips, {n_classes} classes, multilabel={multilabel}", flush=True)

    def enc_text(texts):
        with torch.inference_mode():
            tok = proc.tokenizer(texts, padding=True, return_tensors="pt").to(device)
            f = model.get_text_features(**tok).detach().float().cpu().numpy()
        return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-10)

    # text prototypes (single + ensemble)
    C = enc_text([args.prompt_template.format(c) for c in pretty])              # [Cn, D]
    C_ens = np.mean([enc_text([t.format(c) for c in pretty]) for t in PROMPT_ENS], axis=0)
    C_ens = C_ens / (np.linalg.norm(C_ens, axis=1, keepdims=True) + 1e-10)

    # DAS drifts δ_c (faithful: 52 phrases × 4 templates, unit mean drift)
    phrases = eam.build_universal_phrases()
    l2p = {c: args.prompt_template.format(c) for c in pretty}
    _, drifts = eam.build_all_drifts(proc, model, device, pretty, l2p, phrases)   # [Cn, T, P, D]
    delta = drifts.mean(axis=(1, 2))                                              # [Cn, D]
    delta = delta / (np.linalg.norm(delta, axis=1, keepdims=True) + 1e-10)

    # Acevedo et al. ZS-Text bias (faithful, from eval_full_grid.py): per-class bias
    # b_c = q·C_c where q = unit mean of 3 background prompts; score = z·C_c − τ·b_c.
    ACEVEDO_TAU = 0.5
    bg = ["This is a sound of background noise", "Background noise sounds in the background",
          "This is a sound of background noise in the background"]
    q = enc_text(bg).mean(axis=0); q = q / (np.linalg.norm(q) + 1e-10)
    acevedo_bias = q @ C.T                                                        # [Cn], per-class constant
    print(f"  text prototypes + DAS drifts + Acevedo bias ready ({len(phrases)} phrases)", flush=True)

    # ----- cache audio -----
    sr = 48000; clip_len = sr * 5
    targets, _ = make_targets(args.ranking_csv, args.top_k, label_to_gidx)
    wav_noisy = {s: {} for s in args.snrs}; valid, plist = [], []
    print("Caching audio...", flush=True); t0 = time.time()
    for j, (i, r) in enumerate(items_iter):
        try:
            wav, srr = sf.read(r["abs_path"])
            if wav.ndim > 1: wav = wav.mean(axis=1)
            if srr != sr:
                ratio = sr / srr; nl = int(len(wav) * ratio)
                wav = wav[(np.arange(nl) / ratio).astype(np.int64).clip(0, len(wav) - 1)]
            wav = (np.tile(wav, clip_len // len(wav) + 1)[:clip_len] if len(wav) < clip_len else wav[:clip_len]).astype(np.float32)
            for s in args.snrs:
                sid = (args.seed * 7919 + int(round(s * 1000)) + i * 31) % (2**31 - 1)
                nz = load_noise_clip_corpus(args.test_noise, clip_len, np.random.RandomState(sid), sr=sr)
                wav_noisy[s][i] = mix_at_snr(wav, nz, s)
            valid.append(i); plist.append(positives_idx[j])
        except Exception as e:
            if j < 3: print(f"  [fail {i}] {type(e).__name__}: {e}", flush=True)
        if (j + 1) % 200 == 0: print(f"  cached {j+1}/{len(items_iter)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"  cached {len(valid)} clips", flush=True)

    pos = np.zeros((len(valid), n_classes), dtype=bool); lab1 = np.zeros(len(valid), dtype=int)
    for j, pl in enumerate(plist):
        for c in pl: pos[j, c] = True
        if not multilabel: lab1[j] = pl[0]

    @torch.inference_mode()
    def fwd(wavnp, suppress):
        inp = proc(audios=wavnp, sampling_rate=48000, return_tensors="pt").to(device)
        MultiAblateCtl.active = suppress; MultiAblateCtl.targets_by_global_idx = targets if suppress else {}
        e = model.get_audio_features(**inp)[0].detach().float().cpu().numpy()
        MultiAblateCtl.active = False
        return e / (np.linalg.norm(e) + 1e-10)

    def metric(scores):  # scores [N, C]
        if multilabel:
            aps = [per_class_ap(scores[:, c], pos[:, c]) for c in range(n_classes) if pos[:, c].any()]
            aps = [a for a in aps if not np.isnan(a)]; return float(np.mean(aps))
        return float((np.argmax(scores, axis=1) == lab1).mean())

    # ----- score all methods per SNR -----
    from dalp_methods import spectral_subtract, dns_enhance
    rows = []
    for s in args.snrs:
        Zv = np.stack([fwd(wav_noisy[s][i], False) for i in valid])   # vanilla
        Zn = np.stack([fwd(wav_noisy[s][i], True) for i in valid])    # NCHI-suppressed
        Zd = np.stack([fwd(spectral_subtract(wav_noisy[s][i], sr=48000), False) for i in valid])  # spectral-sub front-end
        Ze = np.stack([fwd(dns_enhance(wav_noisy[s][i], sr=48000), False) for i in valid])         # learned DNS enhancer FE
        m = dict(snr=s,
                 baseline   = metric(Zv @ C.T),
                 prompt_ens = metric(Zv @ C_ens.T),
                 acevedo    = metric(Zv @ C.T - ACEVEDO_TAU * acevedo_bias[None, :]),
                 denoise    = metric(Zd @ C.T),
                 enhancer   = metric(Ze @ C.T),
                 DAS        = metric(Zv @ C.T + args.das_beta * (Zv @ delta.T)),
                 NCHI       = metric(Zn @ C.T))
        rows.append(m)
        u = "mAP" if multilabel else "acc"
        print(f"  SNR={s:+.0f} | base {m['baseline']*100:.2f} | prompt {m['prompt_ens']*100:.2f} | "
              f"acevedo {m['acevedo']*100:.2f} | denoise {m['denoise']*100:.2f} | enhancer {m['enhancer']*100:.2f} | "
              f"DAS {m['DAS']*100:.2f} | NCHI {m['NCHI']*100:.2f}  ({u})", flush=True)

    for h in handles: h.remove()
    df = pd.DataFrame(rows); df.to_csv(args.out_csv, index=False)
    print(f"\nWrote {args.out_csv}")
    base = df.set_index("snr")["baseline"]
    print("\n=== Δ vs baseline (mean over SNR) ===")
    for mth in ["prompt_ens", "acevedo", "denoise", "enhancer", "DAS", "NCHI"]:
        print(f"  {mth:10s}: {((df.set_index('snr')[mth]-base).mean())*100:+.2f}pt")


if __name__ == "__main__":
    main()
