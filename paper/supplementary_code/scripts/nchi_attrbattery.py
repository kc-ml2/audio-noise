# -*- coding: utf-8 -*-
"""Experiment (A) — the ATTRIBUTION BATTERY: is cross-modal margin attribution a NEW, NECESSARY tool?

Central design: HOLD THE INTERVENTION FIXED (per-head clean->noisy drift-subspace projection, top-K,
rank r), and VARY ONLY the SIGNAL used to score/rank heads. Whichever signal ranks the causally-
noise heads first yields the best downstream accuracy recovery. If the cross-modal margin signal
dominates the whole battery -- and in particular beats a UNIMODAL-CAUSAL competitor -- then the
alignment signal is *necessary*, not merely sufficient: denoising / unimodal attribution look at the
wrong quantity.

Signals compared (all -> a per-head score, sorted desc = most noise-like first; same repair applied):
  xmodal-margin  (OURS, cross-modal causal): ablate head -> Delta cross-modal margin      [margin_*.csv]
  unimodal-cons  (KEY competitor, unimodal causal): ablate head -> Delta cos(z_clean,z_noisy) [full_*/audio_*.csv]
  mags-auroc     (correlational): AUROC of err-subspace proximity vs mis-classification   [computed inline]
  drift-norm     (observational): per-head ||h_noisy - h_clean|| / ||h_clean||            [desc_*.csv]
  neg-cos        (observational): -cos(h_clean, h_noisy) directional (in)stability        [desc_*.csv]
  ov-weight      (weight-only): per-head OV-circuit Frobenius gain                         [weightprobe.csv]
  random         (control): seeded shuffle

The intervention/calibration are shared verbatim with nchi_magscompare (imported), so "vary only the
signal" is exact. Also reports Spearman rho of each signal vs the cross-modal-margin scores (how well
each signal tracks the causal truth) + top-K set overlap -- the "observationally invisible" evidence.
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
                          load_esc50_heldout, load_tau_scenes, load_fsd50k_items,
                          load_nsynth_items, load_ravdess_items, load_ravdess_evaluation,
                          load_noise_clip_corpus, mix_at_snr, resample_wav,
                          pipeline_corrupt)
from nchi_magscompare import PJ, make_hook, auroc, build_backbone
LOADERS = {"us8k": load_us8k_items, "gtzan": load_gtzan_items, "esc50ho": load_esc50_heldout,
           "tau": load_tau_scenes, "fsd50k": load_fsd50k_items,
           "nsynth": load_nsynth_items, "ravdess": load_ravdess_items,
           "ravdess_eval": load_ravdess_evaluation}


def csv_scores(path, score_col, label_to_g, negate=False):
    """Read a per-head CSV -> {(g,h): score}. Missing file -> None (signal skipped)."""
    if path is None or not Path(path).exists():
        return None
    df = pd.read_csv(path)
    if score_col not in df.columns or "layer" not in df.columns or "head" not in df.columns:
        return None
    out = {}
    for _, r in df.iterrows():
        if r["layer"] in label_to_g:
            out[(label_to_g[r["layer"]], int(r["head"]))] = (-1.0 if negate else 1.0) * float(r[score_col])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="laion", choices=["laion", "msclap", "glap", "m2d"])
    ap.add_argument("--backbone", default="laion/larger_clap_music_and_speech")
    ap.add_argument("--weight_file", default=str(PROJECT_ROOT / "data" / "m2d" /
                    "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025" / "checkpoint-30.pth"))
    ap.add_argument("--tag", default="music_and_speech", help="backbone tag for default CSV paths")
    ap.add_argument("--dataset", default="us8k", choices=list(LOADERS))
    # signal CSVs (defaults keyed by --tag; missing files are skipped)
    ap.add_argument("--margin_csv", default=None, help="cross-modal margin ablation ranking (ours)")
    ap.add_argument("--consistency_csv", default=None, help="unimodal audio-consistency ablation ranking")
    ap.add_argument("--desc_csv", default=None, help="observational per-head descriptors")
    ap.add_argument("--weight_csv", default=str(RESULTS_DIR / "weightprobe.csv"), help="OV-weight probe")
    ap.add_argument("--rank_r", type=int, default=2)
    ap.add_argument("--top_ks", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--cal_clips", type=int, default=500)
    ap.add_argument("--cal_noise", default="demand")
    ap.add_argument("--n_per_class", type=int, default=40)
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 6, 10, 20])
    ap.add_argument("--test_noise", default="demand")
    ap.add_argument("--prompt_template", default="the sound of {}")
    ap.add_argument("--pipeline_corrupt", default="none", choices=["none", "mulaw", "lowpass4k", "clip", "alias8k"],
                    help="degrade the WHOLE input pipeline (cal + test) — corruption-necessity experiment")
    ap.add_argument("--corrupt_scope", default="all", choices=["all", "test_only"],
                    help="test_only = UNKNOWN-PIPELINE transfer test: calibration (rankings passed in + "
                         "drift subspaces) stays on the CLEAN pipeline; only test audio is corrupted")
    ap.add_argument("--signals", default=None,
                    help="comma list to restrict signals (e.g. 'xmodal-margin,unimodal-cons,random')")
    ap.add_argument("--n_random", type=int, default=1,
                    help=">1 expands 'random' into random_0..random_{n-1} distinct permutations "
                         "(reviewer: random distribution, not one seed) — reuses calibration")
    ap.add_argument("--scores_npz", default=None,
                    help="also save per-clip class similarities (float16) per condition, e.g. for FSD50K mAP")
    ap.add_argument("--per_clip_npz", default=None,
                    help="save per-clip correctness vectors per (snr,signal,K) for paired bootstrap CIs")
    ap.add_argument("--batch_size", type=int, default=64,
                    help="test-path embed batch size (uses backbone embed_batch when available)")
    ap.add_argument("--noise_seed", type=int, default=None,
                    help="independent seed for TEST noise realizations (default: --seed). Combine "
                         "with DEMAND_POOL_SEED_OFFSET for fully independent realization replicates")
    ap.add_argument("--calibration_seed", type=int, default=None,
                    help="ESC-50 item/split seed for drift fitting (default: --seed)")
    ap.add_argument("--drift_noise_seed", type=int, default=None,
                    help="independent clean-to-noisy drift-pair seed (default: --seed)")
    ap.add_argument("--test_item_seed", type=int, default=None,
                    help="test subset seed where the loader samples (default: --seed)")
    ap.add_argument("--random_seed", type=int, default=None,
                    help="random-head ranking seed (default: --seed + 1)")
    ap.add_argument("--metadata_json", default=None,
                    help="write serialized clip IDs, ranking paths, and all seeds")
    ap.add_argument("--cal_clip_ids", default=None,
                    help="optional JSON list of ESC-50 filenames for drift calibration")
    ap.add_argument("--save_cal_clip_ids", default=None,
                    help="write the selected drift-calibration filenames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()
    calibration_seed = args.seed if args.calibration_seed is None else args.calibration_seed
    drift_noise_seed = args.seed if args.drift_noise_seed is None else args.drift_noise_seed
    test_item_seed = args.seed if args.test_item_seed is None else args.test_item_seed
    random_seed = args.seed + 1 if args.random_seed is None else args.random_seed

    # default signal CSV paths from tag
    if args.margin_csv is None:
        args.margin_csv = str(RESULTS_DIR / f"margin_{args.tag}_esc50_snr0.csv")
    if args.consistency_csv is None:
        c1 = RESULTS_DIR / f"full_{args.tag}_esc50_snr0.csv"
        c2 = RESULTS_DIR / f"audio_{args.tag}_esc50_snr0.csv"
        args.consistency_csv = str(c1 if c1.exists() else c2)
    if args.desc_csv is None:
        args.desc_csv = str(RESULTS_DIR / f"desc_{args.tag}.csv")

    import torch, soundfile as sf
    torch.backends.cudnn.enabled = False
    # cap intra-op threads so N concurrent processes don't oversubscribe the CPU (OMP_NUM_THREADS
    # alone does NOT limit torch's own pool -> the CLAP CPU-mel would spawn ~cores threads/process).
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    bk = build_backbone(args.arch, args.backbone, args.weight_file, args.prompt_template, device)
    embed, cap_embed, text_feats = bk["embed"], bk["cap_embed"], bk["text_feats"]
    embed_batch = bk.get("embed_batch")           # None -> per-clip fallback in correct_vec
    featurize_batch = bk.get("featurize_batch")   # split slow-mel from fast-transformer (laion)
    embed_from_features = bk.get("embed_from_features")
    blocks, sr = bk["blocks"], bk["sr"]
    if args.pipeline_corrupt != "none" and args.corrupt_scope == "all":
        # every waveform the model sees passes through the degraded pipeline (cal clean+noisy, test)
        _embed0, _cap0 = embed, cap_embed
        embed = lambda w: _embed0(pipeline_corrupt(w, args.pipeline_corrupt, sr))
        cap_embed = lambda w: _cap0(pipeline_corrupt(w, args.pipeline_corrupt, sr))
        if embed_batch is not None:
            _eb0 = embed_batch
            embed_batch = lambda ws: _eb0([pipeline_corrupt(w, args.pipeline_corrupt, sr) for w in ws])
        if featurize_batch is not None:
            _fb0 = featurize_batch
            featurize_batch = lambda ws: _fb0([pipeline_corrupt(w, args.pipeline_corrupt, sr) for w in ws])
        print(f"  PIPELINE CORRUPTION ACTIVE: {args.pipeline_corrupt}", flush=True)
    elif args.pipeline_corrupt != "none":
        print(f"  PIPELINE CORRUPTION on TEST ONLY (transfer test): {args.pipeline_corrupt}", flush=True)
    label_to_g = {b[1]: b[0] for b in blocks}
    for (g, lbl, nh, mod) in blocks:
        PJ.nh[g] = nh; mod.register_forward_pre_hook(make_hook(g))
    clip_len = sr * 5
    allheads = [(g, h) for (g, _, nh, _) in blocks for h in range(nh)]

    def load_wav(path):
        wav, srr = sf.read(path)
        if getattr(wav, "ndim", 1) > 1: wav = wav.mean(axis=1)
        if srr != sr:
            wav = resample_wav(wav, srr, sr)
        wav = wav.astype(np.float32)
        return np.tile(wav, clip_len//len(wav)+1)[:clip_len] if len(wav) < clip_len else wav[:clip_len]

    # ================= CALIBRATION (ESC-50 noisy@0dB, labeled) =================
    # builds the FIXED repair (drift subspace B_drift per head) + the inline MAGS-AUROC signal.
    print(f"Calibrating on {args.cal_clips} ESC-50 pairs ({args.cal_noise}@0dB)...", flush=True)
    cal = load_esc50_items(n_per_class=max(1, args.cal_clips//50), seed=calibration_seed).head(args.cal_clips)
    if args.cal_clip_ids:
        import json
        selected = json.loads(Path(args.cal_clip_ids).read_text())
        lookup = {name: order for order, name in enumerate(selected)}
        cal = cal[cal["filename"].isin(lookup)].copy()
        cal["_order"] = cal["filename"].map(lookup)
        cal = cal.sort_values("_order").drop(columns="_order").reset_index(drop=True)
        if len(cal) != len(selected):
            missing = sorted(set(selected) - set(cal["filename"]))
            raise ValueError(f"drift calibration clip IDs unavailable: {missing[:5]}")
    if args.save_cal_clip_ids:
        import json
        Path(args.save_cal_clip_ids).write_text(json.dumps(cal["filename"].tolist(), indent=2))
    cal_names = [c.replace("_", " ").lower() for c in
                 cal.drop_duplicates("target").sort_values("target")["category"].tolist()]
    Ccal = text_feats(cal_names)
    lbl2idx = {t: i for i, t in enumerate(sorted(cal["target"].unique()))}

    drift = {gh: [] for gh in allheads}
    noisy_acts = {gh: [] for gh in allheads}
    clip_lbl, clip_correct = [], []
    for k, (_, r) in enumerate(cal.iterrows()):
        try:
            wav = load_wav(r["abs_path"])
            sid = (drift_noise_seed * 7919 + k * 131 + 7) % (2**31 - 1)
            nz = load_noise_clip_corpus(args.cal_noise, clip_len, np.random.RandomState(sid), sr=sr)
            noisy = mix_at_snr(wav, nz, 0.0)
            capc = cap_embed(wav); capn = cap_embed(noisy)
            zc = embed(noisy)
        except Exception as e:
            if k < 3: print(f"  [cal fail] {type(e).__name__}: {e}", flush=True)
            continue
        for gh in allheads:
            drift[gh].append(capn[gh] - capc[gh]); noisy_acts[gh].append(capn[gh])
        yi = lbl2idx[r["target"]]; pred = int((zc @ Ccal.T).argmax())
        clip_lbl.append(yi); clip_correct.append(int(pred == yi))
    clip_lbl = np.array(clip_lbl); clip_correct = np.array(clip_correct)
    ncal = len(clip_lbl)
    print(f"  {ncal} calib clips; base calib acc={clip_correct.mean()*100:.1f}%", flush=True)

    rng = np.random.RandomState(calibration_seed); perm = rng.permutation(ncal)
    fit_idx, ho_idx = perm[:ncal*3//4], perm[ncal*3//4:]

    # ---- FIXED repair: drift subspace per head (uncentered SVD, top rank_r) ----
    B_drift, B_err, MU_c = {}, {}, {}
    for gh in allheads:
        A = np.stack(noisy_acts[gh]); D = np.stack(drift[gh])
        _, _, Vt = np.linalg.svd(D[fit_idx], full_matrices=False)
        B_drift[gh] = Vt[:args.rank_r]
        corr = clip_correct[fit_idx].astype(bool); lab = clip_lbl[fit_idx]; Af = A[fit_idx]
        muc = Af[corr].mean(0) if corr.any() else Af.mean(0); MU_c[gh] = muc
        diffs = []
        for c in np.unique(lab):
            m = (lab == c); ce = m & (~corr); cc = m & corr
            if ce.sum() >= 1 and cc.sum() >= 1:
                diffs.append(Af[ce].mean(0) - Af[cc].mean(0))
        if diffs:
            _, _, Vte = np.linalg.svd(np.stack(diffs), full_matrices=False)
            B_err[gh] = Vte[:min(args.rank_r, Vte.shape[0])]
        else:
            B_err[gh] = B_drift[gh]

    # ---- inline MAGS-AUROC signal: err-subspace proximity vs incorrect-label, held-out split ----
    y_ho = 1 - clip_correct[ho_idx]
    mags_score = {}
    for gh in allheads:
        Aho = np.stack([noisy_acts[gh][i] for i in ho_idx]); cen = Aho - MU_c[gh]
        d = np.sum((cen @ B_err[gh].T)**2, axis=1)
        mags_score[gh] = auroc(d, y_ho)

    # ================= ASSEMBLE SIGNALS (per-head score dicts) =================
    signals = {}
    margin = csv_scores(args.margin_csv, "mean_delta", label_to_g)
    if margin: signals["xmodal-margin"] = margin
    cons = csv_scores(args.consistency_csv, "mean_delta", label_to_g)
    if cons: signals["unimodal-cons"] = cons
    signals["mags-auroc"] = mags_score
    dn = csv_scores(args.desc_csv, "drift", label_to_g)
    if dn: signals["drift-norm"] = dn
    nc = csv_scores(args.desc_csv, "cos", label_to_g, negate=True)   # low cos = unstable = noise-like
    if nc: signals["neg-cos"] = nc
    ov = csv_scores(args.weight_csv, "ov_frob", label_to_g)
    if ov and len(ov) == len(allheads): signals["ov-weight"] = ov
    rs = np.random.RandomState(random_seed)
    if args.n_random > 1:
        for ri in range(args.n_random):
            signals[f"random_{ri}"] = {gh: float(v) for gh, v in zip(allheads, rs.permutation(len(allheads)))}
    else:
        signals["random"] = {gh: float(v) for gh, v in zip(allheads, rs.permutation(len(allheads)))}
    if args.signals:
        keep = [s.strip() for s in args.signals.split(",")]
        signals = {k: v for k, v in signals.items()
                   if k in keep or (args.n_random > 1 and k.startswith("random_"))}

    def order_of(score):
        # only heads with a score; sort desc (most noise-like first)
        return [gh for gh, _ in sorted(score.items(), key=lambda kv: -kv[1])]
    orders = {name: order_of(sc) for name, sc in signals.items()}

    # ---- Spearman rho + top-K overlap of each signal vs the cross-modal-margin truth ----
    from scipy.stats import spearmanr
    print("\n=== SIGNAL vs cross-modal-margin (how well each tracks the causal truth) ===", flush=True)
    if "xmodal-margin" in signals:
        ref = signals["xmodal-margin"]
        common0 = [gh for gh in allheads if gh in ref]
        for name, sc in signals.items():
            common = [gh for gh in common0 if gh in sc]
            if len(common) < 5: continue
            rho = spearmanr([ref[gh] for gh in common], [sc[gh] for gh in common])[0]
            k = min(40, len(common))
            top_ref = set(order_of(ref)[:k]); top_sc = set([gh for gh in orders[name] if gh in ref][:k])
            print(f"  {name:16s}: rho={rho:+.3f}  top-{k} overlap {len(top_ref & top_sc)}/{k}", flush=True)

    # ================= TEST =================
    items = LOADERS[args.dataset](n_per_class=args.n_per_class, seed=test_item_seed)
    multilabel = "label_ids" in items.columns
    if multilabel:
        # FSD50K-style: prototypes span the FULL class vocabulary; correctness is top-1-in-labels.
        vocab = items.attrs["vocab"]
        names = [c.replace("_", " ").lower() for c in vocab]
    else:
        names = [c.replace("_", " ").lower() for c in
                 items.drop_duplicates("target").sort_values("target")["category"].tolist()]
    C = text_feats(names)
    cache = []
    test_clip_ids = []
    for _, r in items.iterrows():
        try:
            w = load_wav(r["abs_path"])
            lset = set(r["label_ids"]) if multilabel else None
            cache.append((w, int(r["target"]), lset))
            test_clip_ids.append(str(r.get("filename", r["abs_path"])))
        except Exception:
            pass
    ys = np.array([y for _, y, _ in cache])
    label_sets = [ls for _, _, ls in cache]
    print(f"\n=== TEST {args.dataset}: {len(cache)} clips, {len(names)} classes"
          f"{' (MULTILABEL top-1-in-labels)' if multilabel else ''}; "
          f"signals: {list(signals)}; batch={args.batch_size if embed_batch else 1} ===", flush=True)

    def set_condition(order, K):
        PJ.targets = {}; PJ.B = {}; PJ.mu = {}
        for (g, h) in order[:K]:
            PJ.targets.setdefault(g, []).append(h)
            PJ.B[(g, h)] = B_drift[(g, h)]; PJ.mu[(g, h)] = np.zeros_like(B_drift[(g, h)][0])

    # When a backbone exposes featurize/embed_from_features (laion: slow CPU mel + fast GPU
    # transformer), the mel is computed ONCE per noisy set (feats) and reused across every
    # (signal,K) condition -- the intervention lives in the transformer, not the mel. This turns
    # the ~10 re-embeds per SNR from 10x mel into 1x mel + 10x transformer (a ~10x speedup on the
    # CLAP CPU-mel bottleneck). GLAP has no such split and uses embed_batch directly.
    use_feat_cache = featurize_batch is not None and embed_from_features is not None

    def featurize_all(wavs):
        if not use_feat_cache:
            return None
        return [featurize_batch(wavs[i:i + args.batch_size]) for i in range(0, len(wavs), args.batch_size)]

    def embed_all(wavs, feats):
        if feats is not None:                                   # cached-mel path (laion)
            return np.concatenate([embed_from_features(fc) for fc in feats], 0)
        if embed_batch is None:                                 # per-clip fallback
            return np.stack([embed(w) for w in wavs])
        return np.concatenate([embed_batch(wavs[i:i + args.batch_size])
                               for i in range(0, len(wavs), args.batch_size)], 0)

    scores = {}            # "snr|signal|K" -> [N, C] similarities (only with --scores_npz)

    def correct_vec(wavs, feats, key=None):
        sims = embed_all(wavs, feats) @ C.T
        if args.scores_npz and key is not None:
            scores[key] = sims.astype(np.float16)
        preds = sims.argmax(1)
        if multilabel:
            return np.array([int(p in label_sets[i]) for i, p in enumerate(preds)], dtype=np.int8)
        return (preds == ys).astype(np.int8)

    per_clip = {}          # "snr|signal|K" -> per-clip 0/1 vector (paired bootstrap input)
    rows = []
    for snr in args.snrs:
        noisy = []
        ns = args.seed if args.noise_seed is None else args.noise_seed
        for i, (wav, y, _) in enumerate(cache):
            sid = (ns*7919 + int(round(snr*1000)) + i*31) % (2**31-1)
            nz = load_noise_clip_corpus(args.test_noise, clip_len, np.random.RandomState(sid), sr=sr)
            mixed = mix_at_snr(wav, nz, snr)
            if args.pipeline_corrupt != "none" and args.corrupt_scope == "test_only":
                mixed = pipeline_corrupt(mixed, args.pipeline_corrupt, sr)
            noisy.append(mixed)
        feats = featurize_all(noisy)          # SLOW mel once per SNR (laion); None for glap
        PJ.active = False
        bvec = correct_vec(noisy, feats, f"{snr}|base|0"); base = float(bvec.mean())
        per_clip[f"{snr}|base|0"] = bvec
        for K in args.top_ks:
            rec = {"dataset": args.dataset, "snr": snr, "K": K, "base": base}
            line = []
            for name, order in orders.items():
                set_condition(order, K); PJ.active = True
                v = correct_vec(noisy, feats, f"{snr}|{name}|{K}"); PJ.active = False
                per_clip[f"{snr}|{name}|{K}"] = v
                a = float(v.mean())
                rec[name] = a; line.append(f"{name}:{(a-base)*100:+.1f}")
            rows.append(rec)
            print(f"  SNR={snr:+.0f} K={K:<3} base {base*100:.1f} | " + " ".join(line), flush=True)
    if args.scores_npz:
        extra = {}
        if multilabel:
            mh = np.zeros((len(label_sets), C.shape[0]), dtype=np.int8)
            for i, ls in enumerate(label_sets):
                mh[i, list(ls)] = 1
            extra["multi_hot"] = mh
        np.savez_compressed(args.scores_npz, **extra, **scores)
    if args.per_clip_npz:
        np.savez_compressed(args.per_clip_npz, ys=ys, **per_clip)
        print(f"per-clip vectors -> {args.per_clip_npz}", flush=True)

    out = pd.DataFrame(rows)
    outpath = args.out_csv or str(RESULTS_DIR / f"attrbattery_{args.tag}_{args.dataset}.csv")
    out.to_csv(outpath, index=False)
    if args.metadata_json:
        import json
        metadata = {
            "dataset": args.dataset,
            "arch": args.arch,
            "backbone": args.backbone,
            "pipeline_corrupt": args.pipeline_corrupt,
            "corrupt_scope": args.corrupt_scope,
            "cal_noise": args.cal_noise,
            "test_noise": args.test_noise,
            "seeds": {
                "base": args.seed,
                "calibration_items": calibration_seed,
                "drift_noise": drift_noise_seed,
                "test_items": test_item_seed,
                "test_noise": args.seed if args.noise_seed is None else args.noise_seed,
                "random_ranking": random_seed,
                "demand_pool_offset": int(os.environ.get("DEMAND_POOL_SEED_OFFSET", "0")),
            },
            "calibration_clip_ids": [str(v) for v in cal.get("filename", cal["abs_path"]).tolist()],
            "test_clip_ids": test_clip_ids,
            "test_actors": (sorted(set(int(v) for v in items["actor"]))
                            if "actor" in items.columns else None),
            "n_test": len(test_clip_ids),
            "prompt_template": args.prompt_template,
            "classification_score": "true_class_logprob (encoded in the supplied historical ranking)",
            "drift_calibration_clip_ids_file": args.cal_clip_ids,
            "ranking_files": {
                "margin": args.margin_csv,
                "unimodal": args.consistency_csv,
                "descriptors": args.desc_csv,
                "weights": args.weight_csv,
            },
            "rank_r": args.rank_r,
            "top_ks": args.top_ks,
            "snrs": args.snrs,
            "n_random": args.n_random,
            "output_csv": outpath,
            "per_clip_npz": args.per_clip_npz,
        }
        Path(args.metadata_json).write_text(json.dumps(metadata, indent=2))
        print(f"metadata -> {args.metadata_json}", flush=True)

    print("\n=== MEAN Delta (SNR<=10) by signal, by K  [the attribution battery] ===", flush=True)
    nz = out[out.snr <= 10]
    for K in args.top_ks:
        s = nz[nz.K == K]
        ranked = sorted(signals, key=lambda n: -(s[n]-s["base"]).mean())
        print(f"  K={K:<3}: " + " | ".join(f"{n} {(s[n]-s['base']).mean()*100:+.2f}" for n in ranked), flush=True)
    print("\n=== BEST-K mean Delta (SNR<=10) per signal ===", flush=True)
    best = {n: max((nz[nz.K == K][n]-nz[nz.K == K]["base"]).mean()*100 for K in args.top_ks) for n in signals}
    for n in sorted(best, key=lambda n: -best[n]):
        tag = "  <-- OURS" if n == "xmodal-margin" else ("  (unimodal-causal)" if n == "unimodal-cons" else "")
        print(f"  {n:16s}: {best[n]:+.2f}{tag}", flush=True)
    print(f"\nWrote {outpath}", flush=True)


if __name__ == "__main__":
    main()
