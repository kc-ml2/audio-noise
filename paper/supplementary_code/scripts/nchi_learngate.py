# -*- coding: utf-8 -*-
"""NCHI-LG: LEARNABLE per-head gating (vs hard top-K / fixed-soft suppression).

Motivation: hard zero-ablation is peaky (great at the right K, falls off a cliff) and
fixed-soft (s=const) is robust-but-blunt. A learned continuous gate g_h in (0,1) PER HEAD
gets both — and removes the K and s hyperparameters. Subsumes hard (g in {0,1}) and soft
(g=const) as special cases.

Method (still frozen backbone — only ~Nheads scalar params learned):
  - Freeze the CLAP audio+text encoders entirely.
  - Insert a learnable gate g_h = sigmoid(raw_h), init ~1 (no-op), multiplying each head's
    output slice at attention.output input (same hook point NCHI zeros).
  - Train raw on the CALIBRATION set (ESC-50 @ train_noise) by MAXIMIZING the discriminative
    text-margin on NOISY clips:  margin(z,y)=cos(z,C_y)/tau - logsumexp_c cos(z,C_c)/tau.
  - L1-toward-1 sparsity reg (lam*(1-g)) keeps it conservative: suppress a head only if it
    clearly helps the noisy margin.
  - Validate with gates FIXED on held-out datasets/noise; compare base vs learned.

This is the learnable generalization of nchi_textproto's hard/soft suppression.
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
RESULTS_DIR = PROJECT_ROOT / "results" / "nchi"; RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from dalp_methods import (load_esc50_items, load_us8k_items, load_gtzan_items,
                          load_cremad_items, load_nsynth_items, load_esc50_heldout,
                          load_noise_clip_corpus, mix_at_snr)
from nchi_validate import collect_block_meta

ESC50_META = PROJECT_ROOT / "data" / "ESC-50-master" / "meta" / "esc50.csv"


class GateCtl:
    """Gates live ONLY on the NCHI-ranked candidate heads (Option B). Every other head is
    fixed at gate=1 (untouched). The gate vector has one entry per candidate; the ranking
    decides WHICH heads, the learned gate decides HOW HARD to suppress each."""
    active = False
    gates = None        # torch tensor [n_candidates] in (0,1), carries grad when training
    nheads = {}         # gidx -> n_heads
    hi = {}             # gidx -> LongTensor of candidate head indices in that block
    pi = {}             # gidx -> LongTensor of param indices (into gates) for those heads


def make_gate_hook(gidx):
    def hook(module, args):
        if not GateCtl.active or GateCtl.gates is None or gidx not in GateCtl.hi:
            return None
        x = args[0]
        nh = GateCtl.nheads[gidx]; d = x.shape[-1] // nh
        ones = x.new_ones(nh)
        gseg = ones.index_copy(0, GateCtl.hi[gidx], GateCtl.gates[GateCtl.pi[gidx]])  # diff wrt gates
        scale = gseg.repeat_interleave(d)           # [nh*d]
        return (x * scale,) + args[1:]
    return hook


LOADERS = {"esc50": load_esc50_items, "esc50ho": load_esc50_heldout, "us8k": load_us8k_items,
           "gtzan": load_gtzan_items, "cremad": load_cremad_items, "nsynth": load_nsynth_items}


def class_names_for(ds, items_df):
    if ds in ("esc50", "esc50ho"):
        meta = pd.read_csv(ESC50_META)
        raw = meta.sort_values("target")["category"].drop_duplicates().tolist()
    else:
        raw = items_df.drop_duplicates("target").sort_values("target")["category"].tolist()
    return [n.replace("_", " ").lower() for n in raw]


def load_wav(path, sf, sr_target=48000, clip_len=None):
    clip_len = clip_len or sr_target * 5
    wav, sr = sf.read(path)
    if getattr(wav, "ndim", 1) > 1: wav = wav.mean(axis=1)
    if sr != sr_target:
        ratio = sr_target / sr; nl = int(len(wav) * ratio)
        wav = wav[(np.arange(nl) / ratio).astype(np.int64).clip(0, len(wav) - 1)]
    wav = wav.astype(np.float32)
    return np.tile(wav, clip_len // len(wav) + 1)[:clip_len] if len(wav) < clip_len else wav[:clip_len]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="laion/larger_clap_music_and_speech")
    ap.add_argument("--train_dataset", default="esc50", help="calibration set for gate learning")
    ap.add_argument("--train_n_per_class", type=int, default=5)
    ap.add_argument("--train_noise", default="demand", choices=["demand", "musan", "tau", "gaussian", "babble", "music"])
    ap.add_argument("--train_snr", type=float, default=0.0)
    ap.add_argument("--dataset", default="us8k", help="validation set")
    ap.add_argument("--n_per_class", type=int, default=50)
    ap.add_argument("--test_noise", default="demand", choices=["demand", "musan", "tau", "gaussian", "babble", "music"])
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 6, 10])
    ap.add_argument("--prompt_template", default="the sound of {}")
    ap.add_argument("--ranking_csv", required=True, help="NCHI margin ranking; candidate heads = top-n_candidates")
    ap.add_argument("--n_candidates", type=int, default=60, help="how many top-ranked heads get a learnable gate")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=0.5, help="L1-toward-1 sparsity weight")
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_csv", default=str(RESULTS_DIR / "learngate.csv"))
    ap.add_argument("--gates_out", default=None)
    args = ap.parse_args()

    import torch, soundfile as sf
    torch.backends.cudnn.enabled = False
    from transformers import AutoProcessor, ClapModel
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    rng = np.random.RandomState(args.seed)

    print(f"Loading {args.backbone}...", flush=True)
    proc = AutoProcessor.from_pretrained(args.backbone)
    model = ClapModel.from_pretrained(args.backbone).to(device).eval()
    model.requires_grad_(False)                       # freeze backbone

    blocks = collect_block_meta(model)
    label_to_gidx = {b[1]: b[0] for b in blocks}
    for (g, label, nh, mod) in blocks:
        GateCtl.nheads[g] = nh
        mod.register_forward_pre_hook(make_gate_hook(g))

    # candidate heads = top-n_candidates from the NCHI margin ranking
    rdf = pd.read_csv(args.ranking_csv).sort_values("mean_delta", ascending=False).head(args.n_candidates)
    cand_by_block = {}                                  # gidx -> list[(head, param_idx)]
    cand_list = []
    for pidx, (_, r) in enumerate(rdf.iterrows()):
        gidx = label_to_gidx[r["layer"]]; head = int(r["head"])
        cand_by_block.setdefault(gidx, []).append((head, pidx)); cand_list.append((r["layer"], head))
    n_cand = len(cand_list)
    for gidx, pairs in cand_by_block.items():
        GateCtl.hi[gidx] = torch.tensor([h for h, _ in pairs], device=device, dtype=torch.long)
        GateCtl.pi[gidx] = torch.tensor([p for _, p in pairs], device=device, dtype=torch.long)
    print(f"  {len(blocks)} blocks; gating {n_cand} ranked candidate heads "
          f"across {len(cand_by_block)} blocks", flush=True)

    sr_target = 48000; clip_len = sr_target * 5

    def text_protos(class_names):
        texts = [args.prompt_template.format(c) for c in class_names]
        GateCtl.active = False
        outs = []
        with torch.inference_mode():
            for i in range(0, len(texts), 64):
                tok = proc.tokenizer(texts[i:i+64], padding=True, return_tensors="pt").to(device)
                outs.append(model.get_text_features(**tok).float())
        P = torch.cat(outs, 0)
        return P / P.norm(dim=-1, keepdim=True).clamp_min(1e-10)

    def encode_audio(wavs, grad):
        inp = proc(audios=wavs, sampling_rate=sr_target, return_tensors="pt").to(device)
        ctx = torch.enable_grad() if grad else torch.inference_mode()
        with ctx:
            emb = model.get_audio_features(**inp).float()
        return emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-10)

    # ---------- gate parameter (one per candidate head) ----------
    raw = torch.full((n_cand,), 4.0, device=device, requires_grad=True)   # sigmoid(4)=0.982 ~ no-op start
    opt = torch.optim.Adam([raw], lr=args.lr)

    # ---------- training data (calibration) ----------
    tr_items = LOADERS[args.train_dataset](n_per_class=args.train_n_per_class, seed=args.seed)
    tr_names = class_names_for(args.train_dataset, tr_items)
    tr_proto = text_protos(tr_names)
    tr_cls = tr_items.drop_duplicates("target").sort_values("target")["category"].tolist()
    cls_to_idx = {c: i for i, c in enumerate(tr_cls)}
    print(f"  train {args.train_dataset}: {len(tr_items)} clips, {len(tr_names)} classes, "
          f"noise={args.train_noise}@{args.train_snr}dB", flush=True)

    tr = []
    for k, (_, r) in enumerate(tr_items.iterrows()):
        try:
            wav = load_wav(r["abs_path"], sf, sr_target, clip_len)
            nz = load_noise_clip_corpus(args.train_noise, clip_len, np.random.RandomState(k * 131 + 7), sr=sr_target)
            tr.append((mix_at_snr(wav, nz, args.train_snr), cls_to_idx[r["category"]]))
        except Exception as e:
            if k < 5: print(f"   [tr fail] {type(e).__name__}: {e}", flush=True)
    print(f"  cached {len(tr)} noisy train clips", flush=True)

    # ---------- train gates ----------
    for ep in range(args.epochs):
        order = rng.permutation(len(tr)); tot_m = 0.0; nb = 0
        for s in range(0, len(tr), args.batch):
            idx = order[s:s + args.batch]
            wavs = [tr[i][0] for i in idx]; ys = torch.tensor([tr[i][1] for i in idx], device=device)
            GateCtl.gates = torch.sigmoid(raw); GateCtl.active = True
            emb = encode_audio(wavs, grad=True)                 # [B,D]
            GateCtl.active = False
            a = (emb @ tr_proto.t()) / args.tau                 # [B,C]
            margin = a.gather(1, ys[:, None]).squeeze(1) - torch.logsumexp(a, dim=1)
            gate = torch.sigmoid(raw)
            loss = -margin.mean() + args.lam * (1.0 - gate).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot_m += float(margin.mean()); nb += 1
        g = torch.sigmoid(raw).detach()
        print(f"  ep{ep+1}/{args.epochs} margin={tot_m/max(nb,1):+.3f} "
              f"gates<0.5:{int((g<0.5).sum())} <0.9:{int((g<0.9).sum())} min={float(g.min()):.3f}", flush=True)

    learned = torch.sigmoid(raw).detach()
    if args.gates_out:
        np.save(args.gates_out, learned.cpu().numpy())
    print(f"  learned gates: {int((learned<0.5).sum())} heads <0.5, {int((learned<0.9).sum())} <0.9", flush=True)

    # ---------- validation ----------
    va_items = LOADERS[args.dataset](n_per_class=args.n_per_class, seed=args.seed)
    va_names = class_names_for(args.dataset, va_items)
    va_proto = text_protos(va_names)
    va_cls = va_items.drop_duplicates("target").sort_values("target")["category"].tolist()
    v2i = {c: i for i, c in enumerate(va_cls)}
    print(f"  val {args.dataset}: {len(va_items)} clips, {len(va_names)} classes, noise={args.test_noise}", flush=True)

    cache = []
    for k, (_, r) in enumerate(va_items.iterrows()):
        try:
            wav = load_wav(r["abs_path"], sf, sr_target, clip_len); cache.append((wav, v2i[r["category"]], k))
        except Exception:
            pass

    def eval_acc(snr, use_gates):
        GateCtl.gates = learned if use_gates else None
        correct = 0; n = 0
        for s in range(0, len(cache), 32):
            chunk = cache[s:s + 32]
            wavs = [mix_at_snr(w, load_noise_clip_corpus(args.test_noise, clip_len,
                    np.random.RandomState((args.seed*7919 + int(round(snr*1000)) + kk*31) % (2**31-1)), sr=sr_target), snr)
                    for (w, _, kk) in chunk]
            ys = np.array([y for (_, y, _) in chunk])
            GateCtl.active = use_gates
            emb = encode_audio(wavs, grad=False)
            GateCtl.active = False
            sims = (emb @ va_proto.t()).cpu().numpy()
            correct += int((sims.argmax(1) == ys).sum()); n += len(ys)
        return correct / max(n, 1)

    rows = []
    for snr in args.snrs:
        b = eval_acc(snr, False); l = eval_acc(snr, True)
        rows.append({"snr": snr, "base": b, "learned": l, "delta": l - b})
        print(f"  SNR={snr:+.0f}: base={b*100:.2f}% learned={l*100:.2f}% Δ={(l-b)*100:+.2f}pt", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} | mean Δ = {out['delta'].mean()*100:+.2f}pt", flush=True)


if __name__ == "__main__":
    main()
