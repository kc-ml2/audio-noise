# -*- coding: utf-8 -*-
"""NCHI on M2D-CLAP (NTT) — ViT audio tower, a THIRD architecture class
(beyond HTSAT-swin and Dasheng-ViT). Public weights via nttcslab/m2d release v0.5.0.

Audio tower = MAE-style ViT: backbone.blocks[i].attn (timm Attention, .proj + .num_heads).
Per-head ablation zeros the head slice at attn.proj's input — identical mechanism to GLAP.
Audio embedding via encode_clap_audio (16 kHz); text via encode_clap_text.

Modes: probe (audio / margin objective head-ID) and validate (text-prototype zero-shot).
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
RESULTS_DIR = PROJECT_ROOT / "results" / "nchi"; RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from dalp_methods import (load_esc50_items, load_us8k_items, load_gtzan_items,
                           load_cremad_items, load_nsynth_items, load_esc50_heldout,
                           load_noise_clip, load_noise_clip_corpus, mix_at_snr, make_reverb,
                           resample_wav)
from nchi_validate_fsd50k import load_fsd50k_items, per_class_ap

DEFAULT_WEIGHT = str(PROJECT_ROOT / "data" / "m2d" /
                     "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025" / "checkpoint-30.pth")


class M2DAblateCtl:
    active = False
    target_layer_id = -1
    target_head = -1
    targets_by_layer = {}
    head_dim = 64


def make_proj_pre_hook(layer_idx):
    def hook(module, args):
        if not M2DAblateCtl.active: return None
        x = args[0]; d = M2DAblateCtl.head_dim
        if M2DAblateCtl.target_layer_id == layer_idx and M2DAblateCtl.target_head >= 0:
            h = M2DAblateCtl.target_head
            xm = x.clone(); xm[..., h*d:(h+1)*d] = 0.0
            return (xm,) + args[1:]
        heads = M2DAblateCtl.targets_by_layer.get(layer_idx)
        if heads:
            xm = x.clone()
            for h in heads: xm[..., h*d:(h+1)*d] = 0.0
            return (xm,) + args[1:]
        return None
    return hook


def collect_m2d_blocks(model):
    blocks = model.backbone.blocks
    out = []
    for i, blk in enumerate(blocks):
        nh = blk.attn.num_heads
        out.append((i, f"L{i}", nh, blk.attn.proj))
    return out


def make_targets(ranking_csv, top_k, label_to_gidx):
    df = pd.read_csv(ranking_csv).sort_values("mean_delta", ascending=False).head(top_k)
    targets = {}; head_list = []
    for _, r in df.iterrows():
        g = label_to_gidx[r["layer"]]; targets.setdefault(g, []).append(int(r["head"])); head_list.append((r["layer"], int(r["head"])))
    return targets, head_list


def margin(z, y, text_proto, tau):
    sims = text_proto @ z; a = sims / tau; amax = a.max()
    return float(a[y] - (amax + np.log(np.exp(a - amax).sum())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["probe", "validate", "mechanism", "reverb"])
    ap.add_argument("--rt60s", type=float, nargs="+", default=[0.0, 0.3, 0.6, 0.9], help="reverb mode: RT60 sweep")
    ap.add_argument("--weight_file", default=DEFAULT_WEIGHT)
    ap.add_argument("--dataset", default="esc50", choices=["esc50", "us8k", "fsd50k", "gtzan", "cremad", "nsynth", "esc50ho"])
    ap.add_argument("--n_per_class", type=int, default=5)
    ap.add_argument("--n_clips", type=int, default=1000)
    ap.add_argument("--snr_db", type=float, default=0.0)
    ap.add_argument("--snrs", type=float, nargs="+", default=[0, 6, 10])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ranking_csv", default=None)
    ap.add_argument("--top_ks", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--objective", default="audio", choices=["audio", "margin"])
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--prompt_template", default="the sound of {}")
    ap.add_argument("--test_noise", default="demand", choices=["demand", "musan", "tau", "gaussian", "babble", "music"])
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    import torch
    torch.backends.cudnn.enabled = False
    import soundfile as sf
    from portable_m2d import PortableM2D

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading M2D-CLAP from {args.weight_file}...", flush=True)
    model = PortableM2D(weight_file=args.weight_file).to(device).eval()
    # CLAP audio path: audio_proj (AudioSemanticProj, dont_average=True) pools the patch-token
    # sequence itself, so tokens must stay 768-dim. The default flat_features=False flattens the
    # 5 freq-patches into the feature dim (3840) — that is the linear-probe representation and is
    # incompatible with audio_proj. Force the CLAP token representation.
    model.cfg.flat_features = True
    blocks = collect_m2d_blocks(model)
    label_to_gidx = {b[1]: b[0] for b in blocks}
    M2DAblateCtl.head_dim = model.backbone.blocks[0].attn.head_dim if hasattr(model.backbone.blocks[0].attn, "head_dim") \
        else (768 // model.backbone.blocks[0].attn.num_heads)
    handles = [b[3].register_forward_pre_hook(make_proj_pre_hook(b[0])) for b in blocks]
    print(f"  M2D ViT: {len(blocks)} blocks x {blocks[0][2]} heads, head_dim={M2DAblateCtl.head_dim}", flush=True)

    sr = 16000; clip_len = sr * 5

    @torch.inference_mode()
    def forward_audio(wav_np):
        t = torch.tensor(wav_np, dtype=torch.float32, device=device).unsqueeze(0)
        e = model.encode_clap_audio(t)[0].detach().float().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-10)

    @torch.inference_mode()
    def forward_audio_batch(wav_list, bs=64):
        """Batched L2-normed embeddings [N,d] for uniform-length clips — GPU-saturating probe."""
        out = []
        for s in range(0, len(wav_list), bs):
            t = torch.tensor(np.stack(wav_list[s:s+bs]), dtype=torch.float32, device=device)
            e = model.encode_clap_audio(t).detach().float().cpu().numpy()
            out.append(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-10))
        return np.concatenate(out, 0)

    @torch.inference_mode()
    def forward_text(texts):
        e = model.encode_clap_text(texts).detach().float().cpu().numpy()
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-10)

    def load_wav(path):
        wav, srr = sf.read(path)
        if wav.ndim > 1: wav = wav.mean(axis=1)
        if srr != sr:
            wav = resample_wav(wav, srr, sr)
        wav = np.tile(wav, clip_len // len(wav) + 1)[:clip_len] if len(wav) < clip_len else wav[:clip_len]
        return wav.astype(np.float32)

    # ================= MECHANISM =================
    # Replicate the margin-vs-consistency finding on M2D-ViT (3rd architecture).
    if args.mode == "mechanism":
        assert args.ranking_csv
        items = load_esc50_items(n_per_class=args.n_per_class, seed=args.seed)
        meta = pd.read_csv(PROJECT_ROOT / "data" / "ESC-50-master" / "meta" / "esc50.csv")
        cls = meta.sort_values("target")["category"].drop_duplicates().tolist()
        c2i = {c: i for i, c in enumerate(cls)}
        text_proto = forward_text([args.prompt_template.format(c.replace("_", " ").lower()) for c in cls])
        K = args.top_ks[0]
        targets, _ = make_targets(args.ranking_csv, K, label_to_gidx)

        def emb_audio(wav, ablate):
            M2DAblateCtl.target_head = -1
            M2DAblateCtl.targets_by_layer = targets if ablate else {}
            M2DAblateCtl.active = ablate
            z = forward_audio(wav)
            M2DAblateCtl.active = False
            return z

        dm, dc, up = [], [], []
        for i, r in items.iterrows():
            try:
                wav = load_wav(r["abs_path"])
                nz = load_noise_clip(clip_len, np.random.RandomState(i * 31), sr=sr)
                noisy = mix_at_snr(wav, nz, 0.0); y = c2i[r["category"]]
                zc = emb_audio(wav, False); zv = emb_audio(noisy, False); zn = emb_audio(noisy, True)
                mv = margin(zv, y, text_proto, args.tau); mn = margin(zn, y, text_proto, args.tau)
                dm.append(mn - mv); dc.append(float((zc * zn).sum()) - float((zc * zv).sum())); up.append(mn > mv)
            except Exception as e:
                if i < 5: print(f"  [fail {i}] {type(e).__name__}: {e}", flush=True)
        dm, dc = np.array(dm), np.array(dc)
        print(f"\n=== M2D MECHANISM (K={K}, DEMAND@0dB, n={len(dm)}) ===")
        print(f"  Δ margin (NCHI-vanilla):    {dm.mean():+.4f}   ({np.mean(up)*100:.0f}% clips up)")
        print(f"  Δ consistency cos(clean,·): {dc.mean():+.4f}")
        pd.DataFrame(dict(d_margin=dm, d_consistency=dc)).to_csv(args.out_csv, index=False)
        for hh in handles: hh.remove()
        print(f"Wrote {args.out_csv}")
        return

    # ================= REVERB =================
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
        text_proto = forward_text([args.prompt_template.format(c) for c in pretty])
        wav_rev = {rt: {} for rt in args.rt60s}; valid = []; lab = []
        for j, (_, r) in enumerate(items.iterrows()):
            try:
                w = load_wav(r["abs_path"])
                for rt60 in args.rt60s:
                    sid = (args.seed * 7919 + int(rt60 * 1000) + j * 31) % (2**31 - 1)
                    wav_rev[rt60][j] = make_reverb(w, rt60, sr=sr, rng=np.random.RandomState(sid))
                valid.append(j); lab.append(c2i[r["category"]])
            except Exception as e:
                if j < 5: print(f"  [fail {j}] {type(e).__name__}: {e}", flush=True)
        lab = np.array(lab); print(f"  cached {len(valid)} clips", flush=True)

        def emb_r(wav, ablate, targets):
            M2DAblateCtl.target_head = -1
            M2DAblateCtl.targets_by_layer = targets if ablate else {}
            M2DAblateCtl.active = ablate
            z = forward_audio(wav); M2DAblateCtl.active = False; return z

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
        for hh in handles: hh.remove()
        b = pd.DataFrame(rows); base = b[b.K == 0].set_index("rt60")["metric"]; wet = [rt for rt in args.rt60s if rt > 1e-3]
        print(f"\nWrote {args.out_csv}\n=== Δ vs no-ablation (mean over wet RT60) ===")
        for K in args.top_ks:
            d = b[b.K == K].set_index("rt60")["metric"]; print(f"  K={K:>3d}: {np.mean([(d[rt]-base[rt])*100 for rt in wet]):+.2f}pt")
        return

    # ================= PROBE =================
    if args.mode == "probe":
        items = load_esc50_items(n_per_class=args.n_per_class, seed=args.seed)
        text_proto = None
        if args.objective == "margin":
            meta = pd.read_csv(PROJECT_ROOT / "data" / "ESC-50-master" / "meta" / "esc50.csv")
            cls = meta.sort_values("target")["category"].drop_duplicates().tolist()
            text_proto = forward_text([args.prompt_template.format(c.replace("_", " ").lower()) for c in cls])
            print(f"  text proto {text_proto.shape}", flush=True)
        clean, noisy_wavs, true_c, base_m = [], [], [], []
        t0 = time.time()
        for i, r in items.iterrows():
            try:
                wav = load_wav(r["abs_path"])
                nz = load_noise_clip(clip_len, np.random.RandomState((args.seed*7919+i*31) % (2**31-1)), sr=sr)
                noisy = mix_at_snr(wav, nz, args.snr_db)
                ec = forward_audio(wav); en = forward_audio(noisy)
                clean.append(ec); noisy_wavs.append(noisy); ct = int(r["target"]); true_c.append(ct)
                base_m.append(margin(en, ct, text_proto, args.tau) if text_proto is not None else np.nan)
            except Exception as e:
                clean.append(None); noisy_wavs.append(None); true_c.append(-1); base_m.append(np.nan)
                if i < 5: print(f"  [fail {i}] {type(e).__name__}: {e}", flush=True)
            if (i+1) % 50 == 0: print(f"  {i+1}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)
        valid = [i for i in range(len(items)) if clean[i] is not None]
        # Compute baseline cosine once for the valid clips.
        base_cos_arr = np.array([float((clean[i] * forward_audio(noisy_wavs[i])).sum()) for i in valid])
        base_m_arr = np.array(base_m)
        bcf = float(base_cos_arr.mean())
        print(f"  Valid {len(valid)}/{len(items)}; baseline cos={bcf:.4f}", flush=True)
        total = sum(n for _,_,n,_ in blocks); rows=[]; t1=time.time(); nd=0
        valid_noisy = [noisy_wavs[i] for i in valid]      # uniform 5s clips; batched once per head
        for g,label,nh,_ in blocks:
            M2DAblateCtl.target_layer_id = g
            for h in range(nh):
                M2DAblateCtl.target_head = h; M2DAblateCtl.active = True
                sc = np.full(len(valid), np.nan)
                try:
                    Zab = forward_audio_batch(valid_noisy)               # [V,d]
                    for vi,i in enumerate(valid):
                        sc[vi] = margin(Zab[vi], true_c[i], text_proto, args.tau) if args.objective=="margin" else float((clean[i]*Zab[vi]).sum())
                except Exception as e:
                    if nd < 2: print(f"  [ablate batch fail] {type(e).__name__}: {e}", flush=True)
                M2DAblateCtl.active=False
                mask=~np.isnan(sc); bv = base_m_arr[valid] if args.objective=="margin" else base_cos_arr
                d = sc[mask]-bv[mask]
                rows.append(dict(layer=label,head=h,global_block=g,n=int(mask.sum()),
                                 mean_delta=float(d.mean()),sem_delta=float(d.std()/np.sqrt(max(1,len(d)))),
                                 base_cos=bcf))
                nd+=1
                if nd%12==0:
                    print(f"  ablations {nd}/{total} ({(time.time()-t1)/nd:.2f}s/head)", flush=True)
                    pd.DataFrame(rows).to_csv(args.out_csv,index=False)
        M2DAblateCtl.active=False; M2DAblateCtl.target_head=-1
        for hh in handles: hh.remove()
        df=pd.DataFrame(rows); df.to_csv(args.out_csv,index=False)
        df["t"]=df.mean_delta/(df.sem_delta+1e-12)
        print(f"\nWrote {args.out_csv}\nsig noise-channel: {((df.mean_delta>0)&(df.t>2)).sum()}")
        print(df.sort_values('mean_delta',ascending=False).head(12)[['layer','head','mean_delta','sem_delta']].to_string(index=False,float_format='%+.5f'))
        return

    # ================= VALIDATE =================
    assert args.ranking_csv
    if args.dataset == "fsd50k":
        df_items, name_to_idx = load_fsd50k_items(n_clips=args.n_clips, seed=args.seed)
        names = sorted(name_to_idx, key=lambda k: name_to_idx[k]); pretty=[n.replace("_"," ").lower() for n in names]
        nC=len(names); ml=True; it=[(i,r) for i,r in df_items.iterrows()]; pidx=[list(r["label_set"]) for _,r in df_items.iterrows()]
    else:
        _ld={"us8k":load_us8k_items,"gtzan":load_gtzan_items,"cremad":load_cremad_items,
             "nsynth":load_nsynth_items,"esc50ho":load_esc50_heldout}[args.dataset]
        d=_ld(n_per_class=args.n_per_class, seed=args.seed)
        names=d.drop_duplicates("target").sort_values("target")["category"].tolist(); pretty=[n.replace("_"," ").lower() for n in names]
        nC=len(names); ml=False; it=[(i,r) for i,r in d.iterrows()]; pidx=[[int(r["target"])] for _,r in d.iterrows()]
    print(f"  {args.dataset}: {len(it)} clips, {nC} classes", flush=True)
    text_proto = forward_text([args.prompt_template.format(c) for c in pretty])
    wav_noisy={s:{} for s in args.snrs}; valid=[]; plist=[]; t0=time.time()
    for j,(i,r) in enumerate(it):
        try:
            wav=load_wav(r["abs_path"])
            for s in args.snrs:
                sid=(args.seed*7919+int(round(s*1000))+i*31)%(2**31-1)
                nz=load_noise_clip_corpus(args.test_noise, clip_len, np.random.RandomState(sid), sr=sr)
                wav_noisy[s][i]=mix_at_snr(wav,nz,s)
            valid.append(i); plist.append(pidx[j])
        except Exception as e:
            if j<3: print(f"  [fail {i}] {e}", flush=True)
        if (j+1)%200==0: print(f"  cached {j+1}/{len(it)} ({time.time()-t0:.0f}s)", flush=True)
    pos=np.zeros((len(valid),nC),bool); l1=np.zeros(len(valid),int)
    for j,pl in enumerate(plist):
        for c in pl: pos[j,c]=True
        if not ml: l1[j]=pl[0]
    def met(Z):
        S=Z@text_proto.T
        if ml:
            ap_=[per_class_ap(S[:,c],pos[:,c]) for c in range(nC) if pos[:,c].any()]; ap_=[a for a in ap_ if not np.isnan(a)]; return float(np.mean(ap_))
        return float((np.argmax(S,axis=1)==l1).mean())
    rows=[]; mname="mAP" if ml else "acc"
    for s in args.snrs:
        M2DAblateCtl.active=False; M2DAblateCtl.targets_by_layer={}
        Zb=np.stack([forward_audio(wav_noisy[s][i]) for i in valid])
        rows.append(dict(snr=s,K=0,metric=met(Zb))); print(f"  baseline SNR={s:+.0f}: {mname}={met(Zb)*100:.2f}", flush=True)
    for K in args.top_ks:
        tg,_=make_targets(args.ranking_csv,K,label_to_gidx)
        Za={}
        for s in args.snrs:
            M2DAblateCtl.targets_by_layer=tg; M2DAblateCtl.active=True
            Za[s]=np.stack([forward_audio(wav_noisy[s][i]) for i in valid]); M2DAblateCtl.active=False
        for s in args.snrs:
            m=met(Za[s]); b=next(r["metric"] for r in rows if r["K"]==0 and r["snr"]==s)
            rows.append(dict(snr=s,K=K,metric=m)); print(f"  K={K} SNR={s:+.0f}: {mname}={m*100:.2f} (Δ={100*(m-b):+.2f})", flush=True)
        pd.DataFrame(rows).to_csv(args.out_csv,index=False)
    for hh in handles: hh.remove()
    pd.DataFrame(rows).to_csv(args.out_csv,index=False)
    print(f"\nWrote {args.out_csv}")


if __name__ == "__main__":
    main()
