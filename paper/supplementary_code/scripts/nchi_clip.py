# -*- coding: utf-8 -*-
"""CLIP port of the RELIABILITY-ASYMMETRY battery (vision-text; generalize beyond audio).

Mirror of the audio protocol on openai/clip-vit-large-patch14 (vision tower 24 layers x 16 heads,
head_dim 64), CIFAR-100 zero-shot ("a photo of a {}"). Environmental noise = additive Gaussian
pixel noise (sigma sweep = the SNR axis). Pipeline corruptions (--pipeline):
  none | jpeg10 (JPEG quality-10 re-encode) | nearestresize (224->112->224 NEAREST, aliasing analog)
  | blur (Gaussian radius 2).
Per condition: (1) zero-ablation head rankings for BOTH signals in one pass — cross-modal margin
Delta + unimodal consistency Delta cos(z_cleanref, z_noisy); (2) clean->noisy drift subspaces;
(3) battery: drift-projection repair with margin / consistency / random rankings, Δ zero-shot acc.
"""
from __future__ import annotations
import argparse, io, os, time
from pathlib import Path
import numpy as np

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "nchi"; RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


class HK:
    capture = False
    cls_capture = False
    cap = {}            # l -> np [B, nh, hd] per-sample per-head means (over tokens) or CLS
    active = False
    mode = "project"    # project | zero
    targets = {}        # l -> [h]
    B = {}              # (l,h) -> np [r, hd]
    nh = 16
    hd = 64


def make_hook(l):
    def hook(module, args_):
        import torch
        x = args_[0]                                   # [B, seq, embed]
        if HK.capture:
            Bb, S, E = x.shape
            v = x.view(Bb, S, HK.nh, HK.hd)
            HK.cap[l] = (v[:, 0] if HK.cls_capture else v.mean(1)).detach().float().cpu().numpy()
            return None
        if not HK.active or l not in HK.targets:
            return None
        x = x.clone()
        for h in HK.targets[l]:
            sl = slice(h * HK.hd, (h + 1) * HK.hd)
            if HK.mode == "zero":
                x[..., sl] = 0.0
            else:
                key = (l, h)
                if key in HK.B:
                    seg = x[..., sl]
                    V = torch.tensor(HK.B[key], dtype=seg.dtype, device=seg.device)
                    x[..., sl] = seg - (seg @ V.t()) @ V
        return (x,) + args_[1:]
    return hook


def pipeline_img(arr_u8, kind):
    """arr_u8: HxWx3 uint8 at 224. Returns corrupted uint8 (the degraded delivery chain)."""
    if kind == "none":
        return arr_u8
    from PIL import Image, ImageFilter
    im = Image.fromarray(arr_u8)
    if kind == "jpeg10":
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=10); buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"))
    if kind == "nearestresize":
        return np.array(im.resize((112, 112), Image.NEAREST).resize((224, 224), Image.NEAREST))
    if kind == "blur":
        return np.array(im.filter(ImageFilter.GaussianBlur(radius=2)))
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--dataset", default="cifar100", choices=["cifar100", "pets", "imagenetv2"],
                    help="pets = Oxford-IIIT Pets (native-res photos); imagenetv2 = the canonical "
                         "CLIP zero-shot benchmark (Recht et al. reproduction set, 1000 classes)")
    ap.add_argument("--prompt_template", default="a photo of a {}")
    ap.add_argument("--pipeline", default="none", choices=["none", "jpeg10", "nearestresize", "blur"])
    ap.add_argument("--corrupt_reference", default="both", choices=["both", "noisy_only"])
    ap.add_argument("--cal_n", type=int, default=200)
    ap.add_argument("--drift_n", type=int, default=300)
    ap.add_argument("--test_n", type=int, default=2000)
    ap.add_argument("--cal_sigma", type=float, default=0.1)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--noise_at", default="native", choices=["native", "input224"],
                    help="CIFAR-C convention = add noise at NATIVE 32x32 then upscale (spatially "
                         "correlated at 224); input224 = the old, nonstandard high-freq variant")
    ap.add_argument("--capture", default="mean", choices=["mean", "cls"],
                    help="drift capture: mean over tokens (audio parity) or CLS token (CLIP pooling path)")
    ap.add_argument("--top_ks", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--rank_r", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()

    import torch, pandas as pd
    torch.backends.cudnn.enabled = False       # driver/toolkit mismatch on this box (see other nchi_* scripts)
    from transformers import CLIPModel, CLIPProcessor
    import torchvision
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(f"Loading {args.model} ...", flush=True)
    model = CLIPModel.from_pretrained(args.model).to(device).eval()
    proc = CLIPProcessor.from_pretrained(args.model)
    layers = model.vision_model.encoder.layers
    NL = len(layers)
    HK.nh = model.vision_model.config.num_attention_heads
    HK.hd = model.vision_model.config.hidden_size // HK.nh
    for l in range(NL):
        layers[l].self_attn.out_proj.register_forward_pre_hook(make_hook(l))
    NH = HK.nh
    print(f"  vision tower: {NL} layers x {NH} heads (head_dim {HK.hd}) = {NL*NH} heads; pipeline={args.pipeline}", flush=True)

    # ---------------- data ----------------
    if args.dataset == "cifar100":
        root = str(PROJECT_ROOT / "data" / "cifar100")
        tr = torchvision.datasets.CIFAR100(root, train=True, download=True)
        te = torchvision.datasets.CIFAR100(root, train=False, download=True)
        classes = [c.replace("_", " ") for c in tr.classes]
        STORE_RES = 32          # native thumbnails; noise_at=native adds noise pre-upscale (CIFAR-C)
    elif args.dataset == "pets":  # native-res photos, stored pre-resized to 224 (ImageNet-C convention)
        root = str(PROJECT_ROOT / "data" / "pets")
        tr = torchvision.datasets.OxfordIIITPet(root, split="trainval", download=False)
        te = torchvision.datasets.OxfordIIITPet(root, split="test", download=False)
        classes = [c.lower() for c in tr.classes]
        STORE_RES = 224
    else:  # imagenetv2 — canonical CLIP zero-shot benchmark; 10 imgs/class, disjoint 3/7 cal/test split
        import glob as _glob, json as _json
        from PIL import Image as _I
        in2root = PROJECT_ROOT / "data" / "imagenetv2" / "imagenetv2-matched-frequency-format-val"
        classes = _json.load(open(PROJECT_ROOT / "data" / "imagenetv2" / "openai_imagenet_classes.json"))
        _files, _labels = [], []
        for c in range(1000):
            fs = sorted(_glob.glob(str(in2root / str(c) / "*")))
            _files += fs; _labels += [c] * len(fs)
        _labels = np.array(_labels)

        class _INV2:
            def __init__(self, idxs): self.idxs = np.array(idxs); self.targets = _labels[self.idxs]
            def __len__(self): return len(self.idxs)
            def __getitem__(self, i):
                j = self.idxs[i]; return _I.open(_files[j]), int(_labels[j])
        cal_idx = [i for c in range(1000) for i in np.where(_labels == c)[0][:3]]
        test_idx = [i for c in range(1000) for i in np.where(_labels == c)[0][3:]]
        tr, te = _INV2(cal_idx), _INV2(test_idx)
        STORE_RES = 224
    from PIL import Image
    HK.cls_capture = (args.capture == "cls")

    def load_img(ds, i):
        """uint8 array at STORE_RES (cifar: native 32; pets: resized 224 RGB)."""
        im = ds[i][0]
        if STORE_RES == 32:
            return np.array(im)
        return np.array(im.convert("RGB").resize((224, 224), Image.BICUBIC), dtype=np.uint8)

    def to224(arr):
        if arr.shape[0] == 224:
            return arr
        return np.array(Image.fromarray(arr).resize((224, 224), Image.BICUBIC), dtype=np.uint8)

    def ds_targets(ds):
        return np.array(getattr(ds, "targets", getattr(ds, "_labels", None)))

    def pick_stratified(ds, per_class, seed):
        """STRATIFIED calibration (audio-protocol parity: ESC-50 was n/class)."""
        r = np.random.RandomState(seed)
        targets = ds_targets(ds); out = []
        for c in range(len(classes)):
            ci = np.where(targets == c)[0]
            out += r.choice(ci, min(per_class, len(ci)), replace=False).tolist()
        r.shuffle(out)
        return [load_img(ds, i) for i in out], targets[out]

    def pick_random(ds, n, seed):
        r = np.random.RandomState(seed)
        idx = r.permutation(len(ds))[:n]
        return [load_img(ds, i) for i in idx], ds_targets(ds)[idx]

    need = max(args.cal_n, args.drift_n)
    cal32, cal_y = pick_stratified(tr, int(np.ceil(need / len(classes))), 100 + args.seed)
    test32, test_y = pick_random(te, args.test_n, 200 + args.seed)
    print(f"  cal {len(cal32)} train imgs (stratified); test {len(test32)} imgs / {len(classes)} classes; "
          f"noise_at={args.noise_at} capture={args.capture}", flush=True)

    def make_noisy224(img32, sigma, seed):
        """CIFAR-C convention (noise_at=native): add Gaussian noise at NATIVE 32x32, THEN upscale —
        spatially correlated at 224. input224 = the old nonstandard high-freq variant."""
        if args.noise_at == "native":
            x = img32.astype(np.float32) / 255.0
            n = np.random.RandomState(seed).randn(*x.shape).astype(np.float32) * sigma
            return to224(np.round(np.clip(x + n, 0, 1) * 255).astype(np.uint8))
        x = to224(img32).astype(np.float32) / 255.0
        n = np.random.RandomState(seed).randn(*x.shape).astype(np.float32) * sigma
        return np.round(np.clip(x + n, 0, 1) * 255).astype(np.uint8)

    def to_tensor_batch(u8_list):
        x = np.stack(u8_list).astype(np.float32) / 255.0                # [B,224,224,3]
        x = (x - CLIP_MEAN) / CLIP_STD
        return torch.tensor(x.transpose(0, 3, 1, 2), dtype=torch.float32)

    @torch.inference_mode()
    def embed(u8_list):
        out = []
        for s in range(0, len(u8_list), args.batch):
            px = to_tensor_batch(u8_list[s:s+args.batch]).to(device)
            e = model.get_image_features(pixel_values=px).float().cpu().numpy()
            out.append(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9))
        return np.concatenate(out, 0)

    @torch.inference_mode()
    def cap_embed(u8_list):
        """Batched per-sample per-head capture: returns {(l,h): [B,hd]}."""
        caps = {}
        for s in range(0, len(u8_list), args.batch):
            HK.capture = True; HK.cap = {}
            px = to_tensor_batch(u8_list[s:s+args.batch]).to(device)
            model.get_image_features(pixel_values=px)
            HK.capture = False
            for l in HK.cap:
                for h in range(NH):
                    caps.setdefault((l, h), []).append(HK.cap[l][:, h, :])
        return {k: np.concatenate(v, 0) for k, v in caps.items()}

    @torch.inference_mode()
    def text_feats(names):
        tok = proc.tokenizer([args.prompt_template.format(n) for n in names], padding=True, return_tensors="pt").to(device)
        t = model.get_text_features(**tok).float().cpu().numpy()
        return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)

    C = text_feats(classes)

    def margins(Z, ys):
        s = (Z @ C.T) / args.tau
        a = s.max(1, keepdims=True)
        return s[np.arange(len(ys)), ys] - (a[:, 0] + np.log(np.exp(s - a).sum(1)))

    # ---------------- HEALTH + HOOK SANITY (the checks that caught GLAP) ----------------
    HK.active = False
    h_imgs = [to224(a) for a in test32[:500]]
    acc_clean = float((embed(h_imgs) @ C.T).argmax(1).__eq__(test_y[:500]).mean())
    print(f"  [HEALTH] clean-clean {args.dataset} zero-shot (500 imgs): {acc_clean*100:.1f}%  "
          f"(published L/14: cifar100 ~75-78, pets ~93)", flush=True)
    HK.mode = "zero"; HK.targets = {l: list(range(NH)) for l in range(NL)}; HK.active = True
    acc_dead = float((embed(h_imgs[:200]) @ C.T).argmax(1).__eq__(test_y[:200]).mean())
    HK.active = False; HK.targets = {}
    print(f"  [HOOK SANITY] zero-ablating ALL {NL*NH} heads: {acc_dead*100:.1f}% (should be ~chance=1%)", flush=True)

    # ---------------- calibration pairs (through the pipeline) ----------------
    pc = args.pipeline
    calN = args.cal_n
    ref_u8 = [pipeline_img(to224(cal32[i]), pc) if args.corrupt_reference == "both" else to224(cal32[i])
              for i in range(calN)]
    noisy_u8 = [pipeline_img(make_noisy224(cal32[i], args.cal_sigma, 7919 + i), pc) for i in range(calN)]
    t0 = time.time()
    HK.active = False
    Zc = embed(ref_u8); Zn = embed(noisy_u8)
    base_cos = (Zc * Zn).sum(1)
    base_marg = margins(Zn, cal_y[:calN])
    base_acc = float((Zn @ C.T).argmax(1).__eq__(cal_y[:calN]).mean())
    print(f"  calib: base cos={base_cos.mean():.4f} margin={base_marg.mean():.3f} noisy-acc={base_acc*100:.1f}% "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---------------- dual zero-ablation rankings ----------------
    print(f"  ranking {NL*NH} heads (dual margin+consistency, zero-ablation)...", flush=True)
    dmarg = np.zeros((NL, NH)); dcos = np.zeros((NL, NH))
    HK.mode = "zero"
    for l in range(NL):
        for h in range(NH):
            HK.targets = {l: [h]}; HK.active = True
            Zab = embed(noisy_u8)
            HK.active = False
            dmarg[l, h] = (margins(Zab, cal_y[:calN]) - base_marg).mean()
            dcos[l, h] = ((Zc * Zab).sum(1) - base_cos).mean()
        if (l + 1) % 4 == 0:
            print(f"    layer {l+1}/{NL} ({time.time()-t0:.0f}s)", flush=True)
    from scipy.stats import spearmanr
    rho = spearmanr(dmarg.ravel(), dcos.ravel())[0]
    np.save(str(RESULTS_DIR / f"clip_dmarg_{args.dataset}_{pc}.npy"), dmarg)
    np.save(str(RESULTS_DIR / f"clip_dcos_{args.dataset}_{pc}.npy"), dcos)
    print(f"  [RHO] rho(margin, consistency) = {rho:+.3f}", flush=True)

    # ---------------- drift subspaces (fit on 75%) ----------------
    dN = args.drift_n
    dr_ref = [pipeline_img(to224(cal32[i]), pc) if args.corrupt_reference == "both" else to224(cal32[i])
              for i in range(dN)]
    dr_noisy = [pipeline_img(make_noisy224(cal32[i], args.cal_sigma, 5077 + i), pc) for i in range(dN)]
    cc = cap_embed(dr_ref); cn = cap_embed(dr_noisy)
    nfit = int(dN * 0.75)
    for key in cc:
        D = (cn[key] - cc[key])[:nfit]
        _, _, Vt = np.linalg.svd(D, full_matrices=False)
        HK.B[key] = Vt[:args.rank_r]
    print(f"  drift subspaces: {dN} pairs, fit {nfit}, r={args.rank_r} ({time.time()-t0:.0f}s)", flush=True)

    # ---------------- battery ----------------
    rr = np.random.RandomState(args.seed + 1)
    rankings = {"xmodal-margin": np.argsort(-dmarg.ravel()),
                "unimodal-cons": np.argsort(-dcos.ravel()),
                "random": rr.permutation(NL * NH)}

    def set_proj(order, K):
        HK.targets = {}
        for idx in order[:K].tolist():
            HK.targets.setdefault(idx // NH, []).append(idx % NH)

    HK.mode = "project"
    rows = []
    for sigma in args.sigmas:
        noisy_test = [pipeline_img(make_noisy224(test32[i], sigma, 33 + i), pc) for i in range(len(test32))]
        HK.active = False
        base = float((embed(noisy_test) @ C.T).argmax(1).__eq__(test_y).mean())
        line = []
        for name, order in rankings.items():
            for K in args.top_ks:
                set_proj(order, K); HK.active = True
                a = float((embed(noisy_test) @ C.T).argmax(1).__eq__(test_y).mean())
                HK.active = False
                rows.append(dict(pipeline=pc, sigma=sigma, K=K, signal=name, base=base, acc=a, delta=(a-base)*100))
            best = max(r["delta"] for r in rows if r["sigma"] == sigma and r["signal"] == name)
            line.append(f"{name}:{best:+.1f}")
        print(f"  sigma={sigma} base {base*100:.1f} | best-K " + " ".join(line) + f" ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    outp = args.out_csv or str(RESULTS_DIR / f"clipbattery_{args.dataset}_{pc}"
                               f"{'_cleanref' if args.corrupt_reference=='noisy_only' else ''}.csv")
    df.to_csv(outp, index=False)
    print(f"\n=== CLIP {pc}: best-K mean Delta over sigmas ===", flush=True)
    for name in rankings:
        sub = df[df.signal == name]
        best = max(sub[sub.K == K].delta.mean() for K in args.top_ks)
        tag = "  <-- OURS" if name == "xmodal-margin" else ("  (unimodal-causal)" if name == "unimodal-cons" else "")
        print(f"  {name:14s}: {best:+.2f}{tag}", flush=True)
    print(f"  rho={rho:+.3f}  |  wrote {outp}", flush=True)


if __name__ == "__main__":
    main()
