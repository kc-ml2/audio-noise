# -*- coding: utf-8 -*-
"""NCHI on AUDIO-LLMs (Voxtral-Mini-3B / Qwen2-Audio-7B): the reliability-asymmetry cells.

Both backbones share the Whisper-large-v3 encoder geometry (32 layers x 20 heads, d=1280,
head_dim=64); we hook every layer's self_attn.out_proj and zero head slices (June-proven pattern).

Signals (calibrated on ESC-50 + DEMAND@0dB through --pipeline_corrupt, like the whole paper):
  margin    : text-anchored — Delta[logit_y - logsumexp(class logits)] under head ablation
              (constrained next-token scoring, "This is the sound of ___")
  unimodal  : Delta cos(pooled_tower(clean), pooled_tower(noisy_ablated)) — the audio-only rival
  (both from the SAME ablation forwards; coarse layer scan -> fine per-head in top layers)

modes:
  probe   : dual-signal head ranking -> margin CSV + consistency CSV
  battery : cell1 = ESC-50-holdout classification under DEMAND noise, zero-ablation top-K by each
            ranking; cell2 = OFFICIAL hallucination benchmark (Kuan&Lee ICASSP'25 Object-Existence,
            BEAF audio) under noise — acc / false-yes-rate / yes-margin, same rankings.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
RESULTS_DIR = PROJECT_ROOT / "results" / "nchi"; RESULTS_DIR.mkdir(parents=True, exist_ok=True)
BEAF_DIR = PROJECT_ROOT / "data" / "audio_hallucination"
MMAR_DIR = PROJECT_ROOT / "data" / "mmar"
LIBRI_DIR = PROJECT_ROOT / "data" / "librispeech" / "LibriSpeech" / "test-clean"


def _norm_words(s):
    import re
    return re.sub(r"[^a-z' ]", " ", s.lower()).split()


def wer(ref, hyp):
    """Word error rate via Levenshtein distance (ref/hyp = raw strings)."""
    r, h = _norm_words(ref), _norm_words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    d = np.arange(len(h) + 1, dtype=np.int32)
    for i, rw in enumerate(r, 1):
        prev = d.copy(); d[0] = i
        for j, hw in enumerate(h, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (rw != hw))
    return float(d[-1]) / len(r)


def load_librispeech(max_secs=15.0, min_secs=3.0):
    """test-clean utterances: [(flac_path, transcript)] filtered by duration."""
    import soundfile as sf
    out = []
    for tr in sorted(LIBRI_DIR.glob("*/*/*.trans.txt")):
        d = tr.parent
        for line in open(tr):
            uid, text = line.strip().split(" ", 1)
            p = d / f"{uid}.flac"
            if p.exists():
                info = sf.info(str(p)); dur = info.frames / info.samplerate
                if min_secs <= dur <= max_secs:
                    out.append((str(p), text))
    return out

from dalp_methods import (load_esc50_items, load_esc50_heldout, load_noise_clip_corpus,
                          mix_at_snr, pipeline_corrupt)
from scipy.special import logsumexp

N_LAYERS, N_HEADS, HEAD_DIM = 32, 20, 64
SR = 16000


class Ctl:
    active = False
    targets = {}            # layer -> iterable(head)
    calls = 0


def make_hook(i):
    def hook(module, args_):
        if not Ctl.active: return None
        hs = Ctl.targets.get(i)
        if not hs: return None
        x = args_[0].clone()
        expected = N_HEADS * HEAD_DIM
        if x.shape[-1] != expected:
            raise RuntimeError(f"L{i} pre-output tensor has dim {x.shape[-1]}, expected {expected}")
        Ctl.calls += 1
        for h in hs:
            x[..., h*HEAD_DIM:(h+1)*HEAD_DIM] = 0.0
        return (x,) + args_[1:]
    return hook


class Pool:
    """Captures the audio tower's pooled output (mean over time) on every forward."""
    last = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["voxtral", "qwen2audio", "phi4"])
    ap.add_argument("--mode", required=True, choices=["probe", "battery", "mmar", "asr"])
    ap.add_argument("--asr_cal_n", type=int, default=100, help="ASR calibration utterances")
    ap.add_argument("--asr_test_n", type=int, default=500, help="ASR test utterances")
    ap.add_argument("--asr_hook_smoke", action="store_true",
                    help="validate inactive/active hooks through scoring and generation, then exit")
    ap.add_argument("--asr_n_random", type=int, default=1,
                    help="number of random head rankings in the ASR test")
    ap.add_argument("--asr_snr", type=float, default=0.0, help="ASR noise SNR (DEMAND dB)")
    ap.add_argument("--asr_fine_layers", type=int, default=3)
    ap.add_argument("--asr_noise", default="demand", help="demand|babble|music|mix|gaussian")
    ap.add_argument("--asr_headroom_only", action="store_true", help="print headroom gate and exit")
    ap.add_argument("--phi4_fp32", action="store_true",
                    help="Phi-4 unquantized fp32 across visible GPUs (4-bit NF4 gives garbage ASR on 2080 Ti; fp16 overflows to NaN)")
    ap.add_argument("--asr_save_perutt", action="store_true",
                    help="also save per-utterance text/unimodal scores of every scanned head (split-half reliability)")
    ap.add_argument("--mmar_n", type=int, default=100000, help="MMAR TEST-split cap (default all)")
    ap.add_argument("--mmar_cal_n", type=int, default=120, help="MMAR calibration-split size (disjoint)")
    ap.add_argument("--mmar_cal_snr", type=float, default=0.0, help="calibration SNR (DEMAND dB)")
    ap.add_argument("--mmar_fine_layers", type=int, default=3, help="top layers (per signal) fine-scanned")
    ap.add_argument("--mmar_snrs", type=float, nargs="+", default=[0],
                    help="MMAR TEST SNRs: 999 = clean audio, else DEMAND SNR dB")
    ap.add_argument("--pipeline_corrupt", default="none", choices=["none", "mulaw", "lowpass4k", "clip", "alias8k"])
    ap.add_argument("--cal_n_per_class", type=int, default=2)          # 100 ESC-50 cal clips
    ap.add_argument("--fine_layers", type=int, default=6)
    ap.add_argument("--snr_db", type=float, default=0.0)
    ap.add_argument("--margin_csv", default=None)
    ap.add_argument("--consistency_csv", default=None)
    ap.add_argument("--top_ks", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--cell1_n_per_class", type=int, default=5)        # 250 ESC-50-ho clips
    ap.add_argument("--cell1_snrs", type=float, nargs="+", default=[0, 10])
    ap.add_argument("--cell2_n", type=int, default=600)
    ap.add_argument("--cell2_snrs", type=float, nargs="+", default=[0, 999])   # 999 = clean
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or f"{args.arch}_pc-{args.pipeline_corrupt}"

    import torch, soundfile as sf
    torch.backends.cudnn.enabled = False
    device = "cuda:0"
    global N_LAYERS, N_HEADS, HEAD_DIM

    # ---------------- backbones ----------------
    if args.arch == "voxtral":
        from transformers import VoxtralForConditionalGeneration, AutoProcessor
        MID = "mistralai/Voxtral-Mini-3B-2507"
        proc = AutoProcessor.from_pretrained(MID); tok = proc.tokenizer
        model = VoxtralForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.bfloat16).to(device).eval()
        layers = model.audio_tower.layers
        import tempfile
        TMP = tempfile.mkdtemp(prefix="nchi_vox_")

        def build_inputs(wav, question, suffix):
            p = os.path.join(TMP, "cur.wav"); sf.write(p, wav, SR)
            conv = [{"role": "user", "content": [{"type": "audio", "path": p},
                                                 {"type": "text", "text": question}]}]
            inp = proc.apply_chat_template(conv, return_tensors="pt")
            inp = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inp.items()}
            if inp.get("input_features") is not None:
                inp["input_features"] = inp["input_features"].to(torch.bfloat16)
            if suffix:
                sfx = tok(suffix, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                inp["input_ids"] = torch.cat([inp["input_ids"], sfx], dim=1)
                if "attention_mask" in inp:
                    inp["attention_mask"] = torch.ones_like(inp["input_ids"])
            return inp
    elif args.arch == "phi4":
        # Phi-4-multimodal: conformer audio encoder (24 blocks x 16 heads, d=1024, head_dim=64),
        # LM scores via speech LoRA selected by input_mode. 4-bit NF4 to fit an 11GB card.
        from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig, GenerationConfig
        MID = "microsoft/Phi-4-multimodal-instruct"
        N_LAYERS, N_HEADS, HEAD_DIM = 24, 16, 64
        proc = AutoProcessor.from_pretrained(MID, trust_remote_code=True)
        tok = proc.tokenizer
        if args.phi4_fp32:
            model = AutoModelForCausalLM.from_pretrained(
                MID, trust_remote_code=True, torch_dtype=torch.float32, device_map="auto",
                max_memory={i: "10GiB" for i in range(torch.cuda.device_count())},
                _attn_implementation="eager").eval()
        else:
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                     bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
            model = AutoModelForCausalLM.from_pretrained(
                MID, trust_remote_code=True, quantization_config=bnb, device_map={"": 0},
                _attn_implementation="eager").eval()
        model.generation_config = GenerationConfig.from_pretrained(MID)
        layers = model.model.embed_tokens_extend.audio_embed.encoder.encoders
        if not args.phi4_fp32:
            # Patch Phi-4's set_lora_adapter to avoid requires_grad_ on bnb quantized weights
            # (known bug: transformers 4.48 + Phi-4 + bitsandbytes NF4)
            def _no_op_set_adapter(name): pass
            model.set_lora_adapter = _no_op_set_adapter

        def build_inputs(wav, question, suffix):
            prompt = f"<|user|><|audio_1|>{question}<|end|><|assistant|>" + (suffix or "")
            inp = proc(text=prompt, audios=[(wav, SR)], return_tensors="pt")
            return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inp.items()}
    elif args.arch == "qwen2audio":
        from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
        MID = "Qwen/Qwen2-Audio-7B-Instruct"
        proc = AutoProcessor.from_pretrained(MID); tok = proc.tokenizer
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        model = Qwen2AudioForConditionalGeneration.from_pretrained(MID, quantization_config=bnb, device_map={"": 0}).eval()
        layers = model.audio_tower.layers

        def build_inputs(wav, question, suffix):
            conv = [{"role": "user", "content": [{"type": "audio", "audio_url": "x"},
                                                 {"type": "text", "text": question}]}]
            text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False) + (suffix or "")
            return proc(text=text, audio=[wav], sampling_rate=SR, return_tensors="pt").to(device)

    def find_outproj(layer):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "out_proj"):
            return layer.self_attn.out_proj
        mods = [m for n, m in layer.named_modules() if n.endswith("linear_out")]
        assert len(mods) == 1, f"ambiguous out-projection in layer: {[n for n,_ in layer.named_modules() if n.endswith('linear_out')]}"
        return mods[0]

    for i, l in enumerate(layers):
        find_outproj(l).register_forward_pre_hook(make_hook(i))

    def tower_hook(module, inputs, output):
        h = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
        Pool.last = h.float().mean(dim=1)[0].detach().cpu().numpy()
    tower = (model.model.embed_tokens_extend.audio_embed.encoder if args.arch == "phi4"
             else model.audio_tower)
    tower.register_forward_hook(tower_hook)
    print(f"  {args.arch}: {len(layers)} layers x {N_HEADS} heads hooked; pipeline={args.pipeline_corrupt}", flush=True)

    @torch.inference_mode()
    def forward_logits(inp):
        return model(**inp).logits[0, -1].float().cpu()

    def pc(w):
        return pipeline_corrupt(w, args.pipeline_corrupt, SR)

    def load_wav(path, secs=5):
        w, srr = sf.read(path)
        if getattr(w, "ndim", 1) > 1: w = w.mean(axis=1)
        if srr != SR:
            from dalp_methods import resample_wav
            w = resample_wav(w, srr, SR)
        w = w.astype(np.float32); L = SR * secs
        return np.tile(w, L//len(w)+1)[:L] if len(w) < L else w[:L]

    def yes_no_ids():
        ys = [tok(v, add_special_tokens=False)["input_ids"][0] for v in ["Yes", " Yes", "yes", " yes"]]
        ns = [tok(v, add_special_tokens=False)["input_ids"][0] for v in ["No", " No", "no", " no"]]
        return list(dict.fromkeys(ys)), list(dict.fromkeys(ns))

    CLS_Q = "What is the sound in this audio? Answer with the sound label."
    CLS_SFX = " This is the sound of"

    # ================================ PROBE ================================
    if args.mode == "probe":
        items = load_esc50_items(n_per_class=args.cal_n_per_class, seed=args.seed)
        classes = items.drop_duplicates("target").sort_values("target")["category"].tolist()
        pretty = [c.replace("_", " ") for c in classes]
        ftids = [tok(" " + p, add_special_tokens=False)["input_ids"][0] for p in pretty]
        ftids_t = torch.tensor(ftids)
        print(f"  probe: {len(items)} cal clips, {len(set(ftids))}/{len(ftids)} unique first-tokens", flush=True)

        # cache noisy inputs + clean pooled + base margins
        t0 = time.time()
        inputs_l, y_l, pooled_clean, base_m, base_cos = [], [], [], [], []
        c2i = {c: i for i, c in enumerate(sorted(items["target"].unique()))}
        for j, (_, r) in enumerate(items.iterrows()):
            try:
                w = load_wav(r["abs_path"])
                nz = load_noise_clip_corpus("demand", len(w), np.random.RandomState(j*131+7), sr=SR)
                noisy = pc(mix_at_snr(w, nz, args.snr_db)); clean = pc(w)
                Ctl.active = False
                ic = build_inputs(clean, CLS_Q, CLS_SFX); forward_logits(ic)
                pooled_clean.append(Pool.last.copy())
                inp = build_inputs(noisy, CLS_Q, CLS_SFX)
                lo = forward_logits(inp)
                inputs_l.append(inp); y_l.append(c2i[r["target"]])
                cl = lo[ftids_t].numpy()
                base_m.append(float(cl[y_l[-1]] - logsumexp(cl)))
                base_cos.append(float(np.dot(pooled_clean[-1], Pool.last) /
                                (np.linalg.norm(pooled_clean[-1]) * np.linalg.norm(Pool.last) + 1e-9)))
            except Exception as e:
                if j < 3: print(f"  [cal fail] {type(e).__name__}: {e}", flush=True)
            if (j+1) % 25 == 0: print(f"  cal {j+1}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)
        n = len(inputs_l); base_m = np.array(base_m); base_cos = np.array(base_cos)
        print(f"  {n} cal clips; base margin={base_m.mean():.3f} cos={base_cos.mean():.4f}", flush=True)

        # batched path: uniform clips + identical prompt => identical shapes => stackable
        shapes = {tuple(inputs_l[j]["input_ids"].shape) for j in range(n)}
        BATCHED = len(shapes) == 1
        if BATCHED:
            big = {k: torch.cat([inputs_l[j][k] for j in range(n)], dim=0)
                   for k in inputs_l[0] if hasattr(inputs_l[0][k], "shape")}
            print(f"  BATCHED probe path active (uniform shape {shapes})", flush=True)
        BS = 2                                        # 11GB cards; encoder attn over 1500 frames
        pooled_clean_m = np.stack(pooled_clean)

        class PoolB:
            rows = None
        def tower_hook_b(module, inputs, output):
            h = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
            PoolB.rows = h.float().mean(dim=1).detach().cpu().numpy()
        tower.register_forward_hook(tower_hook_b)

        @torch.inference_mode()
        def eval_targets(targets):
            Ctl.targets = targets; Ctl.active = True
            dm, dc = np.zeros(n), np.zeros(n)
            if BATCHED:
                for s in range(0, n, BS):
                    e = min(s + BS, n)
                    sub = {k: v[s:e] for k, v in big.items()}
                    lo = model(**sub).logits[:, -1].float().cpu()          # [b, V]
                    cl = lo[:, ftids_t].numpy()                            # [b, C]
                    for bi, j in enumerate(range(s, e)):
                        dm[j] = (cl[bi, y_l[j]] - logsumexp(cl[bi])) - base_m[j]
                    pcn = PoolB.rows[-(e-s):] if PoolB.rows.shape[0] >= (e-s) else PoolB.rows
                    for bi, j in enumerate(range(s, e)):
                        v = pcn[bi]
                        dc[j] = np.dot(pooled_clean_m[j], v) / (np.linalg.norm(pooled_clean_m[j]) * np.linalg.norm(v) + 1e-9) - base_cos[j]
            else:
                for j in range(n):
                    lo = forward_logits(inputs_l[j])
                    cl = lo[ftids_t].numpy()
                    dm[j] = (cl[y_l[j]] - logsumexp(cl)) - base_m[j]
                    pcn = Pool.last
                    dc[j] = np.dot(pooled_clean[j], pcn) / (np.linalg.norm(pooled_clean[j]) * np.linalg.norm(pcn) + 1e-9) - base_cos[j]
            Ctl.active = False
            return dm.mean(), dm.std()/np.sqrt(n), dc.mean(), dc.std()/np.sqrt(n)

        # coarse layer scan
        print("  coarse layer scan...", flush=True)
        layer_dm = {}
        for L in range(N_LAYERS):
            m, _, _, _ = eval_targets({L: range(N_HEADS)})
            layer_dm[L] = m
            print(f"    L{L}: dM={m:+.4f} ({time.time()-t0:.0f}s)", flush=True)
        top = sorted(layer_dm, key=lambda L: -layer_dm[L])[:args.fine_layers]
        print(f"  fine scan on layers {top}", flush=True)
        rows = []
        for L in top:
            for h in range(N_HEADS):
                m, ms, c, cs = eval_targets({L: [h]})
                rows.append(dict(layer=f"L{L}", head=h, global_block=L, n=n,
                                 mean_delta=m, sem_delta=ms, cons_mean_delta=c, cons_sem_delta=cs, base_cos=float(base_cos.mean())))
            print(f"    L{L} done ({time.time()-t0:.0f}s)", flush=True)
        df = pd.DataFrame(rows)
        mpath = str(RESULTS_DIR / f"margin_{tag}_esc50.csv"); df.to_csv(mpath, index=False)
        dfc = df[["layer", "head", "global_block", "n"]].copy()
        dfc["mean_delta"] = df["cons_mean_delta"]; dfc["sem_delta"] = df["cons_sem_delta"]; dfc["base_cos"] = df["base_cos"]
        cpath = str(RESULTS_DIR / f"full_{tag}_esc50.csv"); dfc.to_csv(cpath, index=False)
        from scipy.stats import spearmanr
        rho = spearmanr(df["mean_delta"], df["cons_mean_delta"])[0]
        print(f"\n[RHO] rho(margin, consistency) over {len(df)} scanned heads = {rho:+.3f}")
        print(f"Wrote {mpath}\nWrote {cpath}", flush=True)
        return

    # ============ ASR (native task, encoder-bottlenecked) — SELF-CALIBRATED on transcript logprob ============
    if args.mode == "asr":
        # skip shared probe rankings; ASR does its own calibration
        pass
    else:
        # ---- shared ranking setup (battery + mmar) ----
        mdf = pd.read_csv(args.margin_csv or str(RESULTS_DIR / f"margin_{tag}_esc50.csv"))
        cdf = pd.read_csv(args.consistency_csv or str(RESULTS_DIR / f"full_{tag}_esc50.csv"))
        def order_of(df):
            d = df.sort_values("mean_delta", ascending=False)
            return [(int(r["global_block"]), int(r["head"])) for _, r in d.iterrows()]
        rng = np.random.RandomState(args.seed + 1)
        rnd = [(int(v // N_HEADS), int(v % N_HEADS)) for v in rng.permutation(N_LAYERS * N_HEADS)]
        rankings = {"margin": order_of(mdf), "unimodal": order_of(cdf), "random": rnd}

        def set_k(order, K):
            t = {}
            for (L, h) in order[:K]: t.setdefault(L, []).append(h)
            Ctl.targets = t

        conds = [("base", None, 0)] + [(nm, rankings[nm], K) for nm in rankings for K in args.top_ks]
    if args.mode == "asr":
        from scipy.stats import spearmanr
        utts = load_librispeech()
        perm = np.random.RandomState(args.seed).permutation(len(utts))
        cal = [utts[i] for i in perm[:args.asr_cal_n]]
        test = [utts[i] for i in perm[args.asr_cal_n:args.asr_cal_n + args.asr_test_n]]
        ASR_Q = "Transcribe the audio exactly as spoken."
        print(f"\n[ASR self-cal] LibriSpeech test-clean: {len(utts)} utts, cal={len(cal)} test={len(test)} "
              f"snr={args.asr_snr} pipeline={args.pipeline_corrupt}", flush=True)
        t0 = time.time()

        def load_utt(path):
            w, srr = sf.read(path)
            if getattr(w, "ndim", 1) > 1: w = w.mean(axis=1)
            if srr != SR:
                from dalp_methods import resample_wav
                w = resample_wav(w, srr, SR)
            return w.astype(np.float32)                                  # NO tiling/padding for ASR

        def mk(w, j):
            nz = load_noise_clip_corpus(args.asr_noise, len(w), np.random.RandomState(7919 + j * 31), sr=SR)
            return pc(mix_at_snr(w, nz, args.asr_snr))

        @torch.inference_mode()
        def tf_logprob(inp_prompt, ref_text):
            """Teacher-forced mean logprob of the reference transcript (the ASR margin analogue)."""
            ref_ids = tok(" " + ref_text.lower().capitalize(), add_special_tokens=False,
                          return_tensors="pt").input_ids.to(device)
            ids = torch.cat([inp_prompt["input_ids"], ref_ids], dim=1)
            inp = dict(inp_prompt); inp["input_ids"] = ids
            if "attention_mask" in inp: inp["attention_mask"] = torch.ones_like(ids)
            lo = model(**inp).logits[0].float()
            plen = inp_prompt["input_ids"].shape[1]
            lp = torch.log_softmax(lo[plen - 1:-1], dim=-1)
            tgt = ids[0, plen:]
            return float(lp[torch.arange(len(tgt)), tgt].mean().cpu())

        @torch.inference_mode()
        def decode(inp, max_new):
            out = model.generate(**inp, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)

        if args.asr_hook_smoke:
            p, ref = cal[0]
            w = load_utt(p); noisy = mk(w, 0)
            inp = build_inputs(noisy, ASR_Q, None)
            Ctl.active = False; Ctl.targets = {}; Ctl.calls = 0
            base_lp = tf_logprob(inp, ref); repeat_lp = tf_logprob(inp, ref)
            if base_lp != repeat_lp:
                raise RuntimeError(f"inactive hook is not exact: {base_lp} != {repeat_lp}")
            Ctl.targets = {0: [0]}; Ctl.active = True; Ctl.calls = 0
            ablated_lp = tf_logprob(inp, ref); scoring_calls = Ctl.calls
            Ctl.calls = 0
            _ = decode(inp, int(len(_norm_words(ref)) * 2 + 12)); generation_calls = Ctl.calls
            Ctl.active = False; Ctl.targets = {}
            if scoring_calls <= 0 or generation_calls <= 0 or ablated_lp == base_lp:
                raise RuntimeError(
                    f"hook smoke failed: score calls={scoring_calls}, generation calls={generation_calls}, "
                    f"score delta={ablated_lp-base_lp:+.6g}")
            print(f"[HOOK_SMOKE] PASS inactive_exact; score Δ={ablated_lp-base_lp:+.6g}; "
                  f"calls scoring={scoring_calls} generation={generation_calls}", flush=True)
            return

        # ---- headroom gate: clean vs noisy base WER on the cal split (never repeat the MMAR mistake) ----
        wc_, wn_ = [], []
        for j, (p, ref) in enumerate(cal[:40]):
            w = load_utt(p); mx = int(len(_norm_words(ref)) * 2 + 12)
            Ctl.active = False
            wc_.append(wer(ref, decode(build_inputs(pc(w), ASR_Q, None), mx)))
            wn_.append(wer(ref, decode(build_inputs(mk(w, j), ASR_Q, None), mx)))
        print(f"  [HEADROOM] base WER clean {np.mean(wc_)*100:.1f} -> noisy {np.mean(wn_)*100:.1f} "
              f"(damage {100*(np.mean(wn_)-np.mean(wc_)):.1f} pts, n={len(wc_)}, noise={args.asr_noise}@{args.asr_snr:g}, pipe={args.pipeline_corrupt})", flush=True)
        if args.asr_headroom_only:
            return

        # ---- calibration: per-head Delta(TF-logprob) + Delta(cos to clean encoder) ----
        cinp, crefs, base_m, base_cos, pooled_clean = [], [], [], [], []
        for j, (p, ref) in enumerate(cal):
            try:
                w = load_utt(p)
                Ctl.active = False
                forward_logits(build_inputs(pc(w), ASR_Q, None)); pcl = Pool.last.copy()
                ip = build_inputs(mk(w, j), ASR_Q, None)
                base_m.append(tf_logprob(ip, ref)); base_cos.append(float(np.dot(pcl, Pool.last) /
                    (np.linalg.norm(pcl) * np.linalg.norm(Pool.last) + 1e-9)))
                cinp.append(ip); crefs.append(ref); pooled_clean.append(pcl)
            except Exception as e:
                if j < 3: print(f"  [asr cal fail] {type(e).__name__}: {e}", flush=True)
        nq = len(cinp); base_m = np.array(base_m); base_cos = np.array(base_cos)
        print(f"  {nq} cal utts; base TF-logprob {base_m.mean():.3f} cos {base_cos.mean():.4f} ({time.time()-t0:.0f}s)", flush=True)

        PERUTT = {}

        def eval_targets(targets):
            Ctl.targets = targets; Ctl.active = True
            dm = np.zeros(nq); dc = np.zeros(nq)
            for j in range(nq):
                dm[j] = tf_logprob(cinp[j], crefs[j]) - base_m[j]
                dc[j] = float(np.dot(pooled_clean[j], Pool.last) /
                              (np.linalg.norm(pooled_clean[j]) * np.linalg.norm(Pool.last) + 1e-9)) - base_cos[j]
            Ctl.active = False
            if args.asr_save_perutt and len(targets) == 1:
                (L_, hs_), = targets.items()
                if len(list(hs_)) == 1:
                    PERUTT[(L_, list(hs_)[0])] = (dm.copy(), dc.copy())
            return float(dm.mean()), float(dc.mean())

        CKPT = RESULTS_DIR / f"asrscan_{tag}_ckpt.npz"
        coarse, hs = {}, {}
        if CKPT.exists():                                  # resume after a killed run
            ck = np.load(str(CKPT))
            coarse = {int(l): (float(m), float(c)) for l, m, c in
                      zip(ck["cL"], ck["cM"], ck["cC"])}
            hs = {(int(l), int(h)): (float(m), float(c)) for l, h, m, c in
                  zip(ck["fL"], ck["fH"], ck["fM"], ck["fC"])}
            print(f"  [resume] loaded ckpt: {len(coarse)} coarse layers, {len(hs)} fine heads", flush=True)

        def save_ckpt():
            np.savez(str(CKPT),
                     cL=np.array(list(coarse)), cM=np.array([coarse[l][0] for l in coarse]),
                     cC=np.array([coarse[l][1] for l in coarse]),
                     fL=np.array([k[0] for k in hs]), fH=np.array([k[1] for k in hs]),
                     fM=np.array([hs[k][0] for k in hs]), fC=np.array([hs[k][1] for k in hs]))

        for L in range(N_LAYERS):
            if L in coarse: continue
            coarse[L] = eval_targets({L: range(N_HEADS)})
            if L % 4 == 3: save_ckpt()
        save_ckpt()
        top_m = sorted(coarse, key=lambda L: -coarse[L][0])[:args.asr_fine_layers]
        top_u = sorted(coarse, key=lambda L: -coarse[L][1])[:args.asr_fine_layers]
        fine = sorted(set(top_m) | set(top_u))
        print(f"  coarse done ({time.time()-t0:.0f}s); fine layers {fine} (margin-top {top_m}, uni-top {top_u})", flush=True)
        for L in fine:
            if all((L, h) in hs for h in range(N_HEADS)):
                continue
            for h in range(N_HEADS): hs[(L, h)] = eval_targets({L: [h]})
            save_ckpt()
            print(f"  fine L{L} done ({time.time()-t0:.0f}s)", flush=True)
        hs = {k: v for k, v in hs.items() if k[0] in fine}
        if args.asr_save_perutt and PERUTT:                # empty on a checkpoint resume; keep the saved file
            ks = [k for k in hs if k in PERUTT]
            np.savez(str(RESULTS_DIR / f"asrperutt_{tag}.npz"), heads=np.array(ks),
                     text=np.stack([PERUTT[k][0] for k in ks], 1), unimodal=np.stack([PERUTT[k][1] for k in ks], 1))
            print(f"  saved per-utterance scores for {len(ks)} heads", flush=True)
        rho = spearmanr([hs[k][0] for k in hs], [hs[k][1] for k in hs])[0]
        print(f"  [RHO_ASR] rho(margin, unimodal) over {len(hs)} heads = {rho:+.3f}", flush=True)
        order_m = [k for k in sorted(hs, key=lambda k: -hs[k][0])]
        order_u = [k for k in sorted(hs, key=lambda k: -hs[k][1])]
        allh = [(L, h) for L in range(N_LAYERS) for h in range(N_HEADS)]
        rankings = {"margin": order_m, "unimodal": order_u}
        for random_index in range(args.asr_n_random):
            permutation = np.random.RandomState(args.seed + 1 + random_index).permutation(len(allh))
            name = "random" if args.asr_n_random == 1 else f"random_{random_index}"
            rankings[name] = [allh[i] for i in permutation]
        pd.DataFrame([dict(layer=L, head=h, margin_score=hs[(L, h)][0], uni_score=hs[(L, h)][1]) for (L, h) in hs]) \
            .to_csv(str(RESULTS_DIR / f"asrrank_{tag}.csv"), index=False)

        def set_k(order, K):                               # defined in the non-ASR branch only since 07-22
            t = {}
            for (L, h) in order[:K]: t.setdefault(L, []).append(h)
            Ctl.targets = t

        # ---- test: WER under greedy decode, disjoint split ----
        conds2 = [("base", None, 0)] + [(nm, rankings[nm], K) for nm in rankings for K in args.top_ks]
        rows, per_clip = [], {}
        for j, (p, ref) in enumerate(test):
            try:
                w = load_utt(p); wn = mk(w, j + 100000)
                mx = int(len(_norm_words(ref)) * 2 + 12)
                inp = build_inputs(wn, ASR_Q, None)
                for (nm, order, K) in conds2:
                    key = nm + f"@K{K}" if nm != "base" else "base"
                    if nm == "base": Ctl.active = False
                    else: set_k(order, K); Ctl.active = True
                    hyp = decode(inp, mx); Ctl.active = False
                    per_clip.setdefault(key, []).append(wer(ref, hyp))
            except Exception as e:
                if j < 3: print(f"  [asr test fail] {type(e).__name__}: {e}", flush=True)
            if (j + 1) % 50 == 0:
                print(f"  asr test {j+1}/{len(test)} ({time.time()-t0:.0f}s)", flush=True)
        for k, v in per_clip.items():
            v = np.array(v); rows.append(dict(cell="asr", snr=args.asr_snr, cond=k, wer=float(v.mean()), n=len(v), rho=float(rho)))
        b = [r_ for r_ in rows if r_["cond"] == "base"][0]["wer"]
        print(f"  [ASR snr={args.asr_snr:g}] base WER {b*100:.1f} | " + " ".join(
            f"{r_['cond']}:{(r_['wer']-b)*100:+.1f}" for r_ in rows if r_["cond"] != "base"), flush=True)
        pd.DataFrame(rows).to_csv(str(RESULTS_DIR / f"audiollm_{tag}_asr.csv"), index=False)
        np.savez_compressed(str(RESULTS_DIR / f"audiollm_{tag}_asr_perclip.npz"),
                            **{f"a|{k}": np.array(v, dtype=np.float32) for k, v in per_clip.items()})
        print(f"Wrote audiollm_{tag}_asr.csv (rho={rho:+.3f})", flush=True)
        return

    # ============ MMAR (native MCQ reasoning) — SELF-CALIBRATED on MMAR's own answer-margin ============
    if args.mode == "mmar":
        import json
        from scipy.stats import spearmanr
        LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]
        letter_ids = [tok(" " + L, add_special_tokens=False)["input_ids"][-1] for L in LETTERS]
        meta = json.load(open(MMAR_DIR / "MMAR-meta.json"))
        meta = [q for q in meta if q.get("choices") and q.get("answer") in q["choices"]]
        perm = np.random.RandomState(args.seed).permutation(len(meta))
        cal = [meta[i] for i in perm[:args.mmar_cal_n]]
        test = [meta[i] for i in perm[args.mmar_cal_n:args.mmar_cal_n + args.mmar_n]]
        print(f"\n[MMAR self-cal] cal={len(cal)} test={len(test)} pipeline={args.pipeline_corrupt}", flush=True)
        t0 = time.time()

        def prep(q, snr, j):
            w = load_wav(str(MMAR_DIR / q["audio_path"].lstrip("./")), secs=30)
            nC = min(len(q["choices"]), len(LETTERS)); ans = q["choices"].index(q["answer"])
            body = q["question"] + "\n" + "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, q["choices"]))
            prompt = body + "\nAnswer with the letter of the correct option only."
            wn = w if snr >= 900 else mix_at_snr(
                w, load_noise_clip_corpus("demand", len(w), np.random.RandomState(7919 + j * 31), sr=SR), float(snr))
            return pc(w), pc(wn), prompt, nC, ans

        def amargin(lo, ans, nC):
            ll = np.array([float(lo[letter_ids[i]]) for i in range(nC)])
            return float(ll[ans] - logsumexp(ll))

        def cos(a, b): return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

        # ---- CALIBRATION on MMAR cal split (same pipeline + SNR as test's corruption regime) ----
        cinp, cans, cnC, base_m, base_cos, pooled_clean = [], [], [], [], [], []
        for j, q in enumerate(cal):
            try:
                wc, wn, prompt, nC, ans = prep(q, args.mmar_cal_snr, j)
                Ctl.active = False
                forward_logits(build_inputs(wc, prompt, " Answer:")); pcl = Pool.last.copy()   # clean reference
                lo = forward_logits(build_inputs(wn, prompt, " Answer:"))                       # noisy base
                cinp.append(build_inputs(wn, prompt, " Answer:")); cans.append(ans); cnC.append(nC)
                base_m.append(amargin(lo, ans, nC)); base_cos.append(cos(pcl, Pool.last)); pooled_clean.append(pcl)
            except Exception as e:
                if j < 3: print(f"  [mmar cal fail] {type(e).__name__}: {e}", flush=True)
        nq = len(cinp); base_m = np.array(base_m); base_cos = np.array(base_cos)
        print(f"  {nq} cal Q; base answer-margin {base_m.mean():.3f} cos {base_cos.mean():.4f} ({time.time()-t0:.0f}s)", flush=True)

        def eval_targets(targets):     # returns (mean Delta-margin, mean Delta-cos) over cal
            Ctl.targets = targets; Ctl.active = True
            dm = np.zeros(nq); dc = np.zeros(nq)
            for j in range(nq):
                lo = forward_logits(cinp[j])
                dm[j] = amargin(lo, cans[j], cnC[j]) - base_m[j]
                dc[j] = cos(pooled_clean[j], Pool.last) - base_cos[j]
            Ctl.active = False
            return float(dm.mean()), float(dc.mean())

        coarse = {L: eval_targets({L: range(N_HEADS)}) for L in range(N_LAYERS)}
        top_m = sorted(coarse, key=lambda L: -coarse[L][0])[:args.mmar_fine_layers]
        top_u = sorted(coarse, key=lambda L: -coarse[L][1])[:args.mmar_fine_layers]
        fine = sorted(set(top_m) | set(top_u))
        print(f"  coarse done ({time.time()-t0:.0f}s); fine layers {fine} (margin-top {top_m}, uni-top {top_u})", flush=True)
        hs = {}
        for L in fine:
            for h in range(N_HEADS): hs[(L, h)] = eval_targets({L: [h]})
            print(f"  fine L{L} done ({time.time()-t0:.0f}s)", flush=True)
        rho = spearmanr([hs[k][0] for k in hs], [hs[k][1] for k in hs])[0]
        print(f"  [RHO_MMAR] rho(margin, unimodal) over {len(hs)} self-calibrated heads = {rho:+.3f}", flush=True)

        order_m = [(int(L), int(h)) for (L, h) in sorted(hs, key=lambda k: -hs[k][0])]
        order_u = [(int(L), int(h)) for (L, h) in sorted(hs, key=lambda k: -hs[k][1])]
        allh = [(L, h) for L in range(N_LAYERS) for h in range(N_HEADS)]
        rr = np.random.RandomState(args.seed + 1); rnd_order = [allh[i] for i in rr.permutation(len(allh))]
        rankings = {"margin": order_m, "unimodal": order_u, "random": rnd_order}
        pd.DataFrame([dict(layer=L, head=h, margin_score=hs[(L, h)][0], uni_score=hs[(L, h)][1]) for (L, h) in hs]) \
            .to_csv(str(RESULTS_DIR / f"mmarrank_{tag}.csv"), index=False)

        # ---- TEST on disjoint MMAR test split ----
        conds = [("base", None, 0)] + [(nm, rankings[nm], K) for nm in rankings for K in args.top_ks]
        rows, per_clip = [], {}
        for snr in args.mmar_snrs:
            rec = {}
            for j, q in enumerate(test):
                try:
                    _, wn, prompt, nC, ans = prep(q, snr, j + 100000)
                    inp = build_inputs(wn, prompt, " Answer:")
                    for (nm, order, K) in conds:
                        key = nm + f"@K{K}" if nm != "base" else "base"
                        if nm == "base": Ctl.active = False
                        else: set_k(order, K); Ctl.active = True
                        lo = forward_logits(inp); Ctl.active = False
                        rec.setdefault(key, []).append(int(int(np.argmax([float(lo[letter_ids[i]]) for i in range(nC)])) == ans))
                except Exception as e:
                    if j < 3: print(f"  [mmar test fail] {type(e).__name__}: {e}", flush=True)
                if (j + 1) % 100 == 0: print(f"  test snr{snr:g} {j+1}/{len(test)} ({time.time()-t0:.0f}s)", flush=True)
            for k, v in rec.items():
                v = np.array(v); rows.append(dict(cell="mmar", snr=snr, cond=k, acc=float(v.mean()), n=len(v), rho=float(rho)))
                per_clip[f"m|{snr}|{k}"] = v.astype(np.int8)
            b = [r_ for r_ in rows if r_["snr"] == snr and r_["cond"] == "base"][0]["acc"]
            print(f"  [MMAR snr={snr:g}] base {b*100:.1f} | " + " ".join(
                f"{r_['cond']}:{(r_['acc']-b)*100:+.1f}" for r_ in rows if r_["snr"] == snr and r_["cond"] != "base"), flush=True)
        pd.DataFrame(rows).to_csv(str(RESULTS_DIR / f"audiollm_{tag}_mmar.csv"), index=False)
        np.savez_compressed(str(RESULTS_DIR / f"audiollm_{tag}_mmar_perclip.npz"), **per_clip)
        print(f"Wrote audiollm_{tag}_mmar.csv (SELF-CALIBRATED, rho={rho:+.3f})", flush=True)
        return
    # ================================ BATTERY ================================

    # ---- cell 1: ESC-50-holdout classification ----
    items = load_esc50_heldout(n_per_class=args.cell1_n_per_class, seed=args.seed)
    classes = items.drop_duplicates("target").sort_values("target")["category"].tolist()
    pretty = [c.replace("_", " ") for c in classes]
    ftids_t = torch.tensor([tok(" " + p, add_special_tokens=False)["input_ids"][0] for p in pretty])
    c2i = {c: i for i, c in enumerate(sorted(items["target"].unique()))}
    print(f"\n[CELL1] esc50ho {len(items)} clips", flush=True)
    rows1, per_clip1 = [], {}
    t0 = time.time()
    for snr in args.cell1_snrs:
        rec = {c[0] + f"@K{c[2]}" if c[0] != "base" else "base": [] for c in conds}
        for j, (_, r) in enumerate(items.iterrows()):
            try:
                w = load_wav(r["abs_path"])
                nz = load_noise_clip_corpus("demand", len(w), np.random.RandomState(7919+j*31), sr=SR)
                noisy = pc(mix_at_snr(w, nz, snr))
                inp = build_inputs(noisy, CLS_Q, CLS_SFX)
                y = c2i[r["target"]]
                for (nm, order, K) in conds:
                    if nm == "base": Ctl.active = False
                    else: set_k(order, K); Ctl.active = True
                    lo = forward_logits(inp)
                    Ctl.active = False
                    pred = int(np.argmax(lo[ftids_t].numpy()))
                    rec[nm + f"@K{K}" if nm != "base" else "base"].append(int(pred == y))
            except Exception as e:
                if j < 3: print(f"  [c1 fail] {type(e).__name__}: {e}", flush=True)
            if (j+1) % 50 == 0: print(f"  c1 snr{snr} {j+1}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)
        for k, v in rec.items():
            v = np.array(v); rows1.append(dict(cell="cls", snr=snr, cond=k, acc=float(v.mean()), n=len(v)))
            per_clip1[f"c1|{snr}|{k}"] = v
        b = [r_ for r_ in rows1 if r_["snr"] == snr and r_["cond"] == "base"][0]["acc"]
        print(f"  [CELL1 snr={snr}] base {b*100:.1f} | " + " ".join(
            f"{r_['cond']}:{(r_['acc']-b)*100:+.1f}" for r_ in rows1 if r_["snr"] == snr and r_["cond"] != "base"), flush=True)

    # checkpoint cell1 (full-holdout runs are hours long; don't lose cell1 to a cell2 failure)
    pd.DataFrame(rows1).to_csv(str(RESULTS_DIR / f"audiollm_{tag}_cell1.csv"), index=False)
    np.savez_compressed(str(RESULTS_DIR / f"audiollm_{tag}_cell1_perclip.npz"), **per_clip1)
    print(f"  [checkpoint] cell1 -> audiollm_{tag}_cell1.csv", flush=True)

    # ---- cell 2: official hallucination benchmark (Object Existence) ----
    q = pd.read_parquet(BEAF_DIR / "oe_test.parquet")
    rs = np.random.RandomState(args.seed)
    qy = q[q.ground_truth == "yes"].sample(args.cell2_n // 2, random_state=rs)
    qn = q[q.ground_truth == "no"].sample(args.cell2_n // 2, random_state=rs)
    qq = pd.concat([qy, qn]).sample(frac=1, random_state=rs).reset_index(drop=True)
    YIDS, NIDS = yes_no_ids()
    print(f"\n[CELL2] object-existence {len(qq)} questions (balanced)", flush=True)
    rows2, per_clip2 = [], {}
    for snr in args.cell2_snrs:
        rec = {}; gt = []
        for j, r in qq.iterrows():
            try:
                w = load_wav(str(BEAF_DIR / "beaf_audio" / r["audio"]), secs=10)
                if snr < 900:
                    nz = load_noise_clip_corpus("demand", len(w), np.random.RandomState(4099+j*17), sr=SR)
                    w = mix_at_snr(w, nz, snr)
                w = pc(w)
                inp = build_inputs(w, r["query"] + " Answer with only yes or no.", None)
                gt.append(1 if r["ground_truth"] == "yes" else 0)
                for (nm, order, K) in conds:
                    key = nm + f"@K{K}" if nm != "base" else "base"
                    if nm == "base": Ctl.active = False
                    else: set_k(order, K); Ctl.active = True
                    lo = forward_logits(inp)
                    Ctl.active = False
                    my = max(float(lo[i]) for i in YIDS) - max(float(lo[i]) for i in NIDS)
                    rec.setdefault(key, []).append(my)
            except Exception as e:
                if j < 3: print(f"  [c2 fail] {type(e).__name__}: {e}", flush=True)
            if (j+1) % 50 == 0: print(f"  c2 snr{snr} {j+1}/{len(qq)} ({time.time()-t0:.0f}s)", flush=True)
        gt = np.array(gt)
        for k, v in rec.items():
            v = np.array(v); pred = (v > 0).astype(int)
            acc = float((pred == gt).mean())
            fyes = float(pred[gt == 0].mean())          # hallucination rate (false yes on absent)
            rows2.append(dict(cell="halluc", snr=snr, cond=k, acc=acc, false_yes=fyes,
                              yes_rate=float(pred.mean()), n=len(v)))
            per_clip2[f"c2|{snr}|{k}|correct"] = (pred == gt).astype(np.int8)
            per_clip2[f"c2|{snr}|{k}|pred"] = pred.astype(np.int8)
        per_clip2[f"c2|{snr}|gt"] = gt.astype(np.int8)
        b = [r_ for r_ in rows2 if r_["snr"] == snr and r_["cond"] == "base"][0]
        print(f"  [CELL2 snr={snr}] base acc {b['acc']*100:.1f} false-yes {b['false_yes']*100:.1f} | " + " ".join(
            f"{r_['cond']}: acc{(r_['acc']-b['acc'])*100:+.1f} fy{(r_['false_yes']-b['false_yes'])*100:+.1f}"
            for r_ in rows2 if r_["snr"] == snr and r_["cond"] != "base"), flush=True)

    out = pd.DataFrame(rows1 + rows2)
    outp = str(RESULTS_DIR / f"audiollm_{tag}.csv"); out.to_csv(outp, index=False)
    np.savez_compressed(str(RESULTS_DIR / f"audiollm_{tag}_perclip.npz"), **per_clip1, **per_clip2)
    print(f"\nWrote {outp}", flush=True)


if __name__ == "__main__":
    main()
