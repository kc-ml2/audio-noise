"""
Phase 1: Granite 4.0 1B-Speech cross-encoder ASR replication.

Addresses review 7 findings:
  P0: Intervention hook used by both teacher-forced scoring AND generation
  P0: Fixed noise draw cached per utterance (not regenerated each call)
  P1: Unimodal = head-ablation restores noisy toward clean ref embedding
  P1: Paired bootstrap inference (5,000 resamples) instead of t-test
  P1: Causal margin via teacher-forced logprob delta
  Hook: Slices pre-output-projection attention (per-head subspace, not mixed)

Architecture:
  Encoder: Conformer (16 layers x 8 heads = 128 total heads)
  Projector: BLIP-2 QFormer (2 layers, 16 heads)
  Decoder: Granite LLM (40 layers, 16 heads)
  K = 3 heads (2.5% of 128)
"""

import argparse, json, random, re, sys, time, gc
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.dalp_methods import (load_noise_clip_corpus, mix_at_snr,
                                  pipeline_corrupt, resample_wav)

MODEL_ID = "ibm-granite/granite-4.0-1b-speech"
SEED = 42
K = 3
DEVICE = "cuda:0"
N_BOOTSTRAP = 5000
SAMPLE_RATE = 16_000
USER_PROMPT = "<|audio|>can you transcribe the speech into a written format?"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT = PROJECT_ROOT / "results" / "granite_phase1"
OUT.mkdir(parents=True, exist_ok=True)


# ─── Data ────────────────────────────────────────────────────────────────────

def load_data(split="test-clean"):
    """Load LibriSpeech test-clean.
    Format: speaker_dir/utterance_dir/speaker-utterance.trans.txt
    """
    base = PROJECT_ROOT / "data" / "librispeech" / "LibriSpeech"
    utterances = []
    for sd in sorted((base / split).iterdir()):
        if not sd.is_dir(): continue
        for cd in sorted(sd.iterdir()):
            if not cd.is_dir(): continue
            trans_files = list(cd.glob("*.trans.txt"))
            if not trans_files:
                continue
            trans = {}
            for line in trans_files[0].read_text().strip().splitlines():
                p = line.strip().split(None, 1)
                if len(p) == 2: trans[p[0]] = p[1].lower().strip()
            for af in sorted(cd.glob("*.flac")):
                stem = af.stem
                if stem in trans:
                    waveform, sr = sf.read(str(af), dtype="float32")
                    if waveform.ndim > 1:
                        waveform = waveform.mean(axis=1)
                    if 1.0 <= waveform.shape[0] / sr <= 15.0:
                        utterances.append((torch.from_numpy(waveform), sr, trans[stem]))
    return utterances


# ─── Noise helpers ───────────────────────────────────────────────────────────

def make_corrupted_pair(w, sr, seed, snr_db=0.0):
    """Return the fixed clean/noisy pair used by every arm for one utterance.

    Both paths traverse the same 8-bit mu-law delivery pipeline.  The noisy path
    additionally receives deterministic babble at the requested SNR, matching
    the paper's ASR protocol.
    """
    if sr != SAMPLE_RATE:
        w = torch.from_numpy(resample_wav(w.detach().cpu().numpy(), sr, SAMPLE_RATE))
    clean = w.detach().cpu().numpy().astype(np.float32)
    rng = np.random.RandomState(seed)
    noise = load_noise_clip_corpus("babble", len(clean), rng, sr=SAMPLE_RATE)
    noisy = mix_at_snr(clean, noise, snr_db).astype(np.float32)
    return (
        torch.from_numpy(pipeline_corrupt(clean, "mulaw", SAMPLE_RATE)),
        torch.from_numpy(pipeline_corrupt(noisy, "mulaw", SAMPLE_RATE)),
    )


# ─── Model ───────────────────────────────────────────────────────────────────

class Granite:
    """Granite 4.0 1B-Speech wrapper with persistent head-ablation hook."""

    def __init__(self, local_files_only=True):
        print(f"Loading {MODEL_ID} on {DEVICE}...")
        self.proc = AutoProcessor.from_pretrained(
            MODEL_ID, local_files_only=local_files_only)
        self.prompt = self.proc.tokenizer.apply_chat_template(
            [{"role": "user", "content": USER_PROMPT}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if DEVICE.startswith("cuda"):
            model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            model_dtype = torch.float32
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL_ID, dtype=model_dtype, device_map=DEVICE,
            low_cpu_mem_usage=True, local_files_only=local_files_only)
        self.model.eval()
        # Persistent hook handle — attached once, toggled on/off
        self._hook_handle = None
        # Head ablation state
        self._active = False  # whether hooks are active
        self._abl_layers = set()  # set of layer indices to ablate
        self._abl_heads = {}  # layer -> list of head indices
        self._hook_calls = 0
        print("Done.")

    @property
    def enc(self):
        # transformers<=4.57 nested this module under `.model`; current releases expose it directly.
        return self.model.encoder if hasattr(self.model, "encoder") else self.model.model.encoder
    @property
    def nl(self): return len(self.enc.layers)
    @property
    def nh(self): return self.model.config.encoder_config.num_heads
    @property
    def hd(self): return self.enc.layers[0].attn.to_q.out_features // self.nh

    # ── Hook management (addresses P0: single hook used everywhere) ──

    def _install_hook(self):
        """Install persistent forward hooks on encoder attention modules.

        Hook location: block.attn.to_out (the output-projection linear layer).
        Slicing the concatenated head-output tensor BEFORE to_out isolates
        per-head subspaces without the shared output-projection mixing them.
        head_dim = 128 for Granite 1B-Speech (1024/8 = 128).
        (Addresses review 7: hook before to_out, not after.)
        """
        def hook_for_layer(layer_idx):
            def hook_fn(module, args):
                """Zero selected concatenated head slices before ``to_out`` mixes them."""
                heads = self._abl_heads.get(layer_idx) if self._active else None
                if not heads:
                    return None
                self._hook_calls += 1
                x = args[0].clone()
                for head_idx in heads:
                    start = head_idx * self.hd
                    x[..., start:start + self.hd] = 0
                return (x,) + args[1:]
            return hook_fn
        if self._hook_handle is not None:
            if isinstance(self._hook_handle, list):
                for h in self._hook_handle:
                    h.remove()
            else:
                self._hook_handle.remove()
        # Register on to_out submodules of each encoder block
        handles = []
        for layer_idx, block in enumerate(self.enc.layers):
            handles.append(block.attn.to_out.register_forward_pre_hook(hook_for_layer(layer_idx)))
        self._hook_handle = handles
        self._hook_installed = True
        return self._hook_handle

    def _set_ablation(self, heads):
        """Set which heads to ablate. heads = list of (layer, head_idx) tuples."""
        self._active = True
        self._abl_layers = set(l for l, _ in heads)
        self._abl_heads = {}
        for l, h in heads:
            self._abl_heads.setdefault(l, []).append(h)

    def _clear_ablation(self):
        """Remove head ablation."""
        self._active = False
        self._abl_layers = set()
        self._abl_heads = {}

    def _setup(self):
        """Install hook once at startup."""
        self._install_hook()

    # ── I/O ──

    def _inputs(self, w):
        """Build the model-card chat prompt and aligned audio placeholders."""
        audio = w.detach().cpu() if isinstance(w, torch.Tensor) else torch.as_tensor(w)
        inputs = self.proc(self.prompt, audio, return_tensors="pt")
        return {k: (v.to(DEVICE) if hasattr(v, "to") else v) for k, v in inputs.items()}

    # ── Encoder-only path (for margin/unimodal attribution) ──

    def encode(self, feats):
        """Run encoder with persistent hooks. Returns final hidden states."""
        return self.enc(feats)

    # ── Teacher-forced scoring (for margin attribution) ──

    def tf_logprob(self, prompt_inputs, transcript, ablate_heads=None):
        """Mean teacher-forced transcript log-probability under an intervention."""
        self._set_ablation(ablate_heads) if ablate_heads else self._clear_ablation()
        try:
            target = self.proc.tokenizer(
                " " + transcript.strip(), add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(DEVICE)
            input_ids = torch.cat([prompt_inputs["input_ids"], target], dim=1)
            labels = torch.full_like(input_ids, -100)
            labels[:, -target.shape[1]:] = target
            scoring_inputs = dict(prompt_inputs)
            scoring_inputs["input_ids"] = input_ids
            scoring_inputs["attention_mask"] = torch.ones_like(input_ids)
            with torch.no_grad():
                output = self.model(**scoring_inputs, labels=labels, use_cache=False)
            return -float(output.loss)
        finally:
            self._clear_ablation()

    # ── Generation ──

    def generate(self, w, max_tok=128):
        """Generate ASR transcription. Uses persistent hook for ablation."""
        inp = self._inputs(w)
        with torch.no_grad():
            gen = self.model.generate(
                **inp, max_new_tokens=max_tok, do_sample=False, num_beams=1)
        new_tokens = gen[:, inp["input_ids"].shape[1]:]
        return self.proc.tokenizer.batch_decode(
            new_tokens, add_special_tokens=False, skip_special_tokens=True
        )[0].strip()

    # ── WER ──

    def wer(self, ref, hyp):
        r = re.findall(r'\b\w+\b', ref.lower())
        h = re.findall(r'\b\w+\b', hyp.lower())
        m, n = len(r), len(h)
        if m == 0: return 0.0
        if n == 0: return 1.0
        dp = list(range(m+1))
        for j in range(1, n+1):
            prev = dp[0]; dp[0] = j
            for i in range(1, m+1):
                c = 0 if r[i-1]==h[j-1] else 1
                dp[i], prev = min(dp[i-1]+1, dp[i]+1, prev+c), dp[i]
        return dp[m] / m


# ─── Margin attribution (causal: teacher-forced logprob delta) ────────────────

def prepare_pairs(utterances, seed_offset=0, snr_db=0.0):
    """Materialize each utterance's fixed shared-pipeline clean/noisy pair once."""
    return [(*make_corrupted_pair(w, sr, SEED + seed_offset + i, snr_db), transcript)
            for i, (w, sr, transcript) in enumerate(utterances)]


def compute_margin_scores(model, calib):
    """
    Causal margin analogue: for each head, measure the change in the
    teacher-forced reference-transcript log-probability under ablation.

    Protocol:
    - Cache one noisy waveform per utterance (addresses P0)
    - Compute baseline tf logprob (no ablation)
    - For each head, ablate and recompute tf logprob
    - Score = ablated_logprob - baseline_logprob
      (positive = removing the head improves the text-anchored objective)
    """
    nl, nh = model.nl, model.nh
    print(f"  Margin: {len(calib)} calib x {nl}L x {nh}H = {len(calib)*nl*nh} ablations")

    scores = {(l,h): [] for l in range(nl) for h in range(nh)}

    for i, (_clean_w, noisy_w, tr) in enumerate(calib):
        t1 = time.time()
        inp = model._inputs(noisy_w)

        # Baseline: no ablation
        base_lp = model.tf_logprob(inp, tr, ablate_heads=None)

        # Per-head ablation
        for l in range(nl):
            for h in range(nh):
                abl_lp = model.tf_logprob(inp, tr, ablate_heads=[(l, h)])
                scores[(l,h)].append(abl_lp - base_lp)

        model._clear_ablation()
        print(f"  [{i+1:2d}/{len(calib)}]  {time.time()-t1:.1f}s  base_lp={base_lp:.1f}")
        gc.collect()
        torch.cuda.empty_cache()

    return scores


# ─── Unimodal attribution (causal: head-ablation restores noisy toward clean) ─

def compute_unimodal_scores(model, calib):
    """
    Causal unimodal: for each head, measure whether ablating it moves the
    noisy encoder representation closer to the clean reference.

    Protocol:
    - Cache one clean and one noisy waveform per utterance (addresses P0)
    - Capture clean encoder hidden states as reference
    - For each head, ablate in noisy forward and measure cosine similarity to clean ref
    - Score = improvement in similarity when head is ablated
      (positive = ablation restores noisy toward clean = head is corrupted)
    """
    nl, nh = model.nl, model.nh
    print(f"  Unimodal: {len(calib)} calib x {nl}L x {nh}H")

    scores = {(l,h): [] for l in range(nl) for h in range(nh)}

    encoder_dtype = next(model.enc.parameters()).dtype
    for i, (clean_w, noisy_w, _tr) in enumerate(calib):
        t1 = time.time()

        c_inp = model._inputs(clean_w)
        n_inp = model._inputs(noisy_w)
        c_feats = c_inp['input_features'].to(dtype=encoder_dtype)
        n_feats = n_inp['input_features'].to(dtype=encoder_dtype)

        # Clean reference: encoder hidden states (no ablation)
        with torch.no_grad():
            clean_ref = model.encode(c_feats)

        # Baseline: noisy forward, no ablation — measure distance to clean ref
        with torch.no_grad():
            model._clear_ablation()
            noisy_base = model.encode(n_feats)
            base_sim = F.cosine_similarity(clean_ref, noisy_base, dim=-1).mean().item()

        # Per-head ablation: measure if ablation improves similarity to clean ref
        for l in range(nl):
            for h in range(nh):
                model._set_ablation([(l, h)])
                with torch.no_grad():
                    noisy_abl = model.encode(n_feats)
                    abl_sim = F.cosine_similarity(clean_ref, noisy_abl, dim=-1).mean().item()
                model._clear_ablation()
                # Score = improvement (abl_sim - base_sim > 0 means ablation restores toward clean)
                scores[(l,h)].append(abl_sim - base_sim)

        print(f"  [{i+1:2d}/{len(calib)}]  {time.time()-t1:.1f}s  base_sim={base_sim:.3f}")
        gc.collect()
        torch.cuda.empty_cache()

    return scores


# ─── Intervention ────────────────────────────────────────────────────────────

def run_intervention(model, test, heads, return_hook_calls=False):
    """Run generation on test set with given head ablations, return WER list."""
    wers, hook_calls = [], []
    for i, (_clean_w, noisy_w, tr) in enumerate(test):
        model._set_ablation(heads) if heads else model._clear_ablation()
        model._hook_calls = 0
        try:
            pred = model.generate(noisy_w)
            wers.append(model.wer(tr, pred))
            hook_calls.append(model._hook_calls)
        finally:
            model._clear_ablation()
        if (i+1) % 30 == 0:
            print(f"    [{i+1:3d}/{len(test)}] WER: {np.mean(wers)*100:5.1f}%")
    return (wers, hook_calls) if return_hook_calls else wers


# ─── Paired bootstrap inference (addresses P1: not t-test) ──────────────────

def paired_bootstrap(wers_a, wers_b, n_boot=N_BOOTSTRAP, seed=SEED):
    """Compute paired bootstrap CI for mean(a - b).
    Returns (mean_diff, ci_lower, ci_upper, p_value).
    All values in percentage points.
    """
    d = np.array(wers_a) - np.array(wers_b)  # differences
    n = len(d)
    d_mean_pp = float(d.mean() * 100)  # convert to percentage points

    rng = np.random.RandomState(seed)
    boot_means = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        boot_means[b] = d[idx].mean() * 100

    ci_lower = float(np.percentile(boot_means, 2.5))
    ci_upper = float(np.percentile(boot_means, 97.5))
    p_val = min(1.0, 2.0 * min(float(np.mean(boot_means <= 0.0)),
                               float(np.mean(boot_means >= 0.0))))

    return d_mean_pp, ci_lower, ci_upper, p_val


# ─── Main ────────────────────────────────────────────────────────────────────

def smoke_test(model, utterance):
    """Validate architecture assumptions and both active/inactive hook paths."""
    waveform, sr, transcript = utterance
    clean_w, _noisy_w = make_corrupted_pair(waveform, sr, SEED)
    print(f"Encoder module: {type(model.enc).__name__}")
    print(f"Attention module: {model.enc.layers[0].attn}")
    print(f"Output projection: {model.enc.layers[0].attn.to_out}")
    print(f"Clean reference: {transcript}")
    print(f"Clean decode:    {model.generate(clean_w)}")

    inputs = model._inputs(clean_w)
    encoder_dtype = next(model.enc.parameters()).dtype
    features = inputs["input_features"].to(dtype=encoder_dtype)
    with torch.no_grad():
        baseline = model.encode(features)
        inactive_repeat = model.encode(features)
    inactive_exact = torch.equal(baseline, inactive_repeat)

    model._hook_calls = 0
    model._set_ablation([(0, 0)])
    with torch.no_grad():
        ablated = model.encode(features)
    active_calls = model._hook_calls
    model._clear_ablation()
    active_delta = float((baseline - ablated).abs().max())

    model._hook_calls = 0
    model._set_ablation([(0, 0)])
    _ = model.generate(clean_w)
    generation_calls = model._hook_calls
    model._clear_ablation()

    baseline_logprob = model.tf_logprob(inputs, transcript)
    model._hook_calls = 0
    ablated_logprob = model.tf_logprob(inputs, transcript, [(0, 0)])
    scoring_calls = model._hook_calls
    scoring_delta = abs(baseline_logprob - ablated_logprob)

    print(f"Inactive hook exact reproduction: {'PASS' if inactive_exact else 'FAIL'}")
    print(f"Active hook changes encoder:      {'PASS' if active_delta > 0 else 'FAIL'} "
          f"(max |delta|={active_delta:.6g}, calls={active_calls})")
    print(f"Generation traverses hook:        {'PASS' if generation_calls > 0 else 'FAIL'} "
          f"(calls={generation_calls})")
    print(f"Teacher forcing traverses hook:   {'PASS' if scoring_calls > 0 and scoring_delta > 0 else 'FAIL'} "
          f"(|delta logprob|={scoring_delta:.6g}, calls={scoring_calls})")
    return (inactive_exact and active_delta > 0 and active_calls > 0 and
            generation_calls > 0 and scoring_calls > 0 and scoring_delta > 0)


def comparison_record(a, b):
    mean, lower, upper, p_value = paired_bootstrap(a, b)
    return {"mean_pp": mean, "ci_lower": lower, "ci_upper": upper, "p": p_value}


def broad_ablation_check(model, utterances, test_n=100):
    """Verify that suppressing every encoder head damages noisy ASR."""
    completed = json.loads((OUT / "results_full.json").read_text())
    expected = {"noise": "babble", "snr_db": 0.0, "pipeline": "mulaw",
                "calib_n": 100, "test_n": 500}
    if completed["protocol"] != expected:
        raise RuntimeError("completed Granite protocol does not match broad-check reconstruction")
    shuffled = utterances[1:]
    random.Random(SEED).shuffle(shuffled)
    raw_test = shuffled[100:600]
    test = prepare_pairs(raw_test[:test_n], seed_offset=100_000)
    baseline = completed["results"]["base"]["per_utterance_wer"][:test_n]
    heads = [(layer, head) for layer in range(model.nl) for head in range(model.nh)]
    broad, hook_calls = run_intervention(model, test, heads, return_hook_calls=True)
    comparison = comparison_record(broad, baseline)
    gate_pass = comparison["mean_pp"] > 0 and comparison["ci_lower"] > 0
    output = {
        "model": MODEL_ID,
        "source_artifact": "results/granite_phase1/results_full.json",
        "subset": {"test_n": test_n, "full_test_indices": [0, test_n - 1],
                   "construction": "first N utterances of the completed deterministic test split"},
        "corruption": "babble@0dB + mulaw",
        "heads": {"count": len(heads), "all_encoder_heads": True,
                  "values": [[layer, head] for layer, head in heads]},
        "baseline": {"mean_wer": float(np.mean(baseline) * 100),
                     "per_utterance_wer": baseline},
        "broad_ablation": {"mean_wer": float(np.mean(broad) * 100),
                           "per_utterance_wer": broad, "hook_calls": hook_calls,
                           "all_generations_traversed_hook": all(value > 0 for value in hook_calls)},
        "broad_minus_baseline": comparison,
        "gate": {"criterion": "paired 95% bootstrap CI for WER damage is strictly above zero",
                 "pass": gate_pass},
    }
    path = OUT / "broad_ablation_validation.json"
    path.write_text(json.dumps(output, indent=2))
    print(json.dumps({"baseline_wer": output["baseline"]["mean_wer"],
                      "broad_wer": output["broad_ablation"]["mean_wer"],
                      "difference": comparison, "pass": gate_pass}, indent=2))
    print(f"Saved {path}")
    return gate_pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "liveness", "pilot", "full", "broad_check"], default="smoke")
    parser.add_argument("--calib-n", type=int, default=None)
    parser.add_argument("--test-n", type=int, default=None)
    parser.add_argument("--allow-download", action="store_true",
                        help="allow Hugging Face downloads instead of requiring the local cache")
    args = parser.parse_args()

    if DEVICE == "cpu":
        print("WARNING: CUDA is unavailable; model validation will be very slow on CPU.")
    t0 = time.time()
    print("=" * 60)
    print(f"GRANITE ASR REPLICATION — {args.mode.upper()}")
    print("=" * 60)

    utterances = load_data()
    if not utterances:
        raise RuntimeError("No eligible LibriSpeech test-clean utterances found")
    model = Granite(local_files_only=not args.allow_download)
    model._setup()
    print(f"Encoder: {model.nl}L x {model.nh}H, head_dim={model.hd}")
    hook_alive = smoke_test(model, utterances[0])
    if not hook_alive:
        raise RuntimeError("Hook validation failed; refusing to run an experiment")
    if args.mode == "smoke":
        print("Smoke test passed. No pilot or paper result was launched.")
        return
    if args.mode == "broad_check":
        broad_ablation_check(model, utterances, test_n=args.test_n or 100)
        return

    default_sizes = {"liveness": (5, 10), "pilot": (20, 150), "full": (100, 500)}
    calib_n = args.calib_n or default_sizes[args.mode][0]
    test_n = args.test_n or default_sizes[args.mode][1]
    shuffled = utterances[1:]
    random.Random(SEED).shuffle(shuffled)
    needed = calib_n + test_n
    if len(shuffled) < needed:
        raise RuntimeError(f"Need {needed} disjoint utterances, found {len(shuffled)}")
    raw_calib = shuffled[:calib_n]
    raw_test = shuffled[calib_n:needed]
    calib = prepare_pairs(raw_calib, seed_offset=10_000)
    test = prepare_pairs(raw_test, seed_offset=100_000)
    print(f"Data: {len(calib)} calibration, {len(test)} disjoint test utterances")

    print("\n[1/5] Competence and headroom gate...")
    clean_wers, noisy_wers = [], []
    gate_n = min(40, len(calib))
    for i in range(gate_n):
        raw_w, raw_sr, transcript = raw_calib[i]
        if raw_sr != SAMPLE_RATE:
            raw_w = torch.from_numpy(resample_wav(
                raw_w.detach().cpu().numpy(), raw_sr, SAMPLE_RATE))
        clean_wers.append(model.wer(transcript, model.generate(raw_w)))
        noisy_wers.append(model.wer(transcript, model.generate(calib[i][1])))
    clean_wer = float(np.mean(clean_wers) * 100)
    noisy_wer = float(np.mean(noisy_wers) * 100)
    damage = noisy_wer - clean_wer
    gate_pass = clean_wer < 50.0 and damage > 5.0
    print(f"Clean WER {clean_wer:.1f}; babble@0 dB + mu-law WER {noisy_wer:.1f}; "
          f"damage {damage:+.1f} points: {'PASS' if gate_pass else 'FAIL'}")
    if not gate_pass:
        raise RuntimeError("Competence/headroom gate failed; refusing attribution run")

    print("\n[2/5] Causal transcript-logprob attribution...")
    margin_scores = compute_margin_scores(model, calib)
    avg_margin = {head: float(np.mean(values)) for head, values in margin_scores.items()}

    print("\n[3/5] Causal clean-reference attribution...")
    unimodal_scores = compute_unimodal_scores(model, calib)
    avg_unimodal = {head: float(np.mean(values)) for head, values in unimodal_scores.items()}

    print("\n[4/5] Selecting heads...")
    margin_heads = [head for head, _ in sorted(avg_margin.items(), key=lambda item: -item[1])[:K]]
    unimodal_heads = [head for head, _ in sorted(avg_unimodal.items(), key=lambda item: -item[1])[:K]]
    all_heads = [(layer, head) for layer in range(model.nl) for head in range(model.nh)]
    random_heads = random.Random(SEED + 1).sample(all_heads, K)
    print(f"Margin:   {margin_heads}")
    print(f"Unimodal: {unimodal_heads}")
    print(f"Random:   {random_heads}")

    print("\n[5/5] Paired intervention evaluation...")
    strategies = {"base": [], "margin": margin_heads,
                  "unimodal": unimodal_heads, "random": random_heads}
    results = {name: run_intervention(model, test, heads) for name, heads in strategies.items()}
    for name, values in results.items():
        print(f"{name:>8}: WER {np.mean(values) * 100:.2f}")

    paired = {
        "margin_minus_unimodal": comparison_record(results["margin"], results["unimodal"]),
        "margin_minus_random": comparison_record(results["margin"], results["random"]),
        "unimodal_minus_random": comparison_record(results["unimodal"], results["random"]),
    }
    for label, record in paired.items():
        print(f"{label:>25}: {record['mean_pp']:+.2f} "
              f"[{record['ci_lower']:+.2f}, {record['ci_upper']:+.2f}], p={record['p']:.4f}")

    success = paired["margin_minus_unimodal"]["mean_pp"] < 0.0
    output = {
        "model": MODEL_ID, "mode": args.mode, "pilot": args.mode != "full",
        "protocol": {"noise": "babble", "snr_db": 0.0, "pipeline": "mulaw",
                     "calib_n": calib_n, "test_n": test_n},
        "K": K, "n_layers": model.nl, "n_heads": model.nh,
        "total_time_s": time.time() - t0, "hook_liveness": hook_alive,
        "gate": {"pass": gate_pass, "clean_wer": clean_wer,
                 "noisy_wer": noisy_wer, "damage_pp": damage},
        "margin_heads": margin_heads, "unimodal_heads": unimodal_heads,
        "random_heads": random_heads,
        "head_scores": {
            "margin": {f"{layer}:{head}": score
                       for (layer, head), score in avg_margin.items()},
            "unimodal": {f"{layer}:{head}": score
                         for (layer, head), score in avg_unimodal.items()},
        },
        "results": {name: {"mean_wer": float(np.mean(values) * 100),
                           "std_wer": float(np.std(values) * 100),
                           "per_utterance_wer": [float(value) for value in values]}
                    for name, values in results.items()},
        "paired": paired, "success": success,
    }
    output_path = OUT / f"results_{args.mode}.json"
    with output_path.open("w") as handle:
        json.dump(output, handle, indent=2)
    print(f"Saved {output_path}")
    if args.mode != "full":
        print("Pilot result only; do not enter it in the paper.")


if __name__ == "__main__":
    main()
