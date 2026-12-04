# -*- coding: utf-8 -*-
"""DALP method comparison: evaluate Design B variants on ESC-50 + DEMAND noise.

Methods compared per SNR:
  M0  baseline    : FINAL_PROJ alone (current DAS audio embedding)
  M1  S3B1        : single best intermediate block at most SNRs
  M2  S3B0        : single best at 20 dB
  M3  equal_mix   : 1/3·{S3B0, S3B1, FINAL_PROJ} (training-free)
  M4  grid_mix    : grid-search the best weight per SNR (oracle upper bound)
  M5  xmaha_mix   : X-Mahalanobis-style learned per-block weights with held-out calibration
  M6  oracle_lay  : oracle per-SNR best single block (informational)

Outputs:
  results/dalp/methods_per_snr.csv with per-SNR accuracy for each method
  + summary printed mean across SNRs

Dataset: ESC-50 stratified 5 clips/class (n=250) at SNR ∈ {-5, 0, 6, 10, 20} dB
mixed with DEMAND noise.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
RESULTS_DIR = PROJECT_ROOT / "results" / "dalp"

DEFAULT_CLAP_ID = "laion/larger_clap_music_and_speech"
ESC50_AUDIO = PROJECT_ROOT / "data" / "ESC-50-master" / "audio"
ESC50_META  = PROJECT_ROOT / "data" / "ESC-50-master" / "meta" / "esc50.csv"
US8K_AUDIO  = PROJECT_ROOT / "data" / "UrbanSound8K" / "audio"
US8K_META   = PROJECT_ROOT / "data" / "UrbanSound8K" / "metadata" / "UrbanSound8K.csv"
GTZAN_ROOT  = PROJECT_ROOT / "data" / "GTZAN" / "data" / "genres"
RAVDESS_ROOT = PROJECT_ROOT / "data" / "RAVDESS"
DEMAND_ROOT = PROJECT_ROOT / "data" / "Demand"


def load_esc50_items(n_per_class=5, seed=0):
    meta = pd.read_csv(ESC50_META)
    rng = np.random.RandomState(seed)
    rows = []
    for cls, g in meta.groupby("category"):
        idx = rng.choice(len(g), size=min(n_per_class, len(g)), replace=False)
        for i in idx:
            r = g.iloc[i]
            rows.append(dict(filename=r["filename"], category=r["category"], target=int(r["target"]),
                             abs_path=str(ESC50_AUDIO / r["filename"])))
    return pd.DataFrame(rows).reset_index(drop=True)


def load_gtzan_items(n_per_class=50, seed=0):
    """GTZAN: 10 genres × 100 clips × 30s each at 22050 Hz."""
    rng = np.random.RandomState(seed)
    rows = []
    genres = sorted([g for g in os.listdir(GTZAN_ROOT) if (GTZAN_ROOT / g).is_dir()])
    cls_to_idx = {g: i for i, g in enumerate(genres)}
    for g in genres:
        files = sorted([f for f in os.listdir(GTZAN_ROOT / g) if f.endswith(".wav")])
        if n_per_class is not None and len(files) > n_per_class:
            idx = rng.choice(len(files), size=n_per_class, replace=False)
            files = [files[i] for i in sorted(idx)]
        for fn in files:
            rows.append(dict(filename=fn, category=g, target=cls_to_idx[g],
                             abs_path=str(GTZAN_ROOT / g / fn)))
    return pd.DataFrame(rows).reset_index(drop=True)


def load_gtzan_heldout(n_cal_per_class=5, test_n_per_class=50, seed=0):
    """Held-out GTZAN calibration split: n_cal_per_class clips/genre GUARANTEED DISJOINT
    from load_gtzan_items(test_n_per_class, seed) (the test set). For the domain-matched-
    calibration experiment (calibrate on target-domain music, test on disjoint music)."""
    test_files = set(load_gtzan_items(n_per_class=test_n_per_class, seed=seed)["filename"])
    rows = []
    genres = sorted([g for g in os.listdir(GTZAN_ROOT) if (GTZAN_ROOT / g).is_dir()])
    cls_to_idx = {g: i for i, g in enumerate(genres)}
    for g in genres:
        files = sorted([f for f in os.listdir(GTZAN_ROOT / g)
                        if f.endswith(".wav") and f not in test_files])
        for fn in files[:n_cal_per_class]:
            rows.append(dict(filename=fn, category=g, target=cls_to_idx[g],
                             abs_path=str(GTZAN_ROOT / g / fn)))
    return pd.DataFrame(rows).reset_index(drop=True)


# RAVDESS emotion code (filename field 3) -> human label. Speech-emotion task: a 5th
# task family beyond sound-event/genre, to test NCHI noise-robustness off-domain.
RAVDESS_EMO = {1: "neutral", 2: "calm", 3: "happy", 4: "sad",
               5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}


def load_ravdess_items(n_per_class=50, seed=0, actors=None):
    """RAVDESS emotion clips, optionally restricted to actor IDs.

    The actor filter supports a prompt-development/evaluation split without
    allowing clips from the same speaker into both partitions.
    """
    rng = np.random.RandomState(seed)
    actor_ids = None if actors is None else {int(a) for a in actors}
    emos = sorted(RAVDESS_EMO.keys())                       # 1..8
    cls_to_idx = {RAVDESS_EMO[e]: i for i, e in enumerate(emos)}
    by_emo = {e: [] for e in emos}
    for actor in sorted(os.listdir(RAVDESS_ROOT)):
        ad = RAVDESS_ROOT / actor
        if not ad.is_dir():
            continue
        try:
            actor_id = int(actor.rsplit("_", 1)[-1])
        except ValueError:
            continue
        if actor_ids is not None and actor_id not in actor_ids:
            continue
        for fn in sorted(os.listdir(ad)):
            if not fn.endswith(".wav"):
                continue
            parts = fn.split(".")[0].split("-")
            if len(parts) != 7:
                continue
            e = int(parts[2])
            if e in by_emo:
                by_emo[e].append((str(ad / fn), actor_id))
    rows = []
    for e in emos:
        files = by_emo[e]
        if n_per_class is not None and len(files) > n_per_class:
            idx = rng.choice(len(files), size=n_per_class, replace=False)
            files = [files[i] for i in sorted(idx)]
        for p, actor_id in files:
            rows.append(dict(filename=os.path.basename(p), category=RAVDESS_EMO[e],
                             target=cls_to_idx[RAVDESS_EMO[e]], abs_path=p, actor=actor_id))
    return pd.DataFrame(rows).reset_index(drop=True)


def load_ravdess_prompt_dev(n_per_class=None, seed=0):
    """Actor-disjoint prompt-development split (actors 1--6)."""
    return load_ravdess_items(n_per_class=n_per_class, seed=seed, actors=range(1, 7))


def load_ravdess_evaluation(n_per_class=None, seed=0):
    """Untouched actor-disjoint evaluation split (actors 7--24)."""
    return load_ravdess_items(n_per_class=n_per_class, seed=seed, actors=range(7, 25))


CREMAD_ROOT = PROJECT_ROOT / "data" / "cremad" / "AudioWAV"
CREMAD_EMO = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful",
              "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
NSYNTH_ROOT = PROJECT_ROOT / "data" / "nsynth" / "nsynth-test"


def load_cremad_items(n_per_class=100, seed=0):
    """CREMA-D speech emotion: 6 emotions. Filename {actor}_{sentence}_{EMO}_{level}.wav.
    Reported as a zero-shot benchmark by MS-CLAP, GLAP, and M2D-CLAP."""
    rng = np.random.RandomState(seed)
    emos = sorted(CREMAD_EMO.values()); c2i = {e: i for i, e in enumerate(emos)}
    by = {e: [] for e in emos}
    for f in sorted(os.listdir(CREMAD_ROOT)) if CREMAD_ROOT.exists() else []:
        if not f.endswith(".wav"):
            continue
        parts = f.split("_")
        if len(parts) >= 3 and parts[2] in CREMAD_EMO:
            by[CREMAD_EMO[parts[2]]].append(str(CREMAD_ROOT / f))
    rows = []
    for e in emos:
        fs = by[e]
        if n_per_class is not None and len(fs) > n_per_class:
            idx = rng.choice(len(fs), size=n_per_class, replace=False); fs = [fs[i] for i in sorted(idx)]
        for p in fs:
            rows.append(dict(filename=os.path.basename(p), category=e, target=c2i[e], abs_path=p))
    return pd.DataFrame(rows).reset_index(drop=True)


def load_nsynth_items(n_per_class=100, seed=0):
    """NSynth instrument-family classification (11 families). Labels from examples.json.
    Reported as a zero-shot benchmark by MS-CLAP, GLAP, and M2D-CLAP."""
    meta = json.load(open(NSYNTH_ROOT / "examples.json"))
    rng = np.random.RandomState(seed)
    fams = sorted(set(v["instrument_family_str"] for v in meta.values()))
    c2i = {f: i for i, f in enumerate(fams)}
    by = {f: [] for f in fams}
    for k, v in meta.items():
        by[v["instrument_family_str"]].append(str(NSYNTH_ROOT / "audio" / f"{k}.wav"))
    rows = []
    for f in fams:
        ps = by[f]
        if n_per_class is not None and len(ps) > n_per_class:
            idx = rng.choice(len(ps), size=n_per_class, replace=False); ps = [ps[i] for i in sorted(idx)]
        for p in ps:
            rows.append(dict(filename=os.path.basename(p), category=f.replace("_", " "), target=c2i[f], abs_path=p))
    return pd.DataFrame(rows).reset_index(drop=True)


def load_esc50_heldout(n_per_class=None, seed=0, cal_seed=0, cal_n_per_class=5):
    """ESC-50 TEST split disjoint from the calibration clips (which load_esc50_items(cal_n_per_class,
    cal_seed) selects for head-ID). Guarantees no clip-level leak when testing NCHI on ESC-50."""
    meta = pd.read_csv(ESC50_META)
    cal = set(load_esc50_items(n_per_class=cal_n_per_class, seed=cal_seed)["filename"])
    rng = np.random.RandomState(seed + 1000); rows = []
    for cls, g in meta.groupby("category"):
        g = g[~g["filename"].isin(cal)]
        if n_per_class is not None and len(g) > n_per_class:
            g = g.iloc[sorted(rng.choice(len(g), size=n_per_class, replace=False))]
        for _, r in g.iterrows():
            rows.append(dict(filename=r["filename"], category=r["category"], target=int(r["target"]),
                             abs_path=str(ESC50_AUDIO / r["filename"])))
    return pd.DataFrame(rows).reset_index(drop=True)


def load_us8k_items(n_per_class=25, seed=0):
    """UrbanSound8K: 10 classes × 8732 total clips."""
    meta = pd.read_csv(US8K_META)
    rng = np.random.RandomState(seed)
    rows = []
    for cls, g in meta.groupby("class"):
        idx = rng.choice(len(g), size=min(n_per_class, len(g)), replace=False)
        for i in idx:
            r = g.iloc[i]
            abs_path = str(US8K_AUDIO / f"fold{int(r['fold'])}" / r["slice_file_name"])
            rows.append(dict(filename=r["slice_file_name"], category=r["class"],
                             target=int(r["classID"]), abs_path=abs_path))
    return pd.DataFrame(rows).reset_index(drop=True)


_DEMAND_POOL = {}   # (sr, target_len) -> np.ndarray [P, target_len] float32  (built once/process)


def _build_demand_pool(target_len, sr, n_pool=1260, per_file_chunks=70, seed=None):
    if seed is None:
        # DEMAND_POOL_SEED_OFFSET selects an independent noise-realization pool (different files
        # per env + different chunk positions) for multi-realization robustness replicates.
        seed = 20260714 + int(os.environ.get("DEMAND_POOL_SEED_OFFSET", "0"))
    """One DEMAND chunk pool per (sr, target_len): read one wav per environment ONCE (diverse
    across the 18 DEMAND scenes), extract random chunks. Replaces per-call full-file reads that
    ran at ~3 clips/s. Deterministic given the seed, so noise realizations are reproducible."""
    import soundfile as sf
    envs = sorted([p for p in DEMAND_ROOT.iterdir() if p.is_dir()])
    prng = np.random.RandomState(seed)
    files = []
    for env in envs:
        ws = sorted(env.glob("*.wav"))
        if ws:
            files.append(ws[prng.randint(len(ws))])
    prng.shuffle(files)
    chunks = []
    for f in files:
        if len(chunks) >= n_pool:
            break
        n_w, n_sr = sf.read(str(f))
        if getattr(n_w, "ndim", 1) > 1:
            n_w = n_w.mean(axis=1)
        if n_sr != sr:
            n_w = resample_wav(n_w.astype(np.float32), n_sr, sr)   # anti-aliased polyphase
        n_w = n_w.astype(np.float32)
        if len(n_w) < target_len:
            n_w = np.tile(n_w, target_len // len(n_w) + 1)
        for _ in range(per_file_chunks):
            if len(chunks) >= n_pool:
                break
            st = prng.randint(0, len(n_w) - target_len + 1)
            chunks.append(n_w[st:st + target_len].copy())
    return np.stack(chunks[:n_pool])


def load_noise_clip(target_len, rng, sr=48000):
    key = (int(sr), int(target_len))
    pool = _DEMAND_POOL.get(key)
    if pool is None:
        pool = _build_demand_pool(target_len, sr)
        _DEMAND_POOL[key] = pool
    return pool[rng.randint(len(pool))].copy()


# --- Multi-corpus noise for seen-vs-unseen evaluation ----------------------
MUSAN_ROOT = PROJECT_ROOT / "data" / "musan"
TAU_ROOT   = PROJECT_ROOT / "data" / "tau_mobile_extracted"
_NOISE_FILES = {}  # corpus -> list[Path], cached


def _noise_file_list(corpus):
    if corpus in _NOISE_FILES:
        return _NOISE_FILES[corpus]
    import glob
    if corpus == "demand":
        files = [p for env in sorted(DEMAND_ROOT.iterdir()) if env.is_dir()
                 for p in sorted(env.glob("*.wav"))]
    elif corpus == "musan":
        # additive-noise track only (music/speech excluded), recurse
        files = [Path(p) for p in glob.glob(str(MUSAN_ROOT / "noise" / "**" / "*.wav"), recursive=True)]
    elif corpus == "tau":
        files = [Path(p) for p in glob.glob(str(TAU_ROOT / "**" / "*.wav"), recursive=True)]
    else:
        files = []
    _NOISE_FILES[corpus] = files
    return files


_RAVDESS_SPEECH = None


def make_babble(target_len, rng, sr=48000, n_talkers=6):
    """Multi-talker BABBLE noise (domain-matched degradation for SPEECH tasks): sum of n_talkers
    random speech clips, RMS-normalized. Prefers the MUSAN speech corpus (the standard babble
    source in speech-robustness literature); falls back to RAVDESS. Both are disjoint from the
    CREMA-D emotion test set (different corpora)."""
    global _RAVDESS_SPEECH
    import glob, soundfile as sf
    if _RAVDESS_SPEECH is None:
        musan_speech = glob.glob(str(MUSAN_ROOT / "speech" / "**" / "*.wav"), recursive=True)
        _RAVDESS_SPEECH = sorted(musan_speech) if musan_speech else \
            sorted(glob.glob(str(PROJECT_ROOT / "data" / "RAVDESS" / "Actor_*" / "*.wav")))
    mix = np.zeros(target_len, dtype=np.float32)
    for _ in range(n_talkers):
        w, s = sf.read(_RAVDESS_SPEECH[rng.randint(len(_RAVDESS_SPEECH))])
        if getattr(w, "ndim", 1) > 1: w = w.mean(axis=1)
        if s != sr:
            r = sr / s; nl = int(len(w) * r); w = w[(np.arange(nl) / r).astype(np.int64).clip(0, len(w)-1)]
        w = w.astype(np.float32)
        w = np.tile(w, target_len // len(w) + 1)[:target_len] if len(w) < target_len else w[:target_len]
        mix += w
    return (mix / (np.sqrt(np.mean(mix ** 2)) + 1e-9)).astype(np.float32)


_MUSAN_MUSIC = None


def make_music_noise(target_len, rng, sr=48000):
    """Competing-MUSIC noise (domain-matched degradation for MUSIC tasks): a random MUSAN music
    clip. Falls back to Gaussian only if MUSAN music is unavailable."""
    global _MUSAN_MUSIC
    import glob, soundfile as sf
    if _MUSAN_MUSIC is None:
        _MUSAN_MUSIC = glob.glob(str(MUSAN_ROOT / "music" / "**" / "*.wav"), recursive=True)
    if not _MUSAN_MUSIC:
        return rng.randn(target_len).astype(np.float32)
    w, s = sf.read(_MUSAN_MUSIC[rng.randint(len(_MUSAN_MUSIC))])
    if getattr(w, "ndim", 1) > 1: w = w.mean(axis=1)
    if s != sr:
        r = sr / s; nl = int(len(w) * r); w = w[(np.arange(nl) / r).astype(np.int64).clip(0, len(w)-1)]
    w = w.astype(np.float32)
    return (np.tile(w, target_len // len(w) + 1)[:target_len] if len(w) < target_len else w[:target_len])


MIX_NOISE_TYPES = ("demand", "musan", "babble", "gaussian", "music")


def load_noise_clip_corpus(corpus, target_len, rng, sr=48000):
    """Sample a random noise chunk from a named corpus.
    corpus in {demand, musan, tau, gaussian, babble, music, mix}. Falls back to DEMAND if empty.
    'mix' draws a random additive-noise TYPE per call (deterministic given rng) so calibration and
    evaluation see a mixture of noise conditions rather than one corpus."""
    if corpus == "mix":
        pick = MIX_NOISE_TYPES[rng.randint(len(MIX_NOISE_TYPES))]
        return load_noise_clip_corpus(pick, target_len, rng, sr=sr)
    if corpus == "gaussian":
        return rng.randn(target_len).astype(np.float32)
    if corpus == "babble":
        return make_babble(target_len, rng, sr=sr)
    if corpus == "music":
        return make_music_noise(target_len, rng, sr=sr)
    if corpus == "demand":
        return load_noise_clip(target_len, rng, sr=sr)
    import soundfile as sf
    files = _noise_file_list(corpus)
    if not files:
        return load_noise_clip(target_len, rng, sr=sr)  # safe fallback
    n_w, n_sr = sf.read(str(files[rng.randint(len(files))]))
    if getattr(n_w, "ndim", 1) > 1:
        n_w = n_w.mean(axis=1)
    if n_sr != sr:
        ratio = sr / n_sr
        new_len = int(len(n_w) * ratio)
        idx = (np.arange(new_len) / ratio).astype(np.int64).clip(0, len(n_w) - 1)
        n_w = n_w[idx]
    if len(n_w) < target_len:
        n_w = np.tile(n_w, target_len // len(n_w) + 1)
    start = rng.randint(0, len(n_w) - target_len + 1)
    return n_w[start:start + target_len].astype(np.float32)


def resample_wav(wav, sr_from, sr_to):
    """Anti-aliased polyphase resampling (scipy). The previous nearest-index decimation ALIASES on
    downsampling (audit 2026-07-11): depressed every 16k-target backbone eval (GLAP -5pt ESC-50,
    similar risk M2D/Cacophony). Use this for all signal-path resampling."""
    if sr_from == sr_to:
        return wav.astype(np.float32)
    import math
    from scipy.signal import resample_poly
    g = math.gcd(int(sr_to), int(sr_from))
    return resample_poly(wav, int(sr_to) // g, int(sr_from) // g).astype(np.float32)


def pipeline_corrupt(wav, kind, sr=48000):
    """Apply a PIPELINE corruption (degraded audio-delivery chain, not environmental noise):
    everything the encoder sees passes through this. For the corruption-necessity experiments
    (2026-07-11): does unimodal-consistency attribution survive a degraded pipeline?
      mulaw      8-bit mu-law codec round-trip (telephony)
      lowpass4k  order-8 Butterworth low-pass at 4 kHz (band-limited channel)
      clip       hard clipping at 30% of peak amplitude (saturated gain stage)
    """
    if kind in (None, "none"):
        return wav
    x = wav.astype(np.float32)
    if kind == "mulaw":
        mu = 255.0
        peak = float(np.abs(x).max()) + 1e-9
        y = x / peak
        y = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
        y = np.round((y + 1.0) * 127.5) / 127.5 - 1.0          # 8-bit quantization
        y = np.sign(y) * ((1.0 + mu) ** np.abs(y) - 1.0) / mu
        return (y * peak).astype(np.float32)
    if kind == "lowpass4k":
        from scipy.signal import butter, sosfiltfilt
        sos = butter(8, 4000.0 / (sr / 2.0), btype="low", output="sos")
        return sosfiltfilt(sos, x).astype(np.float32)
    if kind == "clip":
        t = 0.3 * (float(np.abs(x).max()) + 1e-9)
        return np.clip(x, -t, t).astype(np.float32)
    if kind == "alias8k":
        # nearest-decimate to half-band then zero-order-hold back: aliasing corruption — the
        # CONTROLLED version of the resampling bug that originally exposed the reference-corruption
        # mechanism (audit 2026-07-11); folds all content above sr/4 back into band.
        y = np.repeat(x[::2], 2)
        return y[:len(x)].astype(np.float32)
    raise ValueError(f"unknown pipeline corruption: {kind}")


def mix_at_snr(clean, noise, snr_db):
    clean_rms = np.sqrt(np.mean(clean ** 2) + 1e-10)
    noise_rms = np.sqrt(np.mean(noise ** 2) + 1e-10)
    target_noise_rms = clean_rms / (10 ** (snr_db / 20.0))
    return clean + noise * (target_noise_rms / noise_rms)


def spectral_subtract(wav, sr=48000, n_fft=1024, hop=256, alpha=1.5, floor=0.1):
    """Classic spectral-subtraction denoiser (Boll 1979) — a denoising FRONT-END baseline.

    Estimates the per-bin noise magnitude as a low percentile over time (robust to stationary
    additive noise like DEMAND), subtracts it (over-subtraction alpha) with a spectral floor,
    and reconstructs with the noisy phase. Used as a 'just denoise first' baseline for NCHI.
    """
    import librosa
    S = librosa.stft(wav.astype(np.float32), n_fft=n_fft, hop_length=hop)
    mag, phase = np.abs(S), np.angle(S)
    noise_mag = np.percentile(mag, 10, axis=1, keepdims=True)      # per-bin noise floor estimate
    clean_mag = np.maximum(mag - alpha * noise_mag, floor * mag)   # subtract + spectral floor
    out = librosa.istft(clean_mag * np.exp(1j * phase), hop_length=hop, length=len(wav))
    return out.astype(np.float32)


TAU_SCENES_ROOT = PROJECT_ROOT / "data" / "tau_mobile_extracted" / "TAU-urban-acoustic-scenes-2020-mobile-development"


def load_tau_scenes(n_per_class=50, seed=0):
    """TAU Urban Acoustic Scenes 2020 (mobile): 10 scenes, REAL recordings with environmental
    noise CO-RECORDED (no synthetic mixing). Real-world external-validity test set. Uses the
    OFFICIAL fold1 evaluation split (2,968 clips) — not the training partition."""
    meta = pd.read_csv(TAU_SCENES_ROOT / "meta.csv", sep="\t")
    eval_setup = TAU_SCENES_ROOT / "evaluation_setup" / "fold1_evaluate.csv"
    if eval_setup.exists():                                   # restrict to the standard eval split
        ev = pd.read_csv(eval_setup, sep="\t")
        meta = meta[meta["filename"].isin(set(ev["filename"]))]
    scenes = sorted(meta["scene_label"].unique())
    c2i = {s: i for i, s in enumerate(scenes)}
    rng = np.random.RandomState(seed); rows = []
    for s, g in meta.groupby("scene_label"):
        idx = rng.choice(len(g), size=min(n_per_class, len(g)), replace=False)
        for i in idx:
            r = g.iloc[i]
            rows.append(dict(filename=r["filename"], category=s, target=c2i[s],
                             abs_path=str(TAU_SCENES_ROOT / r["filename"])))
    return pd.DataFrame(rows).reset_index(drop=True)


FSD50K_EVAL_AUDIO = PROJECT_ROOT / "data" / "FSD50K.eval_audio"
FSD50K_GT = PROJECT_ROOT / "data" / "FSD50K.ground_truth"


def load_fsd50k_items(n_per_class=100000, seed=0):
    """FSD50K eval set: 10,231 clips, 200 AudioSet classes, MULTILABEL.

    Zero-shot metric is top-1-in-labels: a prediction is correct if the argmax class over the
    200-way text prototypes is among the clip's ground-truth labels. Returns a DataFrame with
      abs_path, filename, category (primary = most-specific/first label), target (primary vocab
      idx), label_ids (list of ALL ground-truth vocab indices).
    df.attrs['vocab'] holds the full 200 class-name list (position == vocab index) so the caller
    can build the complete prototype bank. n_per_class subsamples per PRIMARY class (large = all)."""
    vocab = pd.read_csv(FSD50K_GT / "vocabulary.csv", header=None)     # idx, name, mid
    names = vocab[1].tolist()                                          # position == vocab idx
    name2idx = {n: i for i, n in enumerate(names)}
    ev = pd.read_csv(FSD50K_GT / "eval.csv")
    rows = []
    for _, r in ev.iterrows():
        ids = [name2idx[l] for l in str(r["labels"]).split(",") if l in name2idx]
        if not ids:
            continue
        prim = ids[0]                                                  # FSD50K lists leaf label first
        rows.append(dict(filename=str(r["fname"]), category=names[prim], target=prim,
                         label_ids=ids, abs_path=str(FSD50K_EVAL_AUDIO / f"{r['fname']}.wav")))
    df = pd.DataFrame(rows)
    if n_per_class is not None and n_per_class < 100000:
        df = (df.groupby("target", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), n_per_class), random_state=seed)))
    df = df.reset_index(drop=True)
    df.attrs["vocab"] = names
    return df


REAL_RIR_ROOT = PROJECT_ROOT / "data" / "rirs" / "RIRS_NOISES" / "real_rirs_isotropic_noises"
_REAL_RIRS = None


def _real_rir_list():
    """Real recorded RIRs from OpenSLR RIRS_NOISES (AIR + RWCP + REVERB databases) — the same
    source the DNS Challenge uses for reverb simulation. Filtered to RIR files (not noises)."""
    global _REAL_RIRS
    if _REAL_RIRS is None:
        import glob
        files = glob.glob(str(REAL_RIR_ROOT / "*.wav"))
        _REAL_RIRS = sorted(p for p in files if any(t in os.path.basename(p).lower()
                                                    for t in ("rir", "air", "rwcp", "reverb")))
    return _REAL_RIRS


def make_real_reverb(wav, sr=48000, rng=None):
    """Convolve with a RANDOM REAL recorded RIR (OpenSLR RIRS_NOISES). RMS-matched to the input
    so loudness is not a confound. This is the realistic counterpart to the synthetic make_reverb."""
    import soundfile as sf
    from scipy.signal import fftconvolve
    if rng is None:
        rng = np.random
    files = _real_rir_list()
    h, hsr = sf.read(files[rng.randint(len(files))])
    if getattr(h, "ndim", 1) > 1:
        h = h[:, 0]                                      # first channel for multichannel RIRs
    if hsr != sr:                                        # resample RIR to clip rate
        ratio = sr / hsr; nl = int(len(h) * ratio)
        h = h[(np.arange(nl) / ratio).astype(np.int64).clip(0, len(h) - 1)]
    h = h.astype(np.float32)
    peak = int(np.argmax(np.abs(h)))                     # align direct path to t=0
    h = h[peak:] if peak < len(h) - 8 else h
    out = fftconvolve(wav, h)[:len(wav)].astype(np.float32)
    in_rms = np.sqrt(np.mean(wav ** 2) + 1e-12); out_rms = np.sqrt(np.mean(out ** 2) + 1e-12)
    return (out * (in_rms / out_rms)).astype(np.float32)


_DNS_MODEL = None


def dns_enhance(wav, sr=48000):
    """SOTA learned speech enhancer front-end (Facebook DNS denoiser, dns64). The strong
    'just enhance first' baseline (vs spectral subtraction). Runs at 16 kHz; output RMS-matched
    to the input so loudness is not a confound, then resampled back to the input rate for CLAP."""
    global _DNS_MODEL
    import torch
    if _DNS_MODEL is None:
        from denoiser import pretrained
        _DNS_MODEL = pretrained.dns64().eval()
    n = len(wav)
    if sr != 16000:
        x = resample_wav(wav.astype(np.float32), sr, 16000)   # polyphase (was aliasing nearest-index)
    else:
        x = wav.astype(np.float32)
    with torch.no_grad():
        y = _DNS_MODEL(torch.from_numpy(x)[None, None])[0, 0].numpy()
    in_rms = np.sqrt(np.mean(x ** 2) + 1e-12); out_rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    y = y * (in_rms / out_rms)                                   # RMS-match (enhancer shouldn't change loudness)
    if sr != 16000:
        y = resample_wav(y, 16000, sr)
        y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return (y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))).astype(np.float32)


def wpe_dereverb(wav, sr=48000, taps=10, delay=3, iterations=3):
    """WPE (Weighted Prediction Error) single-channel dereverberation — the classical dereverb
    front-end baseline (nara_wpe). 'Why not just dereverb first?' baseline for the reverb table.

    Runs WPE at 16 kHz (the standard rate for dereverb; ~10x faster than 48 kHz), then resamples
    the dereverberated signal back to the input rate for CLAP."""
    from nara_wpe.wpe import wpe
    from nara_wpe.utils import stft, istft
    n = len(wav)
    if sr != 16000:                                               # downsample to 16k for WPE
        ratio = 16000 / sr; nl = int(n * ratio)
        x = wav[(np.arange(nl) / ratio).astype(np.int64).clip(0, n - 1)].astype(np.float32)
    else:
        x = wav.astype(np.float32)
    Y = stft(x, size=512, shift=128).T[None]                      # [1ch, F, T]
    Z = wpe(Y, taps=taps, delay=delay, iterations=iterations, statistics_mode="full")
    d = istft(Z[0].T, size=512, shift=128).astype(np.float32)
    if sr != 16000:                                               # upsample back to input rate
        ratio = sr / 16000; nl = n
        d = d[(np.arange(nl) / ratio).astype(np.int64).clip(0, len(d) - 1)]
    return (d[:n] if len(d) >= n else np.pad(d, (0, n - len(d)))).astype(np.float32)


def make_reverb(wav, rt60, sr=48000, rng=None):
    """Apply reverberation via a synthetic exponential-decay RIR (Schroeder/Moorer model).

    A NON-ADDITIVE corruption (convolutional) to complement additive noise. The RIR is
    exponentially-decaying white noise with reverberation time rt60 (seconds); rt60=0 returns
    the dry signal. Output RMS is matched to the input to remove loudness as a confound, so
    the only change is the temporal smearing of reverberation.
    """
    if rng is None:
        rng = np.random
    if rt60 <= 1e-3:
        return wav.astype(np.float32)
    from scipy.signal import fftconvolve
    L = max(8, int(rt60 * sr))                                   # RIR ~ rt60 seconds long
    t = np.arange(L) / sr
    h = rng.randn(L).astype(np.float32) * np.exp(-6.9078 * t / rt60).astype(np.float32)  # -60dB at rt60
    h[0] = 1.0                                                   # direct path
    h = h / (np.linalg.norm(h) + 1e-9)
    out = fftconvolve(wav, h)[:len(wav)].astype(np.float32)
    in_rms = np.sqrt(np.mean(wav ** 2) + 1e-12); out_rms = np.sqrt(np.mean(out ** 2) + 1e-12)
    return (out * (in_rms / out_rms)).astype(np.float32)


def extract_features(model, processor, items, snrs, device, sr_target=48000, clip_len=5*48000, seed=0):
    """Returns:
       feats_clean: dict { block_idx: ndarray [N, D] }   # one set across all SNRs (clean does not change)
       feats_noisy: dict { snr: { block_idx: ndarray [N, D] } }
       final_clean: ndarray [N, D_final]
       final_noisy: dict { snr: ndarray [N, D_final] }
       labels:      ndarray [N]
    """
    import torch
    import soundfile as sf

    enc = model.audio_model.audio_encoder

    bag = {}
    def make_hook(gidx):
        def hook(module, input, output):
            x = output[0] if isinstance(output, tuple) else output
            if x.ndim == 3:
                bag[gidx] = x.mean(dim=1).detach().float().cpu()
            elif x.ndim == 4:
                bag[gidx] = x.mean(dim=(2, 3)).detach().float().cpu()
            else:
                bag[gidx] = x.detach().float().cpu()
        return hook

    handles = []
    block_labels = []
    g = 0
    for li, stage in enumerate(enc.layers):
        for bi, blk in enumerate(stage.blocks):
            handles.append(blk.register_forward_hook(make_hook(g)))
            block_labels.append(f"S{li}B{bi}")
            g += 1
    n_blocks = g

    @torch.inference_mode()
    def forward(audio_np):
        bag.clear()
        inp = processor(audios=audio_np, sampling_rate=48000, return_tensors="pt").to(device)
        out = model.get_audio_features(**inp)
        per_b = {i: bag[i][0].numpy() for i in bag}
        final = out[0].detach().float().cpu().numpy()
        final = final / (np.linalg.norm(final) + 1e-10)
        for i in per_b:
            v = per_b[i]
            per_b[i] = v / (np.linalg.norm(v) + 1e-10)
        return per_b, final

    feats_clean = {i: [] for i in range(n_blocks)}
    feats_noisy = {snr: {i: [] for i in range(n_blocks)} for snr in snrs}
    final_clean, final_noisy = [], {snr: [] for snr in snrs}
    labels = []
    print(f"  Extracting features for n={len(items)} clips × {len(snrs)} SNRs ({n_blocks} blocks)", flush=True)
    t0 = time.time()
    for i, r in items.iterrows():
        try:
            wav, sr = sf.read(r["abs_path"])
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != sr_target:
                ratio = sr_target / sr
                new_len = int(len(wav) * ratio)
                idx = (np.arange(new_len) / ratio).astype(np.int64).clip(0, len(wav)-1)
                wav = wav[idx]
            if len(wav) < clip_len:
                wav = np.tile(wav, clip_len // len(wav) + 1)[:clip_len]
            else:
                wav = wav[:clip_len]
            wav = wav.astype(np.float32)

            # CLEAN once
            pb_c, fc = forward(wav)
            for k in pb_c: feats_clean[k].append(pb_c[k])
            final_clean.append(fc)

            # NOISY at each SNR — seed combines (seed, snr, clip_idx) so every clip
            # gets a distinct noise excerpt while keeping reproducibility per (seed, snr).
            for snr in snrs:
                seed_id = (seed * 7919 + int(round(snr * 1000)) + i * 31) % (2**31 - 1)
                snr_rng = np.random.RandomState(seed_id)
                noise = load_noise_clip(clip_len, snr_rng, sr=sr_target)
                noisy = mix_at_snr(wav, noise, snr)
                pb_n, fn = forward(noisy)
                for k in pb_n: feats_noisy[snr][k].append(pb_n[k])
                final_noisy[snr].append(fn)

            labels.append(r["target"])
        except Exception as e:
            print(f"  [fail {i}]: {type(e).__name__}: {e}", flush=True)
            continue
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)

    feats_clean = {i: np.stack(feats_clean[i]) for i in range(n_blocks)}
    feats_noisy = {snr: {i: np.stack(feats_noisy[snr][i]) for i in range(n_blocks)} for snr in snrs}
    final_clean = np.stack(final_clean)
    final_noisy = {snr: np.stack(final_noisy[snr]) for snr in snrs}
    labels = np.array(labels)

    for h in handles: h.remove()
    return feats_clean, feats_noisy, final_clean, final_noisy, labels, block_labels


def cosine_proto_accuracy(feat_query, feat_prototype_src, labels):
    """Prototype = per-class mean of feat_prototype_src; predict via cosine on feat_query."""
    classes = sorted(np.unique(labels))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    P = np.stack([feat_prototype_src[labels == c].mean(axis=0) for c in classes])
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-10)
    Q = feat_query / (np.linalg.norm(feat_query, axis=1, keepdims=True) + 1e-10)
    sims = Q @ P.T
    pred = np.argmax(sims, axis=1)
    label_idx = np.array([cls_to_idx[l] for l in labels])
    return float((pred == label_idx).mean())


def evaluate_methods(feats_clean, feats_noisy, final_clean, final_noisy, labels, n_blocks, block_labels, snr):
    """Returns dict { method_name: acc_noisy }."""
    out = {}
    fc_n = feats_noisy[snr]

    # M0: baseline FINAL_PROJ
    out["M0_FINAL_PROJ"] = cosine_proto_accuracy(final_noisy[snr], final_clean, labels)
    # M1: last block of last stage (= the block just before audio_projection)
    last_stage = max(int(lab[1]) for lab in block_labels)
    last_in_last_stage = max(int(lab.split("B")[1]) for lab in block_labels if int(lab[1]) == last_stage)
    g_s3b1 = block_labels.index(f"S{last_stage}B{last_in_last_stage}")
    out["M1_S3B1"] = cosine_proto_accuracy(fc_n[g_s3b1], feats_clean[g_s3b1], labels)
    # M2: second-to-last block of last stage (or fall back to S3B1 if only one)
    if last_in_last_stage > 0:
        g_s3b0 = block_labels.index(f"S{last_stage}B{last_in_last_stage - 1}")
    else:
        g_s3b0 = g_s3b1
    out["M2_S3B0"] = cosine_proto_accuracy(fc_n[g_s3b0], feats_clean[g_s3b0], labels)

    # M3: equal-weight mix of {S3B0, S3B1, FINAL_PROJ} via per-method cosine accuracy averaging.
    # Direct concat would mix dims; correct mix is in cosine-score space.
    def mix_cosine_accuracy(blocks_clean_list, blocks_noisy_list, weights):
        classes = sorted(np.unique(labels))
        label_idx = np.array([classes.index(l) for l in labels])
        # Each block: build its prototypes from clean, score noisy against them
        score = None
        for w, fc_b, fn_b in zip(weights, blocks_clean_list, blocks_noisy_list):
            P = np.stack([fc_b[labels == c].mean(axis=0) for c in classes])
            P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-10)
            Qn = fn_b / (np.linalg.norm(fn_b, axis=1, keepdims=True) + 1e-10)
            s = Qn @ P.T  # [N, C]
            score = (s * w) if score is None else (score + s * w)
        pred = np.argmax(score, axis=1)
        return float((pred == label_idx).mean())

    triple_clean = [feats_clean[g_s3b0], feats_clean[g_s3b1], final_clean]
    triple_noisy = [fc_n[g_s3b0], fc_n[g_s3b1], final_noisy[snr]]
    out["M3_equal_mix"] = mix_cosine_accuracy(triple_clean, triple_noisy, [1/3, 1/3, 1/3])

    # M4: grid search over (w0, w1, w2) on the SAME SNR (oracle upper bound, single-SNR)
    best, best_w = -1, None
    grid = np.linspace(0, 1, 11)
    for w0 in grid:
        for w1 in grid:
            w2 = 1 - w0 - w1
            if w2 < 0 or w2 > 1: continue
            a = mix_cosine_accuracy(triple_clean, triple_noisy, [w0, w1, w2])
            if a > best:
                best, best_w = a, (w0, w1, w2)
    out["M4_grid_oracle"] = best
    out["M4_grid_weights"] = best_w

    # M5/M7: NOISY-calibrated weights. Prototypes use ALL CLEAN (consistent with M0-M4).
    # Calibration noisy clips are used ONLY to compute per-layer noisy-accuracy → weights.
    rng_split = np.random.RandomState(0)
    perm = rng_split.permutation(len(labels))
    n_calib = max(40, len(labels) // 5)
    calib_idx = perm[:n_calib]
    eval_idx = perm[n_calib:]

    all_blocks_clean = [feats_clean[i] for i in range(n_blocks)] + [final_clean]
    all_blocks_noisy = [fc_n[i] for i in range(n_blocks)] + [final_noisy[snr]]

    classes_all = sorted(np.unique(labels))
    cls_to_idx = {c: i for i, c in enumerate(classes_all)}
    label_idx_all = np.array([cls_to_idx[l] for l in labels])
    label_idx_calib = label_idx_all[calib_idx]
    label_idx_eval = label_idx_all[eval_idx]

    # Per-layer prototypes from ALL CLEAN (these are reference data, like text in DAS)
    layer_protos = []
    for fc_b in all_blocks_clean:
        P = np.stack([fc_b[labels == c].mean(axis=0) for c in classes_all])
        P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-10)
        layer_protos.append(P)

    # Per-layer NOISY calibration accuracy (on the CALIB-noisy subset, ALL-clean prototypes)
    layer_acc_calib = []
    for fn_b, P in zip(all_blocks_noisy, layer_protos):
        Q = fn_b[calib_idx] / (np.linalg.norm(fn_b[calib_idx], axis=1, keepdims=True) + 1e-10)
        pred = np.argmax(Q @ P.T, axis=1)
        layer_acc_calib.append(float((pred == label_idx_calib).mean()))
    acc_arr = np.array(layer_acc_calib)

    # M5: soft layer mixture from calib noisy acc
    temperature = 0.02
    w_soft = np.exp((acc_arr - acc_arr.max()) / temperature)
    w_soft = w_soft / w_soft.sum()
    score = None
    for w, fn_b, P in zip(w_soft, all_blocks_noisy, layer_protos):
        if w < 1e-4: continue
        Q = fn_b[eval_idx] / (np.linalg.norm(fn_b[eval_idx], axis=1, keepdims=True) + 1e-10)
        s = Q @ P.T
        score = (s * w) if score is None else (score + s * w)
    pred_e = np.argmax(score, axis=1)
    out["M5_calib_mix"] = float((pred_e == label_idx_eval).mean())
    out["M5_calib_weights_top3"] = ", ".join([f"{(block_labels[i] if i < n_blocks else 'FINAL')}={w_soft[i]:.2f}"
                                                  for i in np.argsort(acc_arr)[-3:][::-1]])

    # M7: hard single-layer selection from calib
    best_layer_idx = int(np.argmax(acc_arr))
    P_best = layer_protos[best_layer_idx]
    fn_best = all_blocks_noisy[best_layer_idx]
    Q_eval = fn_best[eval_idx] / (np.linalg.norm(fn_best[eval_idx], axis=1, keepdims=True) + 1e-10)
    pred_eval_best = np.argmax(Q_eval @ P_best.T, axis=1)
    out["M7_calib_best"] = float((pred_eval_best == label_idx_eval).mean())
    out["M7_best_layer"] = block_labels[best_layer_idx] if best_layer_idx < n_blocks else "FINAL"

    # M0_eval: baseline FINAL_PROJ on the SAME eval split, with same prototypes (apples-to-apples for M5/M7)
    P_final = layer_protos[-1]
    fn_final_eval = final_noisy[snr][eval_idx]
    Q_fe = fn_final_eval / (np.linalg.norm(fn_final_eval, axis=1, keepdims=True) + 1e-10)
    out["M0_eval"] = float((np.argmax(Q_fe @ P_final.T, axis=1) == label_idx_eval).mean())

    # M6: oracle best single block on noisy
    oracle_best, oracle_g = -1, None
    for i in range(n_blocks):
        a = cosine_proto_accuracy(fc_n[i], feats_clean[i], labels)
        if a > oracle_best:
            oracle_best, oracle_g = a, i
    out["M6_oracle_layer"] = oracle_best
    out["M6_oracle_block"] = block_labels[oracle_g]

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_CLAP_ID,
                    help="CLAP HF id (e.g. laion/larger_clap_music_and_speech)")
    ap.add_argument("--dataset", default="esc50", choices=["esc50", "us8k", "gtzan"])
    ap.add_argument("--n_per_class", type=int, default=5)
    ap.add_argument("--snrs", type=float, nargs="+", default=[-5, 0, 6, 10, 20])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_csv", default=str(RESULTS_DIR / "methods_per_snr.csv"))
    args = ap.parse_args()

    import torch
    torch.backends.cudnn.enabled = False
    from transformers import AutoProcessor, ClapModel
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLAP from {args.backbone} on {device}...", flush=True)
    proc = AutoProcessor.from_pretrained(args.backbone)
    model = ClapModel.from_pretrained(args.backbone).to(device).eval()

    if args.dataset == "esc50":
        items = load_esc50_items(n_per_class=args.n_per_class, seed=args.seed)
    elif args.dataset == "us8k":
        items = load_us8k_items(n_per_class=args.n_per_class, seed=args.seed)
    else:
        raise ValueError(f"unknown dataset {args.dataset}")
    print(f"  ESC-50: {len(items)} items, {items.target.nunique()} classes", flush=True)

    feats_clean, feats_noisy, final_clean, final_noisy, labels, block_labels = \
        extract_features(model, proc, items, args.snrs, device, seed=args.seed)

    n_blocks = len(block_labels)
    rows = []
    for snr in args.snrs:
        res = evaluate_methods(feats_clean, feats_noisy, final_clean, final_noisy,
                                labels, n_blocks, block_labels, snr)
        row = dict(snr=snr, n=len(labels))
        for k in ["M0_FINAL_PROJ", "M1_S3B1", "M2_S3B0", "M3_equal_mix",
                  "M4_grid_oracle", "M5_calib_mix", "M6_oracle_layer",
                  "M7_calib_best", "M0_eval"]:
            row[k] = res[k]
        row["M4_grid_weights"] = str(res["M4_grid_weights"])
        row["M6_oracle_block"] = res["M6_oracle_block"]
        row["M7_best_layer"] = res["M7_best_layer"]
        row["M5_calib_weights_top3"] = res["M5_calib_weights_top3"]
        rows.append(row)

    df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\nWrote {args.out_csv}")
    print()
    # pretty print + mean
    cols = ["M0_eval", "M1_S3B1", "M2_S3B0", "M3_equal_mix",
            "M4_grid_oracle", "M5_calib_mix", "M6_oracle_layer", "M7_calib_best"]
    print(f"{'SNR':>6s}  " + "  ".join(f"{c[3:13]:>10s}" for c in cols))
    for _, r in df.iterrows():
        print(f"{r['snr']:6.0f}  " + "  ".join(f"{r[c]*100:9.2f}%" for c in cols))
    means = df[cols].mean()
    print(f"{'mean':>6s}  " + "  ".join(f"{means[c]*100:9.2f}%" for c in cols))
    print(f"{'Δ M0':>6s}  " + "  ".join(f"{(means[c]-means['M0_eval'])*100:+8.2f}pt" for c in cols))
    print()
    print("Oracle / calib best layer per SNR:")
    for _, r in df.iterrows():
        print(f"  SNR={r['snr']:+.0f}: M6_oracle={r['M6_oracle_block']:>5s}, M7_calib_best={r['M7_best_layer']:>6s}, M5_top3=({r['M5_calib_weights_top3']})")


if __name__ == "__main__":
    main()
