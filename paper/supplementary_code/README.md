# Supplementary Code: "The Corrupted Yardstick"

This bundle contains curated experiment and reporting code for the paper:

> **The Corrupted Yardstick: Clean References Can Mislead Head Attribution
> under Audio-Pipeline Corruption**

It is a curated source subset of the project's AAAI-2027 code: the
`scripts/nchi_*.py` family, their shared libraries, and the Granite
replication. Unrelated research code from the same monorepo is intentionally
omitted. Datasets, pretrained weights, and some model repositories must be
obtained separately, as described below.

This code bundle is released under the MIT license; see `LICENSE`.

The paper's frozen 105-cell result bundle, the seeded three-seed GLAP
battery, the trusted-reference replications, the per-method supplementary
table, the audio-LLM ASR cells, the Granite replication, and the directional
CLIP vision study are all reproducible from the scripts in this folder.

---

## 1. Layout

```
paper/supplementary_code/
  README.md                this file
  LICENSE                  MIT
  CITATION.cff             machine-readable citation
  result_manifest.json     claims-to-scripts and artifact map
  requirements.txt         core Python dependencies
  Makefile                 smoke / figures / clean targets
  metadata/                frozen actor-disjoint RAVDESS prompt choices
  scripts/                 entry-point and shared-library scripts (nchi_*)
  experiments/             Granite 4.0 1B-Speech ASR replication
```

Run the commands below from `paper/supplementary_code/`. The scripts derive
`PROJECT_ROOT` from their own location, but relative command-line output paths
are resolved from the current working directory.

The scripts expect the following sibling directories to exist. Output
directories are created when a script writes to them:

```
paper/supplementary_code/
  data/                    audio datasets and noise corpora (you provide)
  results/nchi/            per-cell artefacts, ranking CSVs
  results/aaai27/          seed battery, trusted reference, ravdess_eval
  results/granite_phase1/  Granite replication outputs
  results/dalp/            baselines reference outputs
```

---

## 2. Python environment

Python 3.10 or newer is required. Install the dependencies used by the paper:

```bash
pip install -r requirements.txt
```

(The file is the source of truth for the core environment.)

Install extras only for the experiments you run: `pip install Pillow torchvision`
for CLIP vision, `pip install msclap` for the MS-CLAP sub-grid, `pip install
bitsandbytes` for quantized audio-LLM runs, and `pip install denoiser nara-wpe`
for the speech-enhancement front-end baselines.
GLAP (`glap_model`) and M2D (`portable_m2d`) are imported lazily and require
the official model repositories on `PYTHONPATH`; the remaining cells run
without them.

GPU: every script in this bundle was developed on a single CUDA device
(typical VRAM usage: 8 GB for CLAP-class, 11-15 GB for Whisper-family and
Granite 1B with NF4 quantization). Set `CUDA_VISIBLE_DEVICES=<i>` to pick the
card; the scripts also honour `OMP_NUM_THREADS` and will not oversubscribe
the CPU.

Model weights: the backbones (`laion/larger_clap_music_and_speech`,
`laion/larger_clap_general`, `microsoft/msclap`, `mispeech/GLAP`,
`Qwen/Qwen2-Audio-7B-Instruct`, `mistralai/Voxtral-Mini-3B-2507`,
`ibm-granite/granite-4.0-1b-speech`, `openai/clip-vit-large-patch14`) are
loaded by their respective model libraries. Depending on the backbone, the
first run may download weights from a model hub. Pre-cache the weights when
running offline; GLAP and M2D additionally need the official repositories on
`PYTHONPATH` as described above.

---

## 3. Datasets, noise corpora, and pretrained weights

Every loader in `scripts/dalp_methods.py` resolves `<PROJECT_ROOT>/data/<name>`
against a fixed sub-path. The paper used the following layout; only the items
relevant to the cells you intend to reproduce are needed.

| Path                                                          | Source                                       | Required by |
|---------------------------------------------------------------|----------------------------------------------|-------------|
| `data/ESC-50-master/audio/`, `data/ESC-50-master/meta/esc50.csv` | https://github.com/karolpiczak/ESC-50    | all cells (calibration set) |
| `data/UrbanSound8K/audio/fold{1..10}/`, `data/UrbanSound8K/metadata/UrbanSound8K.csv` | https://urbansounddataset.weebly.com/urbansound8k.html | US8K cells |
| `data/FSD50K.eval_audio/`, `data/FSD50K.ground_truth/`         | https://zenodo.org/records/4060432            | FSD50K cells |
| `data/GTZAN/data/genres/`                                      | https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification | GTZAN cells |
| `data/RAVDESS/Actor_*/`                                        | https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio | RAVDESS cells |
| `data/nsynth/nsynth-test/`                                     | https://magenta.tensorflow.org/dataset/nsynth | NSynth cells |
| `data/tau_mobile_extracted/`                                   | https://zenodo.org/records/3672391            | TAU cells |
| `data/Demand/`                                                 | https://zenodo.org/records/1227121            | all environmental-noise cells |
| `data/musan/` (or `~/.cache/kagglehub/datasets/nhattruongdev/musan-noise/`) | https://www.openslr.org/17/ or kagglehub | heterogeneous-noise cells |
| `data/librispeech/LibriSpeech/test-clean/`                     | https://www.openslr.org/12/                   | ASR cells, Granite replication |
| `data/rirs/RIRS_NOISES/real_rirs_isotropic_noises/`            | https://www.kaggle.com/datasets/davutcan/rirs-noises | real-reverb cells |
| `data/cifar100/`, `data/pets/`, `data/imagenetv2/...`           | torchvision + ImageNetV2 mirror               | CLIP vision cells |
| `data/m2d/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth` | https://github.com/kyutai/m2d-clap          | M2D-CLAP cells |

Note: RAVDESS is used with an **actor-disjoint** protocol — actors 1–6 are
prompt development only, actors 7–24 are evaluation. Don't shuffle clips
between actors or re-number the directories.

---

## 4. What each script produces

The bundled `result_manifest.json` maps each headline
number to a single script. Re-stating that mapping:

| Paper claim                              | Script                              | How it produces the artefact |
|------------------------------------------|-------------------------------------|------------------------------|
| 105-cell paired Δ (Table 1, Fig 1)       | `scripts/nchi_attrbattery.py` (per cell) → `scripts/nchi_fullds_report.py` (aggregate) | per-cell `.npz` of per-clip correctness; aggregate JSON of bootstrap CIs |
| Actor-disjoint RAVDESS cells             | `scripts/run_aaai27_ravdess_eval.py` (launcher) → `scripts/nchi_attrbattery.py` (per arch × pipeline) | identical `.npz` + `.metadata.json` per cell |
| Three-seed GLAP battery (+2.93 [+2.59, +3.24]) | `scripts/run_aaai27_glap_remaining.py` (orchestrator) → `scripts/nchi_attrbattery.py` (eval) → `scripts/nchi_remaining_reports.py seed` (aggregate) | per-seed per-cell `.npz`; aggregate JSON with seed-then-clip bootstrap |
| Trusted-reference rerouting (+0.61 / −1.69 / +0.18) | `scripts/run_aaai27_glap_remaining.py` (trusted arms) → `scripts/nchi_remaining_reports.py trusted` | paired `.npz` + `.metadata.json` per cell; aggregate JSON |
| Per-method supplementary table           | `scripts/nchi_fullds_report.py` (safer-default summary block) | reuse the per-cell `.npz` produced for Table 1 |
| CLIP vision (Table 3)                    | `scripts/nchi_clip.py`             | per-testbed per-pipeline CSV |
| Voxtral & Qwen2-Audio ASR (Table 4)      | `scripts/nchi_audiollm.py --mode asr` | per-utterance `.npz` + summary CSV |
| Granite 4.0 1B-Speech ASR (Table 4)      | `experiments/granite_phase1.py --mode full` | `results/granite_phase1/results_full.json` |
| Observational invisibility (Fig 3)        | `scripts/nchi_attrbattery.py --signals xmodal-margin,unimodal-cons,drift-norm,neg-cos,ov-weight,mags-auroc,random` (Spearman block) | reuse existing per-cell `.npz`; the script already prints `rho=` |
| Corruption specificity (Fig 4)           | `scripts/nchi_attrbattery.py` once per `--pipeline_corrupt` + per-corpus ranking | per-corruption per-cell `.npz`; per-corruption Jaccard computed externally |
| Baselines (DAS / prompt ensembling / spectral / speech enhancer) | `scripts/nchi_baselines.py` | per-dataset CSV in `results/nchi/` |
| Transductive composition                 | `scripts/nchi_transclip.py`         | per-subset CSV in `results/nchi/` |
| Learned gate                             | `scripts/nchi_learngate.py`         | per-seed CSV in `results/nchi/` |

The above is the canonical production pipeline. The remaining `nchi_*.py`
files in `scripts/` are exploratory ablations referenced in the paper's
limitations; they are runnable but not required to reproduce any headline
number.

---

## 5. End-to-end reproduction recipe

These commands reproduce every quantitative claim of the paper **assuming you
have GPUs available and the data corpora in §3 staged**. They are written in
the same dependency order the paper itself used.

### 5.1  Primary 90-cell CLAP grid (Table 1, Fig 1, Fig 2)

For each backbone × pipeline × dataset cell you want to reproduce, run the
attribution battery:

```bash
cd paper/supplementary_code

# Example: GLAP, μ-law pipeline, US8K (a single cell of the 90-cell grid)
python scripts/nchi_attrbattery.py \
    --arch glap --backbone mispeech/GLAP \
    --tag glap --dataset us8k --n_per_class 100000 \
    --pipeline_corrupt mulaw \
    --signals xmodal-margin,unimodal-cons,random \
    --top_ks 10 20 40 --snrs 0 6 10 \
    --cal_clips 500 --rank_r 2 \
    --batch_size 256 --seed 0 \
    --out_csv          results/nchi/attrbattery_glap_mulaw_us8k.csv \
    --per_clip_npz     results/nchi/fullds_glap_mulaw_us8k.npz \
    --metadata_json    results/nchi/attrbattery_glap_mulaw_us8k.metadata.json
```

Backbones (re-run with the matching `--arch`/`--backbone`):

- `glap` / `mispeech/GLAP`            (Dasheng + SONAR; 12 L × 12 H = 144 heads)
- `laion` / `laion/larger_clap_music_and_speech` (CLAP-MS; HTSAT, 8 L × 12 H = 96 heads for the fused variant)
- `laion` / `laion/larger_clap_general`           (CLAP-G; same geometry)
- `msclap` / `microsoft/msclap`       (HTSAT-tiny, slow per-clip embed; 3-benchmark sub-grid only)

Pipelines (`--pipeline_corrupt`): `none`, `mulaw`, `lowpass4k`, `clip`, `alias8k`.

Datasets (`--dataset`): `us8k`, `fsd50k`, `gtzan`, `tau`, `nsynth`, `ravdess`.

After all 105 cells exist as `results/nchi/fullds_<arch>_<pipe>_<dataset>.npz`,
the actor-disjoint RAVDESS cells, and (optionally) `results/aaai27/primary_bundle/`:

```bash
# Aggregate Table 1 / Figure 1
python scripts/nchi_fullds_report.py \
    --glob "results/nchi/fullds_*.npz" \
    --K 20 --snr_max 10.0 --n_boot 5000 --seed 0 \
    --ravdess_n 1080 \
    --out_json results/nchi/fullds_report.json

# Build the immutable primary bundle (actor-disjoint RAVDESS + integrity hashes)
python scripts/build_aaai27_result_bundle.py \
    --out results/aaai27/primary_bundle --replace
```

### 5.2  Actor-disjoint RAVDESS

```bash
python scripts/run_aaai27_ravdess_eval.py \
    --python $(which python) --arch glap --pipeline mulaw --gpu 0
```

(Run for each arch ∈ {glap, mas, gen, msc} × pipeline ∈ {none, mulaw,
lowpass4k, clip, alias8k}.) The bundled `metadata/ravdess_prompt_dev_*.json`
files preserve the prompt choices made on actors 1–6. The launcher verifies
`n_test == 1080` and the test-actor set is exactly `[7..24]` after every run.

### 5.3  Three-seed GLAP battery (+2.93 [+2.59, +3.24])

```bash
cd paper/supplementary_code

# per-seed: probe rankings + evaluate on the 9 registered cells
for s in 0 1 2; do
    for pipe in mulaw lowpass4k alias8k; do
        python scripts/run_aaai27_glap_remaining.py probe \
            --seed $s --pipeline $pipe --signal text --gpu 0
        python scripts/run_aaai27_glap_remaining.py probe \
            --seed $s --pipeline $pipe --signal unimodal --gpu 0
    done
    for pipe in mulaw lowpass4k alias8k; do
        for ds in us8k fsd50k gtzan; do
            python scripts/run_aaai27_glap_remaining.py evaluate \
                --seed $s --pipeline $pipe --dataset $ds --gpu 0
        done
    done
done

# Aggregate across seeds
python scripts/nchi_remaining_reports.py seed
# -> results/aaai27/seed_battery/seed_battery_report.json
```

### 5.4  Trusted-reference rerouting (Fig 2)

```bash
cd paper/supplementary_code

for pipe in mulaw alias8k; do
    python scripts/run_aaai27_glap_remaining.py trusted-probe \
        --pipeline $pipe --gpu 0
done
for pipe in mulaw alias8k; do
    for ds in us8k fsd50k gtzan; do
        python scripts/run_aaai27_glap_remaining.py trusted-evaluate \
            --pipeline $pipe --dataset $ds --arm corrupted --gpu 0
        python scripts/run_aaai27_glap_remaining.py trusted-evaluate \
            --pipeline $pipe --dataset $ds --arm trusted   --gpu 0
    done
done

python scripts/nchi_remaining_reports.py trusted
# -> results/aaai27/trusted_reference/trusted_reference_report.json
```

### 5.5  Audio-LLM ASR (Table 4, Whisper family)

```bash
cd paper/supplementary_code

# Voxtral (Mistral)
python scripts/nchi_audiollm.py --arch voxtral --mode asr \
    --asr_cal_n 100 --asr_test_n 500 --asr_fine_layers 3 \
    --pipeline_corrupt mulaw --asr_snr 0.0 --asr_noise babble \
    --top_ks 16 --gpu 0

# Qwen2-Audio
python scripts/nchi_audiollm.py --arch qwen2audio --mode asr \
    --asr_cal_n 100 --asr_test_n 500 --asr_fine_layers 3 \
    --pipeline_corrupt mulaw --asr_snr 0.0 --asr_noise babble \
    --top_ks 16 --gpu 0
```

### 5.6  Granite 4.0 1B-Speech ASR (Table 4)

```bash
cd paper/supplementary_code

# Smoke test (validates hook on the loaded Granite encoder; no paper result)
python experiments/granite_phase1.py --mode smoke

# Full paper cell: 100 calibration + 500 test utterances
python experiments/granite_phase1.py --mode full

# Engineering gate (all 128 encoder heads ablated on 100 utterances)
python experiments/granite_phase1.py --mode broad_check --test-n 100
```

### 5.7  CLIP vision (Table 3)

```bash
cd paper/supplementary_code

python scripts/nchi_clip.py --backbone openai/clip-vit-large-patch14 \
    --testbed imagenetv2 --pipeline jpeg-q10 --gpu 0
python scripts/nchi_clip.py --backbone openai/clip-vit-large-patch14 \
    --testbed imagenetv2 --pipeline blur     --gpu 0
python scripts/nchi_clip.py --backbone openai/clip-vit-large-patch14 \
    --testbed imagenetv2 --pipeline resize   --gpu 0
# (repeat for --testbed pets / cifar100)
```

### 5.8  Baselines (Table in supplement)

```bash
cd paper/supplementary_code

python scripts/nchi_baselines.py \
    --dataset us8k --backbone laion/larger_clap_music_and_speech \
    --cal_n_per_class 5 --n_per_class 100000 --snrs 0 6 10 \
    --pipeline_corrupt mulaw --gpu 0
```

---

## 6. Quick sanity check (no GPU, no datasets)

```bash
cd paper/supplementary_code
make smoke
```

This compiles every Python file and imports the lightweight reporting
modules (`nchi_scores`, `nchi_fullds_report`, `nchi_seed_report`,
`nchi_remaining_reports`). It needs only `numpy`, `pandas`, and `scipy`.

A heavier import check, useful after installing the full environment:

```bash
python -c "import scripts.nchi_attrbattery as m; print('attrbattery ok')"
python -c "import scripts.nchi_audiollm as m; print('audiollm ok')"
python -c "import experiments.granite_phase1 as m; print('granite ok')"
```

`nchi_audiollm` and `granite_phase1` import `transformers` sub-modules on
load, so they need the full environment from §2.

---

## 7. Practical caveats

- **Pairing integrity.** Several scripts call `--metadata_json` and write a
  per-run JSON with seeds, clip IDs, prompt templates, SNR set, and pipeline.
  `nchi_remaining_reports.py trusted` re-loads both `.npz` and
  `.metadata.json` for every paired comparison and refuses to subtract if
  any of these fields disagree. If you regenerate a single arm, regenerate
  the paired arm too.
- **Calibration clip IDs.** `nchi_attrbattery.py` accepts
  `--save_cal_clip_ids` / `--cal_clip_ids` to fix the 250 ESC-50 filenames
  used for drift fitting. The orchestrators use this for reproducibility; if
  you drop the flag, the calibration sample drifts with `--seed`.
- **RAVDESS protocol.** Prompt development must remain on actors 1–6.
  Evaluation must remain on actors 7–24. The `--metadata_json` of each cell
  encodes `test_actors`; `run_aaai27_ravdess_eval.py` verifies
  `n_test == 1080` and `test_actors == [7..24]` after every run.
- **Demanding environment.** CLAP/GLAP at full dataset scale over the full
  five-pipeline × six-dataset grid is the dominant cost of the paper
  (≈80-120 GPU-hours on a single A100). The primary bundle was frozen over
  several days; you can validate the pipeline end-to-end on a single cell
  before scaling out.
- **Sanity gates.** Every evaluation cell runs a base-no-repair pass on the
  full test split before any intervention; if the base accuracy is wildly
  off the published backbone number the run is invalid. The MS-CLAP cells
  intentionally cover only GTZAN / NSynth / RAVDESS (15 cells) because the
  HTSAT-tiny per-clip embed path is slow.

---

## 8. Where the figures live

The numerical outputs (`*.npz`, `*.csv`, `*.json`) under `results/` are the
source of truth. The LaTeX figures (`fig0_method.pdf`, `fig1_asymmetry.pdf`,
…) are regenerated from the frozen JSON/CSV artifacts by
`scripts/make_paper_figs.py`:

```bash
cd paper/supplementary_code
python scripts/make_paper_figs.py
# writes figs/*.pdf inside this release bundle
```

The script expects the frozen `results/nchi/` and `results/aaai27/` artifacts;
those are not shipped here because of size. The website's data builder
(`web/scripts/build_data.py` in the development repository) is a separate,
small static-site step and is not needed to reproduce the paper.


---

## 9. License and contact

Released under the MIT license (see `LICENSE`). Questions about the code or
the paper: Tu Vo <tuvv@kc-ml2.com>, KC Machine Learning Lab.
