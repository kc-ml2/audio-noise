# -*- coding: utf-8 -*-
"""Paper figures (AAAI single column ~3.3in). Print-quality, CVD/grayscale-safe:
validated categorical trio (blue/aqua/yellow) + SHAPE as secondary encoding; diverging
heatmap = two hues + neutral-gray midpoint; sequential heatmap = one hue light->dark."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PR / "scripts"))
FIGS = PR / "figs"; FIGS.mkdir(parents=True, exist_ok=True)
R = PR / "results" / "nchi"

C1, C2, C3 = "#2a78d6", "#188b69", "#e69f00"     # text score / restored / unimodal
GRAY = "#565653"; LIGHT = "#cfcec9"; PALE = "#eef4fb"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "font.family": "serif", "mathtext.fontset": "stix",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})

# ---------------- Fig 0: method and threat-model overview ----------------
# This is a two-column figure: three large stages, with the causal contrast isolated in
# the middle. The goal is to explain the paper before asking the reader to parse equations.
fig, ax = plt.subplots(figsize=(6.9, 2.32))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

def box(x, y, w, h, label, fc="#f7f7f5", ec=LIGHT, color="#202020", fs=7.4, lw=0.8):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(patch)
    ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=fs,
            color=color, linespacing=1.05)
    return patch

def arrow(x0, y0, x1, y1, color=GRAY, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                 linewidth=0.85, color=color, shrinkA=1, shrinkB=1,
                                 connectionstyle=f"arc3,rad={rad}"))

def stage_title(x, number, title):
    ax.text(x, 0.94, str(number), ha="center", va="center", fontsize=7.8, color="white",
            bbox=dict(boxstyle="circle,pad=0.22", fc=GRAY, ec="none"))
    ax.text(x + 0.025, 0.94, title, ha="left", va="center", fontsize=9.0,
            fontweight="bold", color="#202020")

ax.axvline(0.355, ymin=0.07, ymax=0.96, color=LIGHT, lw=0.7)
ax.axvline(0.745, ymin=0.07, ymax=0.96, color=LIGHT, lw=0.7)
stage_title(0.018, 1, "Shared forward paths")
stage_title(0.378, 2, "Competing yardsticks")
stage_title(0.768, 3, "Same repair")

# Stage 1: only the audio branch touches the degraded deployment pipeline.
box(0.018, 0.67, 0.070, 0.11, "clean $x$", fc="#f7f7f5", fs=7.0)
box(0.018, 0.50, 0.070, 0.11, "noisy $x{+}n$", fc=PALE, ec=C1, fs=7.0)
box(0.125, 0.54, 0.105, 0.21, "deployed audio\n" + r"pipeline $g(\cdot)$", fc="#fff1d3", ec=C3, fs=7.2, lw=1.0)
box(0.267, 0.54, 0.073, 0.21, "audio\nencoder", fc="#f4f4f2", fs=7.2)
arrow(0.088, 0.725, 0.125, 0.68, color=C3)
arrow(0.088, 0.555, 0.125, 0.61, color=C1)
arrow(0.230, 0.645, 0.267, 0.645, color=GRAY)
ax.text(0.177, 0.79, "corruption affects both audio paths", ha="center", va="bottom",
        fontsize=6.5, color=C3)

box(0.018, 0.20, 0.090, 0.12, "class prompts", fc="#edf8f3", ec=C2, fs=7.0)
box(0.148, 0.20, 0.090, 0.12, "text encoder", fc="#edf8f3", ec=C2, fs=7.0)
box(0.278, 0.20, 0.062, 0.12, "text\nprototypes", fc="#edf8f3", ec=C2, fs=6.5)
arrow(0.108, 0.26, 0.148, 0.26, color=C2)
arrow(0.238, 0.26, 0.278, 0.26, color=C2)
ax.text(0.177, 0.13, r"bypasses $g(\cdot)$", ha="center", va="center", fontsize=6.5, color=C2)

# Stage 2: the paper's causal comparison. The inputs and ablations are held fixed.
box(0.385, 0.56, 0.335, 0.27, "", fc="#edf4fd", ec=C1, lw=1.0)
ax.text(0.405, 0.765, "TEXT SCORE", ha="left", va="center", fontsize=7.4,
        fontweight="bold", color=C1)
ax.text(0.405, 0.675, r"Effect of ablating $h$ on class log-probability", ha="left",
        va="center", fontsize=7.5, color="#202020")
ax.text(0.5525, 0.595, "PIPELINE-INDEPENDENT ANCHOR",
        ha="center", va="center", fontsize=6.4, color=C2, fontweight="bold")

box(0.385, 0.18, 0.335, 0.27, "", fc="#fff7e8", ec=C3, lw=1.0)
ax.text(0.405, 0.385, "UNIMODAL", ha="left", va="center", fontsize=7.4,
        fontweight="bold", color=C3)
ax.text(0.405, 0.295, r"Effect of ablating $h$ on noisy-clean cosine", ha="left",
        va="center", fontsize=7.5, color="#202020")
ax.text(0.405, 0.215, r"Clean reference also passes through $g$",
        ha="left", va="center", fontsize=6.8, color=C3)
ax.text(0.695, 0.385, "CAN DRIFT", ha="right", va="center", fontsize=6.8,
        fontweight="bold", color=C3)

# Stage 3: same operator after either ranking.
box(0.785, 0.68, 0.175, 0.12, "rank all heads", fc="#f4f4f2", fs=7.4)
box(0.785, 0.46, 0.175, 0.12, r"select top $K$", fc=PALE, ec=C1, fs=7.4)
box(0.785, 0.20, 0.175, 0.15, "project out learned\nclean-to-noisy drift", fc="#edf4fd", ec=C1, fs=7.2)
arrow(0.8725, 0.68, 0.8725, 0.58, color=C1)
arrow(0.8725, 0.46, 0.8725, 0.35, color=C1)
ax.text(0.8725, 0.12, "repaired embedding", ha="center", va="center", fontsize=7.0,
        color=C1, fontweight="bold")
arrow(0.8725, 0.20, 0.8725, 0.145, color=C1)
ax.text(0.8725, 0.88, "used after either ranking", ha="center", va="center",
        fontsize=6.6, color=GRAY)
fig.tight_layout(pad=0.18)
fig.savefig(FIGS / "fig0_method.pdf"); plt.close(fig)
print("fig0 done")

# ---------------- Fig 1: paired-difference forest (multi-dataset) ----------------
# One panel: the direct text-score-vs-unimodal test across the full grid, grouped as in
# Table tab:paired. Numbers from fullds_report.json (verified by independent recompute).
import json
report_path = PR / "results" / "aaai27" / "primary_bundle" / "fullds_report.json"
if not report_path.exists():
    raise FileNotFoundError(
        f"Missing {report_path}; regenerate it with scripts/nchi_fullds_report.py before plotting")
with report_path.open() as f:
    rep = json.load(f)
AGG = rep["aggregates"]


def wider_interval(aggregate):
    """Apply the manuscript's wider-interval rule to cross-dataset headlines."""
    candidates = [(aggregate["lo"], aggregate["hi"])]
    if "ds_cluster_lo" in aggregate and "ds_cluster_hi" in aggregate:
        candidates.append((aggregate["ds_cluster_lo"], aggregate["ds_cluster_hi"]))
    return max(candidates, key=lambda interval: interval[1] - interval[0])


ROWS = [  # (label, agg key, bold)
    ("US8K",   "us8k: GLAP corruption",  False), ("FSD50K", "fsd50k: GLAP corruption", False),
    ("GTZAN",  "gtzan: GLAP corruption", False), ("TAU",    "tau: GLAP corruption",    False),
    ("NSynth", "nsynth: GLAP corruption", False), ("RAVDESS", "ravdess: GLAP corruption", False),
    (None, None, None),
    ("GLAP corr. pooled (18)", "ALL GLAP-corruption (6 datasets)", True),
    ("GLAP all (30)",    "GLAP all 30 cells",  True),
    ("CLAP-MS all (30)", "HTSAT all 30 cells", True),
    ("CLAP-G all (30)",  "HTSAT-G all cells",  True),
    ("MS-CLAP all (15)", "MS-CLAP all cells",  True),
    ("All cells (105)",  "ALL cells (4 backbones)", True),
]
fig, ax = plt.subplots(figsize=(3.35, 2.72))
yt, yl = [], []
y = 0
for lab, key, bold in ROWS[::-1]:
    if lab is None:
        y += 0.55; continue
    a = AGG[key]
    lo, hi = wider_interval(a)
    col = C1 if lo > 0 else (C3 if hi < 0 else GRAY)
    ax.plot([lo, hi], [y, y], color=col, lw=1.45, solid_capstyle="round", zorder=2)
    ax.plot([a["paired"]], [y], marker=("D" if bold else "o"), ms=(3.5 if bold else 3.7),
            mfc=(col if bold else "white"),
            mec=col, mew=0.9, zorder=3, ls="none")
    yt.append(y); yl.append(lab)
    y += 1.0
ax.axvline(0, color=LIGHT, lw=0.8, zorder=1)
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.0)
# Visually separate the six per-benchmark estimates from the pooled comparisons.
ax.axhspan(-0.45, 5.45, color=PALE, zorder=0)
ax.axhline(5.72, color=LIGHT, lw=0.55, zorder=0)
for tick, lab in zip(ax.get_yticklabels(), yl):
    if "all" in lab.lower() or "pooled" in lab.lower():
        tick.set_fontweight("semibold")
ax.set_xlim(-1.25, 4.05)
ax.text(0.00, 1.012, r"unimodal better  $\leftarrow$", transform=ax.transAxes,
        fontsize=6.0, color=GRAY, ha="left", va="bottom")
ax.text(1.00, 1.012, r"$\rightarrow$  text score better", transform=ax.transAxes,
        fontsize=6.0, color=C1, ha="right", va="bottom")
ax.set_xlabel(r"text score $-$ unimodal (accuracy pts)")
fig.tight_layout(pad=0.35)
fig.savefig(FIGS / "fig1_asymmetry.pdf"); plt.close(fig)
print("fig1 done")

# ---------------- Fig 5: competence gating ----------------
# Per-dataset GLAP-corruption paired D vs the backbone's zero-shot competence (base/chance),
# from fullds_report.json. The advantage is gated by task competence: large where target scores
# carry signal, ~zero where the backbone is near chance.
CHANCE = {"us8k": 10, "gtzan": 10, "tau": 10, "nsynth": 10, "ravdess": 12.5, "fsd50k": 2.5}
DSL = {"us8k": "US8K", "gtzan": "GTZAN", "tau": "TAU", "fsd50k": "FSD50K",
       "nsynth": "NSynth", "ravdess": "RAVDESS"}
fig, ax = plt.subplots(figsize=(3.35, 1.86))
for ds, ch in CHANCE.items():
    try:
        a = AGG[f"{ds}: GLAP corruption"]
    except KeyError:
        continue
    bases = [rep["per_cell"][f"glap|{pc}|{ds}"]["base"]
             for pc in ["mulaw", "lowpass4k", "alias8k"]]
    x = (sum(bases) / 3) / ch
    significant = a["lo"] > 0 or a["hi"] < 0
    col = C1 if a["lo"] > 0 else (C3 if a["hi"] < 0 else GRAY)
    ax.plot([x, x], [a["lo"], a["hi"]], color=col, lw=1.25, zorder=2)
    ax.plot([x], [a["paired"]], marker="o", ms=3.8, mfc=(col if significant else "white"),
            mec=col, mew=1.0, zorder=3, ls="none")
    label_xy = {"US8K": (6.55, 2.37), "GTZAN": (4.75, 3.20), "FSD50K": (13.4, 2.15),
                "TAU": (2.88, -0.78), "NSynth": (1.72, 0.82), "RAVDESS": (1.55, -0.88)}[DSL[ds]]
    ha = "right" if DSL[ds] == "FSD50K" else "left"
    ax.annotate(DSL[ds], (x, a["paired"]), xytext=label_xy, textcoords="data",
                fontsize=6.7, color=GRAY, ha=ha, va="center",
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.92),
                arrowprops=dict(arrowstyle="-", color=LIGHT, lw=0.45, shrinkA=1, shrinkB=2))
ax.axhline(0, color=LIGHT, lw=0.8, zorder=1)
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(["1x", "2x", "4x", "8x", "16x"])
ax.set_xlim(1.0, 18.0); ax.set_ylim(-1.18, 3.62)
ax.set_xlabel(r"zero-shot competence (accuracy $\div$ chance)")
ax.set_ylabel(r"text score $-$ unimodal (pts)")
fig.tight_layout(pad=0.35)
fig.savefig(FIGS / "fig5_gating.pdf"); plt.close(fig)
print("fig5 done")

# ---------------- Fig 2: mechanism (reference corruption) ----------------
# All three registered, exactly paired rerouting outcomes are read from the frozen report.
trusted_report_path = (
    PR / "results" / "aaai27" / "trusted_reference" / "trusted_reference_report.json"
)
if not trusted_report_path.exists():
    raise FileNotFoundError(
        f"Missing {trusted_report_path}; regenerate it with "
        "scripts/nchi_remaining_reports.py trusted before plotting"
    )
with trusted_report_path.open() as f:
    trusted_report = json.load(f)
trusted_labels = {
    "mulaw|us8k": r"$\mu$-law / US8K",
    "alias8k|us8k": "aliasing / US8K",
    "mulaw|fsd50k": r"$\mu$-law / FSD50K",
}
bars = []
for key in ("mulaw|us8k", "alias8k|us8k", "mulaw|fsd50k"):
    outcome = trusted_report["cells"][key]["repair_accuracy_points"]
    bars.append((
        trusted_labels[key],
        outcome["trusted_minus_corrupted"],
        (outcome["ci_lower"], outcome["ci_upper"]),
    ))
fig, ax = plt.subplots(figsize=(3.35, 1.90))
ys = np.arange(len(bars))[::-1]
for y_, (lab, v, ci_) in zip(ys, bars):
    col = C2 if ci_[0] > 0 else (C3 if ci_[1] < 0 else GRAY)
    ax.plot(ci_, [y_, y_], color=col, lw=1.7, solid_capstyle="round", zorder=2)
    ax.plot(v, y_, marker="o", ms=4.2, mfc=(col if col != GRAY else "white"),
            mec=col, mew=0.75, zorder=3)
    ax.text(ci_[1] + 0.07, y_, f"{v:+.2f}", va="center", fontsize=6.3, color=col)
ax.axvline(0, color=LIGHT, lw=0.7, zorder=1)
ax.set_yticks(ys); ax.set_yticklabels([b[0] for b in bars], fontsize=6.7)
ax.set_xlim(-2.55, 1.25); ax.set_ylim(-0.55, 2.55)
ax.set_xlabel(r"trusted $-$ corrupted ref. (accuracy pts; 95% CI)")
fig.tight_layout(pad=0.35)
fig.savefig(FIGS / "fig2_mechanism.pdf"); plt.close(fig)
print("fig2 done")

# ---------------- Supplement: all-cell heatmap ----------------
# Frozen paired differences for every evaluated backbone x pipeline x dataset cell.
# Hatching marks nominally nonsignificant per-cell intervals; missing MS-CLAP cells stay blank.
ARCHS = [
    ("glap", "GLAP"),
    ("mas", "CLAP-MS"),
    ("gen", "CLAP-G"),
    ("msc", "MS-CLAP"),
]
PIPELINES = [
    ("none", "clean"),
    ("mulaw", r"$\mu$-law"),
    ("lowpass4k", "band-limit"),
    ("clip", "clip"),
    ("alias8k", "aliasing"),
]
DATASETS = [
    ("us8k", "US8K"),
    ("fsd50k", "FSD50K"),
    ("gtzan", "GTZAN"),
    ("tau", "TAU"),
    ("nsynth", "NSynth"),
    ("ravdess", "RAVDESS"),
]
heat_cmap = LinearSegmentedColormap.from_list("paired", ["#c84e44", "#f3f1ed", C1])
heat_cmap.set_bad("#deddd8")
heat_norm = TwoSlopeNorm(vmin=-2.25, vcenter=0.0, vmax=4.25)
fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.10), sharex=True, sharey=True)
for ax_, (arch, arch_label) in zip(axes.flat, ARCHS):
    values = np.full((len(PIPELINES), len(DATASETS)), np.nan)
    significant = np.zeros_like(values, dtype=bool)
    for i, (pipeline, _) in enumerate(PIPELINES):
        for j, (dataset, _) in enumerate(DATASETS):
            cell = rep["per_cell"].get(f"{arch}|{pipeline}|{dataset}")
            if cell is None:
                continue
            values[i, j] = cell["paired"]
            significant[i, j] = cell["lo"] > 0 or cell["hi"] < 0
    ax_.imshow(np.ma.masked_invalid(values), cmap=heat_cmap, norm=heat_norm, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        if np.isnan(value):
            ax_.text(j, i, "--", ha="center", va="center", fontsize=6.2, color=GRAY)
            continue
        if not significant[i, j]:
            ax_.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                        hatch="//", edgecolor="#aaa69e", linewidth=0.0))
        ax_.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=6.0,
                 color=("white" if value < -1.25 or value > 2.5 else "#171717"))
    ax_.set_title(arch_label, fontsize=8.0, fontweight="semibold", pad=3)
    ax_.set_xticks(range(len(DATASETS)))
    ax_.set_xticklabels([label for _, label in DATASETS], fontsize=6.2)
    ax_.set_yticks(range(len(PIPELINES)))
    ax_.set_yticklabels([label for _, label in PIPELINES], fontsize=6.4)
    ax_.tick_params(length=0)
    for spine in ax_.spines.values():
        spine.set_visible(False)
for ax_ in axes[1]:
    ax_.tick_params(axis="x", labelbottom=True)
for ax_ in axes[:, 0]:
    ax_.tick_params(axis="y", labelleft=True)
for ax_ in axes[:, 1]:
    ax_.tick_params(axis="y", labelleft=True)
fig.text(0.5, 0.015, r"text score $-$ unimodal (accuracy pts)", ha="center", fontsize=7.0)
fig.tight_layout(rect=(0, 0.04, 1, 1), pad=0.65)
fig.savefig(FIGS / "figS_percell_heatmap.pdf"); plt.close(fig)
print("supplement heatmap done")

# ---------------- Fig 3: observational invisibility (rho vs causal ranking) ----------------
rho_report_path = PR / "results" / "aaai27" / "diagnostics" / "figure3_correlation_report.json"
if not rho_report_path.exists():
    raise FileNotFoundError(
        f"Figure 3 requires the frozen correlation report: {rho_report_path}"
    )
rho_report = json.loads(rho_report_path.read_text())
BACKBONES = rho_report["backbones"]
RHO = {row["label"]: row["rho"] for row in rho_report["signals"]}
if len(BACKBONES) != 3 or any(len(values) != len(BACKBONES) for values in RHO.values()):
    raise ValueError(f"invalid Figure 3 correlation report shape: {rho_report_path}")
rho_mat = np.asarray(list(RHO.values()))
rho_cmap = LinearSegmentedColormap.from_list("rho", [C3, "#f4f3f0", C1])
fig, ax = plt.subplots(figsize=(3.35, 2.02))
norm = TwoSlopeNorm(vmin=-0.20, vcenter=0.0, vmax=0.75)
ax.imshow(rho_mat, cmap=rho_cmap, norm=norm, aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels(BACKBONES)
ax.set_yticks(range(5)); ax.set_yticklabels(list(RHO.keys()), fontsize=6.7)
for (i, j), v in np.ndenumerate(rho_mat):
    ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.2,
            color=("white" if v > 0.45 else "#171717"))
ax.axhline(0.5, color="white", lw=1.3)
ax.add_patch(plt.Rectangle((-0.49, -0.49), 2.98, 0.98, fill=False, ec=C1, lw=1.0))
ax.set_title("(a) Observational invisibility", fontsize=7.5, fontweight="bold", pad=5)
ax.tick_params(length=0)
for s_ in ax.spines.values(): s_.set_visible(False)
fig.tight_layout(pad=0.35)
fig.savefig(FIGS / "fig3_invisibility.pdf"); plt.close(fig)
print("fig3 done")

# ---------------- Fig 4: corruption specificity (two heatmaps) ----------------
import pandas as pd
order = ["gaussian", "demand", "babble", "reverb"]
jaccard_path = R / "corrspec_jaccard_music_and_speech.csv"
transfer_path = R / "corrspec_music_and_speech_us8k.csv"
missing = [str(path) for path in (jaccard_path, transfer_path) if not path.exists()]
if missing:
    raise FileNotFoundError(
        "Figure 4 requires frozen corruption-specificity CSVs; missing: "
        + ", ".join(missing)
    )
jac = pd.read_csv(jaccard_path, index_col=0)
cs = pd.read_csv(transfer_path)
mat = cs.pivot_table(index="cal", columns="test", values="delta").loc[order, order]
seq = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", C1])
div = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", C1])

fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.02))
for ax_, M, cmap, norm, title, fmt in [
        (axes[0], jac.loc[order, order].values, seq, None, "Head overlap", "{:.2f}"),
        (axes[1], mat.values, div, TwoSlopeNorm(vmin=-1.5, vcenter=0.0, vmax=5.2),
         r"Repair transfer", "{:+.1f}")]:
    im = ax_.imshow(M, cmap=cmap, norm=norm, vmin=(0 if norm is None else None),
                    vmax=(1 if norm is None else None), aspect="auto")
    ax_.set_xticks(range(4)); ax_.set_yticks(range(4))
    labs = ["white", "env.", "babble", "reverb"]
    x_labs = ["white\nnoise", "env.\nnoise", "babble", "reverb"]
    ax_.set_xticklabels(x_labs, rotation=0, ha="center", fontsize=5.9, linespacing=0.9)
    ax_.set_yticklabels(labs if ax_ is axes[0] else [""] * 4, fontsize=6.2)
    ax_.set_title(title, fontsize=7.2, fontweight="semibold")
    for (i, j), v in np.ndenumerate(M):
        vmax = np.abs(M).max()
        dark = (abs(v) > 0.55 * vmax) if norm else (v > 0.55 * vmax)
        ax_.text(j, i, fmt.format(v), ha="center", va="center", fontsize=5.8,
                 color=("white" if dark else "#0b0b0b"))
    for s_ in ax_.spines.values(): s_.set_visible(False)
    if norm is not None:
        for d in range(4):
            ax_.add_patch(plt.Rectangle((d-0.5, d-0.5), 1, 1, fill=False, ec="#0b0b0b", lw=1.0))
axes[0].set_ylabel("calibrate on", fontsize=6.6)
axes[1].set_xlabel("")
fig.text(0.5, 0.015, "test on", ha="center", fontsize=6.6)
fig.suptitle("(b) Corruption specificity", fontsize=7.5, fontweight="bold", y=0.99)
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
fig.savefig(FIGS / "fig4_specificity.pdf"); plt.close(fig)
print("fig4 done")
print("ALL FIGS ->", FIGS)
