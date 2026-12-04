"""Shared diagnostic scores for NCHI experiments.

Classification uses a genuine top-1 decision margin.  The historical score is
retained under an explicit name so old artifacts can be audited rather than
silently relabeled.
"""
from __future__ import annotations

import numpy as np


SCORE_KINDS = ("top1_margin", "true_class_logprob")


def classification_scores(similarities, targets, tau=0.05, kind="top1_margin"):
    """Return one score per row of class similarities.

    Args:
        similarities: ``[N, C]`` cosine similarities or ``[C]`` for one item.
        targets: integer target(s), one per row.
        tau: positive temperature applied to all class scores.
        kind: ``top1_margin`` computes target minus strongest non-target;
            ``true_class_logprob`` reproduces the historical all-class
            log-softmax score.
    """
    if kind not in SCORE_KINDS:
        raise ValueError(f"unknown score kind {kind!r}; expected one of {SCORE_KINDS}")
    if tau <= 0:
        raise ValueError("tau must be positive")

    sims = np.asarray(similarities, dtype=np.float64)
    squeeze = sims.ndim == 1
    if squeeze:
        sims = sims[None, :]
    if sims.ndim != 2 or sims.shape[1] < 2:
        raise ValueError(f"similarities must have shape [N,C] with C>=2, got {sims.shape}")

    y = np.asarray(targets, dtype=np.int64)
    if y.ndim == 0:
        y = y[None]
    if y.shape != (sims.shape[0],):
        raise ValueError(f"targets must have shape {(sims.shape[0],)}, got {y.shape}")
    if np.any((y < 0) | (y >= sims.shape[1])):
        raise ValueError("target index outside class range")

    scaled = sims / float(tau)
    rows = np.arange(len(y))
    true = scaled[rows, y]
    if kind == "top1_margin":
        competitors = scaled.copy()
        competitors[rows, y] = -np.inf
        out = true - competitors.max(axis=1)
    else:
        maxima = scaled.max(axis=1, keepdims=True)
        logsumexp = maxima[:, 0] + np.log(np.exp(scaled - maxima).sum(axis=1))
        out = true - logsumexp
    return float(out[0]) if squeeze else out


def classification_score(embedding, target, text_prototypes, tau=0.05, kind="top1_margin"):
    """Convenience wrapper for one normalized embedding and prototype matrix."""
    similarities = np.asarray(text_prototypes) @ np.asarray(embedding)
    return classification_scores(similarities, target, tau=tau, kind=kind)
