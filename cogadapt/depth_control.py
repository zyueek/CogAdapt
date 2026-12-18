"""Review helpers for a fixed-budget depth ablation, separate from archived excerpts."""
from __future__ import annotations

import numpy as np

from cogadapt import selection_glm, selection_qwen


def select_blocks(model, metrics, difficulty_z, *, with_prior=True):
    """Use the same per-task metrics and difficulty for either ranking.

    For the paper settings, the hard budget is ten even though the archived
    Qwen helper defaults to eight. Keep the model-specific handling of missing
    values. Disabling the prior removes both the additive bonuses and the
    required late block. This function never computes or changes loss weights.
    """
    module = {"qwen": selection_qwen, "glm": selection_glm}[model]
    count = {"qwen": 48, "glm": 47}[model]
    if not np.isfinite(difficulty_z):
        raise ValueError("Expected finite standardized difficulty")
    vectors = {k: np.asarray(metrics[k], dtype=float) for k in module.METRIC_WEIGHTS}
    if any(v.shape != (count,) for v in vectors.values()):
        raise ValueError(f"Expected one value for each of the {count} blocks")
    if model == "qwen" and any(not np.isfinite(v).all() for v in vectors.values()):
        raise ValueError("Expected finite Qwen metrics")
    if with_prior:
        scores = module.combine_metrics(vectors)
        return module.select_active_blocks(scores, difficulty_z, hard_blocks=10)

    scores = sum(weight * module._standardize(vectors[k])
                 for k, weight in module.METRIC_WEIGHTS.items())
    width = module.active_block_count(difficulty_z, hard_blocks=10)
    return sorted(np.argsort(scores, kind="stable")[-width:].tolist())
