"""Evaluation metrics, player-level block bootstrap CIs, and Contour 2 summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.stats import rankdata

from kz_steam_pricing.pricing.alpha_grid import diagnose_price_position


def roc_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact rank-based ROC-AUC handling ties via average ranks."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires both positive and negative labels.")

    ranks = rankdata(p, method="average")
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    return float((pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def pr_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Average precision (step-function area under Precision-Recall curve)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        raise ValueError("PR-AUC requires at least one positive label.")

    order = np.argsort(-p, kind="mergesort")
    sorted_y = y[order]
    tp = np.cumsum(sorted_y)
    precision = tp / np.arange(1, len(sorted_y) + 1)
    return float(np.sum(precision[sorted_y == 1]) / n_pos)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score on full un-downsampled matrix."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def brier_skill_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Normalized Brier Skill Score relative to climatology baseline p_bar."""
    y = np.asarray(y_true, dtype=np.float64)
    base_rate = float(np.mean(y))
    bs_ref = base_rate * (1.0 - base_rate)
    if bs_ref <= 0.0:
        return 0.0
    return float(1.0 - brier_score(y, y_prob) / bs_ref)


def log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    """Binary cross-entropy loss with numerical clipping."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def accuracy_score(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
    """Binary classification accuracy at the specified probability threshold."""
    y = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(y_prob, dtype=np.float64) >= float(threshold)).astype(np.int64)
    return float(np.mean(y_pred == y))


def f1_score(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
    """Binary F1-score for the positive class at the specified probability threshold."""
    y = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(y_prob, dtype=np.float64) >= float(threshold)).astype(np.int64)
    tp = int(np.sum((y == 1) & (y_pred == 1)))
    fp = int(np.sum((y == 0) & (y_pred == 1)))
    fn = int(np.sum((y == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find probability threshold maximizing F1-score on calibration/train predictions."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or n_pos == len(y):
        return 0.5

    order = np.argsort(-p, kind="mergesort")
    sorted_p = p[order]
    sorted_y = y[order]

    tp = np.cumsum(sorted_y)
    pred_pos = np.arange(1, len(sorted_y) + 1)
    # Evaluate only at distinct probability boundaries.
    distinct_idx = np.where(np.r_[sorted_p[:-1] != sorted_p[1:], True])[0]
    tp_u = tp[distinct_idx]
    pred_u = pred_pos[distinct_idx]
    f1_vals = (2.0 * tp_u) / (pred_u + n_pos)
    best_i = int(np.argmax(f1_vals))
    return float(np.clip(sorted_p[distinct_idx[best_i]], 0.01, 0.99))


def player_block_bootstrap_multi_ci(
    player_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fns: dict[str, Callable[[np.ndarray, np.ndarray], float]],
    n_boot: int = 300,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float, float]]:
    """Compute point estimates and player-clustered bootstrap (low, high) CIs in one pass."""
    y = np.asarray(y_true)
    p = np.asarray(y_prob)
    pids = np.asarray(player_ids)
    points = {k: float(fn(y, p)) for k, fn in metric_fns.items()}

    unique_players, inverse = np.unique(pids, return_inverse=True)
    buckets = [np.where(inverse == idx)[0] for idx in range(len(unique_players))]
    n_players = len(unique_players)

    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {k: [] for k in metric_fns}
    for _ in range(n_boot):
        drawn_players = rng.integers(0, n_players, size=n_players)
        idx = np.concatenate([buckets[i] for i in drawn_players])
        y_b = y[idx]
        if np.sum(y_b == 1) == 0 or np.sum(y_b == 0) == 0:
            continue
        p_b = p[idx]
        for k, fn in metric_fns.items():
            samples[k].append(float(fn(y_b, p_b)))

    out: dict[str, tuple[float, float, float]] = {}
    for k, pt in points.items():
        vals = samples[k]
        if not vals:
            out[k] = (pt, pt, pt)
        else:
            out[k] = (
                pt,
                float(np.quantile(vals, alpha / 2.0)),
                float(np.quantile(vals, 1.0 - alpha / 2.0)),
            )
    return out


def player_block_bootstrap_ci(
    player_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 300,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute point estimate and player-clustered bootstrap (low, high) CI."""
    return player_block_bootstrap_multi_ci(
        player_ids=player_ids,
        y_true=y_true,
        y_prob=y_prob,
        metric_fns={"m": metric_fn},
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
    )["m"]


@dataclass(frozen=True)
class Contour2Summary:
    """Summary metrics comparing actual KZT prices against a pricing interval or point rule."""

    n_games: int
    in_interval_share: float
    overpriced_share: float
    underpriced_share: float
    median_abs_rel_dev_from_interval: float
    median_abs_rel_dev_from_midpoint: float


def evaluate_contour_2(
    alpha_obs: Sequence[float],
    lower_bounds: Sequence[float],
    upper_bounds: Sequence[float],
) -> Contour2Summary:
    """Evaluate actual market alpha_obs against recommended intervals [lower, upper].

    For point baselines (Steamworks or Direct USD), pass lower_bounds == upper_bounds.
    """
    obs = np.asarray(alpha_obs, dtype=np.float64)
    lo = np.asarray(lower_bounds, dtype=np.float64)
    hi = np.asarray(upper_bounds, dtype=np.float64)
    if not (obs.shape == lo.shape == hi.shape and obs.ndim == 1 and len(obs) > 0):
        raise ValueError("Input sequences must be non-empty 1D arrays of equal length.")

    statuses: list[str] = []
    interval_devs: list[float] = []
    for a, l_val, h_val in zip(obs, lo, hi):
        status, signed_dev = diagnose_price_position(float(a), float(l_val), float(h_val))
        statuses.append(status)
        interval_devs.append(abs(signed_dev))

    mids = 0.5 * (lo + hi)
    mid_devs = np.abs(obs - mids) / mids
    n = len(obs)
    return Contour2Summary(
        n_games=n,
        in_interval_share=float(sum(s == "in_interval" for s in statuses) / n),
        overpriced_share=float(sum(s == "overpriced" for s in statuses) / n),
        underpriced_share=float(sum(s == "underpriced" for s in statuses) / n),
        median_abs_rel_dev_from_interval=float(np.median(interval_devs)),
        median_abs_rel_dev_from_midpoint=float(np.median(mid_devs)),
    )
