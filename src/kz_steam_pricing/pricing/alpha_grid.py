"""Alpha grid simulation, revenue/reach scenarios, and price diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AlphaRecommendation:
    """Recommended regional adaptation range and diagnostics for a single game."""

    alpha_reach: float
    alpha_rev: float
    alpha_mid: float
    proxy_revenue_max: float
    reach_at_reach: float
    reach_at_rev: float
    compromise_width: float
    is_monotone_nonincreasing: bool
    hits_left_bound: bool
    hits_right_bound: bool


def build_alpha_grid(
    alpha_min: float = 0.25, alpha_max: float = 1.25, alpha_step: float = 0.05
) -> np.ndarray:
    """Build cleanly rounded evaluation grid for regional adaptation index alpha."""
    if not (0.0 < alpha_min < alpha_max):
        raise ValueError("Require 0 < alpha_min < alpha_max")
    if alpha_step <= 0.0:
        raise ValueError("Require alpha_step > 0")
    n_steps = int(round((alpha_max - alpha_min) / alpha_step))
    grid = np.round(alpha_min + np.arange(n_steps + 1) * alpha_step, 6)
    return grid[grid <= alpha_max + 1e-9]


def compute_weighted_curve(
    cluster_probs_by_alpha: np.ndarray,
    cluster_weights: np.ndarray,
) -> np.ndarray:
    """Compute sample-weighted probability p_bar(g, alpha) = sum_c w_c * p_c(g, alpha).

    cluster_probs_by_alpha: shape (n_clusters, n_alpha)
    cluster_weights: shape (n_clusters,), non-negative summing to 1.
    """
    probs = np.asarray(cluster_probs_by_alpha, dtype=np.float64)
    weights = np.asarray(cluster_weights, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D cluster_probs_by_alpha, got shape {probs.shape}")
    if weights.shape != (probs.shape[0],):
        raise ValueError(
            f"Weight shape {weights.shape} does not match n_clusters={probs.shape[0]}"
        )
    if np.any(weights < 0) or abs(float(weights.sum()) - 1.0) > 1e-6:
        raise ValueError("cluster_weights must be non-negative and sum to 1.0")
    return weights @ probs


def compute_alpha_scenarios(
    alpha_grid: np.ndarray,
    p_bar: np.ndarray,
    reach_revenue_tolerance_eps: float = 0.05,
) -> AlphaRecommendation:
    """Compute alpha_rev, alpha_reach (via (1 - eps) * R_max rule), and diagnostic flags."""
    alphas = np.asarray(alpha_grid, dtype=np.float64)
    probs = np.asarray(p_bar, dtype=np.float64)
    if alphas.ndim != 1 or probs.shape != alphas.shape:
        raise ValueError("alpha_grid and p_bar must be 1D arrays of identical length.")
    if not (0.0 < reach_revenue_tolerance_eps < 1.0):
        raise ValueError("reach_revenue_tolerance_eps must lie in (0, 1).")

    proxy_rev = alphas * probs
    rev_idx = int(np.argmax(proxy_rev))
    alpha_rev = float(alphas[rev_idx])
    rev_max = float(proxy_rev[rev_idx])

    threshold = (1.0 - reach_revenue_tolerance_eps) * rev_max
    left_mask = np.arange(len(alphas)) <= rev_idx
    feasible = np.where(left_mask & (proxy_rev >= threshold - 1e-12))[0]
    reach_idx = int(feasible[0]) if len(feasible) > 0 else rev_idx
    alpha_reach = float(alphas[reach_idx])

    diffs = np.diff(probs)
    is_monotone = bool(np.all(diffs <= 1e-12))

    return AlphaRecommendation(
        alpha_reach=alpha_reach,
        alpha_rev=alpha_rev,
        alpha_mid=float(0.5 * (alpha_reach + alpha_rev)),
        proxy_revenue_max=rev_max,
        reach_at_reach=float(probs[reach_idx]),
        reach_at_rev=float(probs[rev_idx]),
        compromise_width=float(alpha_rev - alpha_reach),
        is_monotone_nonincreasing=is_monotone,
        hits_left_bound=bool(reach_idx == 0),
        hits_right_bound=bool(rev_idx == len(alphas) - 1),
    )


def diagnose_price_position(
    alpha_obs: float,
    alpha_reach: float,
    alpha_rev: float,
) -> tuple[str, float]:
    """Classify observed alpha relative to [alpha_reach, alpha_rev] and return signed rel deviation.

    Deviation is 0.0 inside interval, >0 if overpriced ((alpha_obs - alpha_rev) / alpha_rev),
    and <0 if underpriced ((alpha_obs - alpha_reach) / alpha_reach).
    """
    if alpha_reach > alpha_rev + 1e-12:
        raise ValueError(f"Invalid interval: alpha_reach={alpha_reach} > alpha_rev={alpha_rev}")
    if alpha_obs > alpha_rev:
        return "overpriced", float((alpha_obs - alpha_rev) / alpha_rev)
    if alpha_obs < alpha_reach:
        return "underpriced", float((alpha_obs - alpha_reach) / alpha_reach)
    return "in_interval", 0.0
