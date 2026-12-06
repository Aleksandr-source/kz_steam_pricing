"""Live inference utilities for the saved MLPClassifier pricing model bundle."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from kz_steam_pricing.features.build_features import GameMetadata, build_game_feature_vector
from kz_steam_pricing.pricing.alpha_grid import compute_alpha_scenarios, compute_weighted_curve


def load_mlp_bundle(bundle_path: str | Path) -> dict[str, Any]:
    """Load the serialized MLPClassifier Pipeline and metadata bundle via joblib."""
    return joblib.load(Path(bundle_path))


def load_steamworks_kzt_tiers(csv_path: str | Path) -> list[tuple[float, float]]:
    """Load official/empirical Steamworks USD -> KZT reference tiers from CSV."""
    tiers: list[tuple[float, float]] = []
    path = Path(csv_path)
    if not path.exists():
        return tiers
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(row for row in fh if not row.lstrip().startswith("#"))
        for row in reader:
            tiers.append((float(row["usd_base"]), float(row["kzt_suggested"])))
    tiers.sort(key=lambda item: item[0])
    return tiers


def lookup_steamworks_kzt_price(
    price_usd: float,
    tiers: list[tuple[float, float]],
    fx_kzt_per_usd: float,
) -> tuple[float, float, float]:
    """Return (steamworks_kzt, steamworks_alpha, nearest_usd_tier) for a given USD price.

    Uses linear interpolation between adjacent Steamworks USD tiers when price_usd lies
    between table anchors, and proportional scaling outside the table range.
    """
    if not tiers:
        fallback_alpha = 0.56
        kzt = round((price_usd * fx_kzt_per_usd * fallback_alpha) / 100.0) * 100.0
        return float(kzt), fallback_alpha, float(price_usd)

    nearest_usd, nearest_kzt = min(tiers, key=lambda item: abs(item[0] - price_usd))
    if abs(nearest_usd - price_usd) <= 0.25:
        kzt_val = nearest_kzt
    elif price_usd <= tiers[0][0]:
        ratio = tiers[0][1] / tiers[0][0]
        kzt_val = round((price_usd * ratio) / 100.0) * 100.0
    elif price_usd >= tiers[-1][0]:
        ratio = tiers[-1][1] / tiers[-1][0]
        kzt_val = round((price_usd * ratio) / 100.0) * 100.0
    else:
        kzt_val = nearest_kzt
        for (u0, k0), (u1, k1) in zip(tiers[:-1], tiers[1:]):
            if u0 <= price_usd <= u1:
                t = (price_usd - u0) / (u1 - u0)
                kzt_val = round((k0 + t * (k1 - k0)) / 100.0) * 100.0
                break

    denom = price_usd * fx_kzt_per_usd
    sw_alpha = (kzt_val / denom) if denom > 0 else 0.0
    return float(kzt_val), float(sw_alpha), float(nearest_usd)


def predict_game_pricing_with_mlp(
    bundle: dict[str, Any],
    price_usd: float,
    is_indie: bool = False,
    hist_max_discount_pct: float = 0.30,
    reviews_total: int | None = None,
    positive_ratio: float | None = None,
    game_age_years: float | None = None,
    in_bundles: bool | None = None,
    steamworks_tiers_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Run live neural-network inference across the alpha grid and return pricing recommendations."""
    defaults = bundle.get("defaults", {})
    fx = float(bundle["fx_kzt_per_usd"])
    alpha_grid = np.asarray(bundle["alpha_grid"], dtype=np.float64)
    eps = float(bundle.get("alpha_grid_config", {}).get("reach_revenue_tolerance_eps", 0.05))
    n_clusters = int(bundle["n_clusters"])
    cluster_weights = np.asarray(bundle["cluster_weights"], dtype=np.float64)
    feature_names: list[str] = list(bundle["feature_names"])
    pipeline = bundle["pipeline"]
    cluster_mapping: dict[int, dict[str, Any]] = {
        int(k): v for k, v in bundle.get("cluster_mapping", {}).items()
    }

    rev_val = int(defaults.get("reviews_total", 5000)) if reviews_total is None else int(reviews_total)
    pos_val = float(defaults.get("positive_ratio", 0.85)) if positive_ratio is None else float(positive_ratio)
    age_val = float(defaults.get("game_age_years", 1.0)) if game_age_years is None else float(game_age_years)
    bun_val = bool(defaults.get("in_bundles", False)) if in_bundles is None else bool(in_bundles)
    act_val = float(defaults.get("log1p_n_cal_paid", 2.5))

    meta = GameMetadata(
        appid=0,
        price_usd=float(price_usd),
        price_kzt=float(price_usd) * fx,
        fx_kzt_per_usd=fx,
        reviews_total=rev_val,
        positive_ratio=pos_val,
        game_age_years=age_val,
        is_indie=bool(is_indie),
        hist_max_discount_pct=float(hist_max_discount_pct),
        in_bundles=bun_val,
    )

    rows: list[list[float]] = []
    for cid in range(n_clusters):
        for a_val in alpha_grid:
            vec = build_game_feature_vector(meta, alpha_override=float(a_val))
            vec["log1p_n_cal_paid"] = act_val
            for c_idx in range(n_clusters):
                vec[f"cluster_{c_idx}"] = 1.0 if c_idx == cid else 0.0
            rows.append([float(vec[col]) for col in feature_names])

    x_mat = np.asarray(rows, dtype=np.float64)
    probs = pipeline.predict_proba(x_mat)[:, 1].reshape(n_clusters, len(alpha_grid))
    p_bar = compute_weighted_curve(probs, cluster_weights)
    rec = compute_alpha_scenarios(alpha_grid, p_bar, reach_revenue_tolerance_eps=eps)

    opt_idx = int(np.argmin(np.abs(alpha_grid - rec.alpha_mid)))
    probs_at_opt = probs[:, opt_idx]
    predicted_cluster_id = int(np.argmax(probs_at_opt))
    seg_info = cluster_mapping.get(predicted_cluster_id, {})
    predicted_segment = str(seg_info.get("label", f"Сегмент {predicted_cluster_id}"))

    rec_kzt = max(100, int(round((rec.alpha_mid * price_usd * fx) / 100.0) * 100))
    reach_kzt = max(100, int(round((rec.alpha_reach * price_usd * fx) / 100.0) * 100))
    rev_kzt = max(100, int(round((rec.alpha_rev * price_usd * fx) / 100.0) * 100))
    direct_usd_kzt = max(100, int(round((price_usd * fx) / 100.0) * 100))

    tiers = load_steamworks_kzt_tiers(steamworks_tiers_csv) if steamworks_tiers_csv else []
    sw_kzt, sw_alpha, nearest_usd = lookup_steamworks_kzt_price(price_usd, tiers, fx)
    diff_vs_sw_pct = ((rec_kzt - sw_kzt) / sw_kzt * 100.0) if sw_kzt > 0 else 0.0

    segment_breakdown = []
    for cid in range(n_clusters):
        info = cluster_mapping.get(cid, {})
        segment_breakdown.append(
            {
                "cluster_id": cid,
                "label": str(info.get("label", f"Сегмент {cid}")),
                "weight": float(cluster_weights[cid]),
                "engagement_prob": float(probs_at_opt[cid]),
                "weighted_contribution": float(cluster_weights[cid] * probs_at_opt[cid]),
            }
        )

    return {
        "predicted_cluster_id": predicted_cluster_id,
        "predicted_segment": predicted_segment,
        "alpha_optimal": float(rec.alpha_mid),
        "alpha_reach": float(rec.alpha_reach),
        "alpha_rev": float(rec.alpha_rev),
        "recommended_kzt": rec_kzt,
        "kzt_reach": reach_kzt,
        "kzt_rev": rev_kzt,
        "direct_usd_kzt": direct_usd_kzt,
        "steamworks_kzt": int(round(sw_kzt)),
        "steamworks_alpha": float(sw_alpha),
        "steamworks_nearest_usd": float(nearest_usd),
        "diff_vs_steamworks_pct": float(diff_vs_sw_pct),
        "fx_kzt_per_usd": fx,
        "alpha_grid": alpha_grid.tolist(),
        "p_bar": p_bar.tolist(),
        "proxy_revenue": (alpha_grid * p_bar).tolist(),
        "segment_breakdown": segment_breakdown,
    }
