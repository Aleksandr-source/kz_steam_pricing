"""Feature construction on calibration games and synchronous alpha-grid updates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median
from typing import Iterable, Mapping

import numpy as np

from kz_steam_pricing.features.split_and_filter import PlayerRecord


@dataclass(frozen=True)
class GameMetadata:
    """Game-level metadata and pricing attributes."""

    appid: int
    price_usd: float
    price_kzt: float
    fx_kzt_per_usd: float
    reviews_total: int
    positive_ratio: float
    game_age_years: float
    is_indie: bool
    hist_max_discount_pct: float = 0.0
    in_bundles: bool = False
    name: str = ""

    @property
    def price_usd_conv(self) -> float:
        return self.price_usd * self.fx_kzt_per_usd

    @property
    def alpha(self) -> float:
        conv = self.price_usd_conv
        return self.price_kzt / conv if conv > 0 else 0.0


CLUSTERING_FEATURE_NAMES = (
    "log1p_n_cal_paid",
    "cal_played_share",
    "log1p_median_cal_playtime",
    "f2p_playtime_share",
    "median_cal_usd",
    "median_cal_alpha",
    "cal_indie_share",
)


def compute_player_calibration_features(
    players: Iterable[PlayerRecord],
    calibration_paid_meta: Mapping[int, GameMetadata],
    f2p_appids: frozenset[int],
) -> tuple[list[str], np.ndarray]:
    """Build 7 behavioral features strictly from calibration paid games + F2P games.

    Returns (steamids, feature_matrix) with columns matching CLUSTERING_FEATURE_NAMES.
    """
    cal_ids = set(calibration_paid_meta)
    steamids: list[str] = []
    rows: list[list[float]] = []

    for p in players:
        cal_owned = [
            (aid, pt) for aid, pt in p.owned_playtime_by_appid.items() if aid in cal_ids
        ]
        n_cal_paid = len(cal_owned)
        played_pts = [pt for _, pt in cal_owned if pt > 0]
        cal_played_share = (len(played_pts) / n_cal_paid) if n_cal_paid > 0 else 0.0
        med_pt = float(median(played_pts)) if played_pts else 0.0

        f2p_pt = sum(
            pt for aid, pt in p.owned_playtime_by_appid.items() if aid in f2p_appids
        )
        cal_paid_pt = sum(pt for _, pt in cal_owned)
        denom_pt = f2p_pt + cal_paid_pt
        f2p_share = (f2p_pt / denom_pt) if denom_pt > 0 else 0.0

        usd_vals = [calibration_paid_meta[aid].price_usd for aid, _ in cal_owned]
        alpha_vals = [
            calibration_paid_meta[aid].alpha
            for aid, _ in cal_owned
            if calibration_paid_meta[aid].alpha > 0
        ]
        indie_vals = [
            1.0 if calibration_paid_meta[aid].is_indie else 0.0 for aid, _ in cal_owned
        ]

        rows.append(
            [
                math.log1p(n_cal_paid),
                cal_played_share,
                math.log1p(med_pt),
                f2p_share,
                float(median(usd_vals)) if usd_vals else 0.0,
                float(median(alpha_vals)) if alpha_vals else 1.0,
                float(sum(indie_vals) / len(indie_vals)) if indie_vals else 0.0,
            ]
        )
        steamids.append(p.steamid)

    return steamids, np.asarray(rows, dtype=np.float64)


def build_game_feature_vector(meta: GameMetadata, alpha_override: float | None = None) -> dict[str, float]:
    """Compute game feature dict, updating price_kzt synchronously when alpha_override is given."""
    alpha_val = meta.alpha if alpha_override is None else float(alpha_override)
    price_kzt_val = meta.price_kzt if alpha_override is None else alpha_val * meta.price_usd_conv
    return {
        "log_p_usd": math.log1p(max(meta.price_usd, 0.0)),
        "alpha": alpha_val,
        "price_kzt": price_kzt_val,
        "log1p_reviews": math.log1p(max(meta.reviews_total, 0)),
        "positive_ratio": float(meta.positive_ratio),
        "game_age_years": float(meta.game_age_years),
        "is_indie": 1.0 if meta.is_indie else 0.0,
        "hist_max_discount_pct": float(meta.hist_max_discount_pct),
        "in_bundles": 1.0 if meta.in_bundles else 0.0,
    }
