"""Reproducible synthetic benchmark dataset with heterogeneous cluster price sensitivity.

Explicitly tagged SYNTHETIC_DEMO: used exclusively for pipeline verification and smoke testing.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from kz_steam_pricing.features.build_features import GameMetadata
from kz_steam_pricing.features.split_and_filter import GameRecord, PlayerRecord


def synthetic_steamworks_alpha(price_usd: float) -> float:
    """Synthetic piecewise Steamworks benchmark curve strictly for synthetic demo tests."""
    if price_usd < 7.0:
        return 0.65
    if price_usd < 18.0:
        return 0.58
    if price_usd < 35.0:
        return 0.54
    return 0.50


def generate_synthetic_dataset(
    seed: int = 42,
    n_players: int = 1600,
    n_paid_games: int = 480,
    n_f2p_games: int = 12,
    fx_kzt_per_usd: float = 458.13,
) -> tuple[
    list[GameRecord],
    dict[int, GameMetadata],
    list[PlayerRecord],
    dict[str, dict[str, float]],
    Callable[[float], float],
]:
    """Generate synthetic KZ player/game dataset exercising all pipeline stages."""
    rng = np.random.default_rng(seed)

    usd_tiers = np.array([4.99, 9.99, 14.99, 19.99, 29.99, 39.99, 59.99])
    tier_probs = np.array([0.20, 0.25, 0.20, 0.16, 0.10, 0.05, 0.04])

    games: list[GameRecord] = []
    game_meta: dict[int, GameMetadata] = {}
    latent_quality: dict[int, float] = {}

    for idx in range(n_f2p_games):
        appid = 100000 + idx
        games.append(GameRecord(appid=appid, is_free=True, had_steam_giveaway=False, stratum="f2p"))

    for idx in range(n_paid_games):
        appid = 200000 + idx
        p_usd = float(rng.choice(usd_tiers, p=tier_probs))
        is_indie = bool(p_usd <= 20.0 and rng.random() < 0.78)
        rel_year = int(rng.choice([2023, 2024, 2025]))
        age_years = float(2026 - rel_year)
        quality = float(rng.normal(0.0, 0.85))
        reviews = int(np.clip(np.exp(7.0 + 1.1 * quality + (0.0 if is_indie else 1.2)), 300, 250000))
        pos_ratio = float(np.clip(0.78 + 0.08 * quality + rng.normal(0, 0.05), 0.45, 0.98))

        # Positive confounding: AAA/higher-quality games often have weaker KZT regional discounts.
        base_alpha = 0.82 if not is_indie else 0.56
        alpha_obs = float(np.clip(base_alpha + 0.08 * quality + rng.normal(0, 0.16), 0.28, 1.22))
        price_kzt = round((alpha_obs * p_usd * fx_kzt_per_usd) / 100.0) * 100.0
        hist_disc = float(np.clip(0.20 + 0.10 * age_years + rng.uniform(0, 0.25), 0.0, 0.85))
        in_bundles = bool(is_indie and age_years >= 2.0 and rng.random() < 0.22)
        had_giveaway = bool(rng.random() < 0.04)

        tier_lbl = "low" if p_usd < 10 else ("mid" if p_usd < 25 else "high")
        stratum = f"{tier_lbl}_{rel_year}_{'indie' if is_indie else 'aa'}"

        games.append(
            GameRecord(
                appid=appid,
                is_free=False,
                had_steam_giveaway=had_giveaway,
                stratum=stratum,
            )
        )
        game_meta[appid] = GameMetadata(
            appid=appid,
            price_usd=p_usd,
            price_kzt=price_kzt,
            fx_kzt_per_usd=fx_kzt_per_usd,
            reviews_total=reviews,
            positive_ratio=pos_ratio,
            game_age_years=age_years,
            is_indie=is_indie,
            hist_max_discount_pct=hist_disc,
            in_bundles=in_bundles,
            name=f"{'Indie' if is_indie else 'AA'} Release #{idx + 1} ({rel_year})",
        )
        latent_quality[appid] = quality

    # 4 behavioral segments: 0=Core Paying, 1=Indie Mid-Spend, 2=F2P-Heavy Hybrid, 3=Low-Activity.
    cluster_probs = np.array([0.24, 0.31, 0.25, 0.20])
    cluster_intercepts = np.array([-1.65, -2.10, -2.55, -2.95])
    cluster_alpha_slopes = np.array([-1.10, -2.30, -3.50, -2.70])
    cluster_indie_bonus = np.array([0.15, 0.75, -0.35, 0.10])
    cluster_f2p_rates = np.array([0.15, 0.25, 0.85, 0.30])
    cluster_f2p_minutes = np.array([600, 1200, 18000, 900])

    paid_appids = [g.appid for g in games if not g.is_free]
    f2p_appids = [g.appid for g in games if g.is_free]

    players: list[PlayerRecord] = []
    locality_proxies: dict[str, dict[str, float]] = {}

    for i in range(n_players):
        sid = f"76561198900{i:06d}"
        # Inject ~8% non-KZ or private accounts to test filter funnel.
        country = "KZ" if rng.random() > 0.05 else "US"
        is_public = bool(rng.random() > 0.04)

        seg = int(rng.choice(4, p=cluster_probs))
        activity_re = float(rng.normal(0.0, 0.45))

        owned: dict[int, int] = {}
        for aid in f2p_appids:
            if rng.random() < cluster_f2p_rates[seg]:
                owned[aid] = int(max(10, rng.exponential(cluster_f2p_minutes[seg])))

        for aid in paid_appids:
            meta = game_meta[aid]
            logit = (
                cluster_intercepts[seg]
                + activity_re
                + cluster_alpha_slopes[seg] * (meta.alpha - 0.65)
                - 0.35 * math.log1p(meta.price_usd)
                + 0.40 * latent_quality[aid]
                + 0.22 * math.log1p(meta.reviews_total / 1000.0)
                + 0.18 * meta.game_age_years
                + (cluster_indie_bonus[seg] if meta.is_indie else 0.0)
                + 0.40 * meta.hist_max_discount_pct
            )
            prob = 1.0 / (1.0 + math.exp(-logit))
            if rng.random() < prob:
                # 85% genuinely played >= 60 min, 10% brief bounce 5..45 min, 5% unplayed backlog.
                roll = rng.random()
                if roll < 0.05:
                    pt = 0
                elif roll < 0.15:
                    pt = int(rng.integers(5, 46))
                else:
                    scale = 900.0 if seg == 0 else (550.0 if seg == 1 else 240.0)
                    pt = int(max(60, rng.exponential(scale)))
                owned[aid] = pt

        players.append(
            PlayerRecord(
                steamid=sid,
                loccountrycode=country,
                is_library_public=is_public,
                owned_playtime_by_appid=owned,
            )
        )
        locality_proxies[sid] = {
            "has_kz_city": 1.0 if rng.random() < 0.55 else 0.0,
            "kz_friend_share": float(np.clip(rng.beta(2.5, 4.0), 0.0, 1.0)),
        }

    return games, game_meta, players, locality_proxies, synthetic_steamworks_alpha
