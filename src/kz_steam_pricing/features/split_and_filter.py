"""Leakage-free 3-way game split, 2-way player split, and collider-safe filtering."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class GameRecord:
    """Minimal game metadata required for leakage-safe splitting."""

    appid: int
    is_free: bool
    had_steam_giveaway: bool
    stratum: str = "default"


@dataclass(frozen=True)
class PlayerRecord:
    """Minimal player metadata for collider-free eligibility filtering."""

    steamid: str
    loccountrycode: str | None
    is_library_public: bool
    owned_playtime_by_appid: dict[int, int]


@dataclass(frozen=True)
class GameSplitResult:
    """Disjoint sets of appids across calibration, target_train, target_test, and f2p."""

    calibration: frozenset[int]
    target_train: frozenset[int]
    target_test: frozenset[int]
    f2p_calibration_only: frozenset[int]
    excluded_giveaways: frozenset[int]


def split_games_three_way(
    games: Sequence[GameRecord],
    calibration_ratio: float = 0.50,
    target_train_ratio: float = 0.25,
    target_test_ratio: float = 0.25,
    seed: int = 42,
) -> GameSplitResult:
    """Stratified 3-way split of eligible paid games into calibration / target_train / target_test.

    F2P games stay strictly in f2p_calibration_only; Steam giveaway games are excluded from target.
    """
    ratio_sum = calibration_ratio + target_train_ratio + target_test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.6f}")

    rng = np.random.default_rng(seed)
    f2p_ids: set[int] = set()
    giveaway_ids: set[int] = set()
    by_stratum: dict[str, list[int]] = defaultdict(list)

    for g in games:
        if g.is_free:
            f2p_ids.add(g.appid)
        elif g.had_steam_giveaway:
            giveaway_ids.add(g.appid)
        else:
            by_stratum[g.stratum].append(g.appid)

    cal_ids: set[int] = set()
    tr_ids: set[int] = set()
    te_ids: set[int] = set()

    for stratum in sorted(by_stratum):
        appids = np.array(sorted(by_stratum[stratum]), dtype=np.int64)
        rng.shuffle(appids)
        n = len(appids)
        n_cal = int(round(n * calibration_ratio))
        n_tr = int(round(n * target_train_ratio))
        # Ensure remainder goes cleanly to target_test without overlap.
        n_cal = min(n_cal, n)
        n_tr = min(n_tr, n - n_cal)

        cal_ids.update(int(x) for x in appids[:n_cal])
        tr_ids.update(int(x) for x in appids[n_cal : n_cal + n_tr])
        te_ids.update(int(x) for x in appids[n_cal + n_tr :])

    result = GameSplitResult(
        calibration=frozenset(cal_ids),
        target_train=frozenset(tr_ids),
        target_test=frozenset(te_ids),
        f2p_calibration_only=frozenset(f2p_ids),
        excluded_giveaways=frozenset(giveaway_ids),
    )
    assert_no_game_leakage(result)
    return result


def filter_eligible_players_on_calibration(
    players: Iterable[PlayerRecord],
    calibration_paid_appids: frozenset[int],
    required_country: str = "KZ",
    min_cal_paid_games: int = 5,
    require_total_playtime_gt: int = 0,
) -> list[PlayerRecord]:
    """Filter valid profiles strictly using calibration paid games to avoid collider bias.

    Never inspects target_train or target_test ownership when checking eligibility.
    """
    eligible: list[PlayerRecord] = []
    for p in players:
        if p.loccountrycode != required_country:
            continue
        if not p.is_library_public:
            continue
        total_playtime = sum(p.owned_playtime_by_appid.values())
        if total_playtime <= require_total_playtime_gt:
            continue
        n_cal_paid = sum(
            1 for aid in p.owned_playtime_by_appid if aid in calibration_paid_appids
        )
        if n_cal_paid < min_cal_paid_games:
            continue
        eligible.append(p)
    return eligible


def split_players_two_way(
    steamids: Sequence[str],
    train_ratio: float = 0.67,
    seed: int = 42,
) -> tuple[frozenset[str], frozenset[str]]:
    """Deterministically split valid players into disjoint train and test sets."""
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    ordered = np.array(sorted(set(steamids)), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(ordered)
    n_train = int(round(len(ordered) * train_ratio))
    train_set = frozenset(str(x) for x in ordered[:n_train])
    test_set = frozenset(str(x) for x in ordered[n_train:])
    if train_set & test_set:
        raise AssertionError("Player train/test split must be strictly disjoint.")
    return train_set, test_set


def assert_no_game_leakage(split: GameSplitResult) -> None:
    """Verify strict disjointness and exclusion invariants across game partitions."""
    if split.calibration & split.target_train:
        raise AssertionError("Overlap between calibration and target_train games.")
    if split.calibration & split.target_test:
        raise AssertionError("Overlap between calibration and target_test games.")
    if split.target_train & split.target_test:
        raise AssertionError("Overlap between target_train and target_test games.")

    all_target = split.target_train | split.target_test
    if all_target & split.f2p_calibration_only:
        raise AssertionError("F2P games leaked into target set.")
    if all_target & split.excluded_giveaways:
        raise AssertionError("Steam giveaway games leaked into target set.")
