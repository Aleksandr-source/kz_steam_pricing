"""Configuration loader and methodological invariant validator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

FORBIDDEN_CLUSTERING_FEATURES = frozenset(
    {"loccityid", "has_kz_city", "kz_friend_share", "loccountrycode"}
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated experiment configuration loaded from YAML."""

    raw: dict[str, Any]

    @property
    def random_seed(self) -> int:
        return int(self.raw["project"]["random_seed"])

    @property
    def fx_kzt_per_usd(self) -> float:
        return float(self.raw["reference"]["fx_kzt_per_usd"])

    @property
    def sqlite_path(self) -> Path:
        return Path(self.raw["collection"]["sqlite_path"])

    @property
    def min_cal_paid_games(self) -> int:
        return int(self.raw["eligibility"]["min_cal_paid_games"])


def validate_config(cfg: dict[str, Any]) -> None:
    """Enforce project methodological invariants on configuration values."""
    splits = cfg["splits"]
    game_sum = (
        float(splits["game_calibration_ratio"])
        + float(splits["game_target_train_ratio"])
        + float(splits["game_target_test_ratio"])
    )
    if abs(game_sum - 1.0) > 1e-6:
        raise ValueError(f"Game split ratios must sum to 1.0, got {game_sum:.6f}")

    player_train = float(splits["player_train_ratio"])
    if not (0.0 < player_train < 1.0):
        raise ValueError(f"player_train_ratio must be in (0, 1), got {player_train}")

    min_cal = int(cfg["eligibility"]["min_cal_paid_games"])
    if min_cal < 1:
        raise ValueError(f"min_cal_paid_games must be >= 1, got {min_cal}")

    cluster_feats = set(cfg["clustering"]["features"])
    forbidden = cluster_feats & FORBIDDEN_CLUSTERING_FEATURES
    if forbidden:
        raise ValueError(
            f"Locality proxies must not be included in K-Means features: {sorted(forbidden)}"
        )

    grid = cfg["pricing_grid"]
    if not (0.0 < float(grid["alpha_min"]) < float(grid["alpha_max"])):
        raise ValueError("pricing_grid requires 0 < alpha_min < alpha_max")
    if float(grid["alpha_step"]) <= 0.0:
        raise ValueError("pricing_grid requires alpha_step > 0")

    eps = float(grid["reach_revenue_tolerance_eps"])
    if not (0.0 < eps < 1.0):
        raise ValueError(f"reach_revenue_tolerance_eps must be in (0, 1), got {eps}")


def load_config(path: str | Path = "config/experiment.yaml") -> ExperimentConfig:
    """Load and validate experiment YAML configuration."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    validate_config(raw)
    return ExperimentConfig(raw=raw)
