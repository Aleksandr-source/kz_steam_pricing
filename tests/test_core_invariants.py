"""Unit tests verifying methodological invariants, split isolation, and pricing math."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kz_steam_pricing.config import load_config, validate_config
from kz_steam_pricing.eval.metrics import (
    accuracy_score,
    brier_score,
    brier_skill_score,
    evaluate_contour_2,
    f1_score,
    find_optimal_f1_threshold,
    player_block_bootstrap_ci,
    pr_auc_score,
    roc_auc_score,
)
from kz_steam_pricing.features.build_features import (
    GameMetadata,
    build_game_feature_vector,
    compute_player_calibration_features,
)
from kz_steam_pricing.features.split_and_filter import (
    GameRecord,
    PlayerRecord,
    filter_eligible_players_on_calibration,
    split_games_three_way,
    split_players_two_way,
)
from kz_steam_pricing.pricing.alpha_grid import (
    build_alpha_grid,
    compute_alpha_scenarios,
    compute_weighted_curve,
    diagnose_price_position,
)
from kz_steam_pricing.storage import SteamCacheDB


class TestConfigAndSplits(unittest.TestCase):
    def test_repo_config_is_valid(self) -> None:
        cfg = load_config(Path(__file__).resolve().parents[1] / "config" / "experiment.yaml")
        self.assertEqual(cfg.random_seed, 42)
        self.assertGreater(cfg.fx_kzt_per_usd, 0.0)

    def test_locality_proxy_forbidden_in_clustering(self) -> None:
        cfg = load_config(Path(__file__).resolve().parents[1] / "config" / "experiment.yaml").raw
        bad = {**cfg, "clustering": {**cfg["clustering"], "features": ["loccityid"]}}
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_three_way_game_split_disjoint_and_excludes_f2p_and_giveaways(self) -> None:
        games = [
            GameRecord(appid=i, is_free=(i <= 5), had_steam_giveaway=(6 <= i <= 10), stratum=f"t{i % 3}")
            for i in range(1, 81)
        ]
        res = split_games_three_way(games, 0.50, 0.25, 0.25, seed=42)
        self.assertEqual(len(res.f2p_calibration_only), 5)
        self.assertEqual(len(res.excluded_giveaways), 5)
        self.assertEqual(len(res.calibration) + len(res.target_train) + len(res.target_test), 70)
        self.assertFalse(res.calibration & res.target_train)
        self.assertFalse(res.calibration & res.target_test)
        self.assertFalse(res.target_train & res.target_test)

    def test_collider_free_eligibility_ignores_target_games(self) -> None:
        cal = frozenset({1, 2, 3, 4, 5, 6})
        # Player A owns 5 cal games and 0 target games -> eligible.
        p_a = PlayerRecord("76561198000000001", "KZ", True, {1: 10, 2: 20, 3: 0, 4: 5, 5: 1})
        # Player A variant with extra target games 100..110 -> identical eligibility.
        p_a_more_tgt = PlayerRecord(
            "76561198000000001", "KZ", True, {1: 10, 2: 20, 3: 0, 4: 5, 5: 1, 100: 50, 101: 60}
        )
        # Player B owns only 4 cal games but 20 target games -> ineligible (no collider leakage!).
        p_b = PlayerRecord(
            "76561198000000002",
            "KZ",
            True,
            {1: 10, 2: 20, 3: 30, 4: 40, **{100 + k: 50 for k in range(20)}},
        )
        # Player C is non-KZ or private -> ineligible.
        p_c = PlayerRecord("76561198000000003", "US", True, {1: 10, 2: 20, 3: 30, 4: 40, 5: 50})
        p_d = PlayerRecord("76561198000000004", "KZ", False, {1: 10, 2: 20, 3: 30, 4: 40, 5: 50})

        elig1 = filter_eligible_players_on_calibration([p_a, p_b, p_c, p_d], cal, min_cal_paid_games=5)
        elig2 = filter_eligible_players_on_calibration([p_a_more_tgt, p_b, p_c, p_d], cal, min_cal_paid_games=5)
        self.assertEqual([p.steamid for p in elig1], ["76561198000000001"])
        self.assertEqual([p.steamid for p in elig2], ["76561198000000001"])

    def test_player_two_way_split_disjoint(self) -> None:
        ids = [f"76561198000000{i:03d}" for i in range(100)]
        tr, te = split_players_two_way(ids, train_ratio=0.67, seed=42)
        self.assertEqual(len(tr) + len(te), 100)
        self.assertFalse(tr & te)


class TestFeaturesPricingAndMetrics(unittest.TestCase):
    def test_calibration_features_ignore_target_games(self) -> None:
        meta_cal = {
            1: GameMetadata(1, 10.0, 2500.0, 500.0, 1000, 0.9, 2.0, True),
            2: GameMetadata(2, 20.0, 5000.0, 500.0, 2000, 0.85, 3.0, False),
        }
        f2p = frozenset({999})
        p1 = PlayerRecord("u1", "KZ", True, {1: 60, 2: 0, 999: 140})
        p1_with_tgt = PlayerRecord("u1", "KZ", True, {1: 60, 2: 0, 999: 140, 888: 9999})

        _, x1 = compute_player_calibration_features([p1], meta_cal, f2p)
        _, x2 = compute_player_calibration_features([p1_with_tgt], meta_cal, f2p)
        np.testing.assert_allclose(x1, x2)
        # f2p share = 140 / (140 + 60) = 0.7; played share = 1/2 = 0.5
        self.assertAlmostEqual(x1[0, 1], 0.5)
        self.assertAlmostEqual(x1[0, 3], 0.7)

    def test_synchronous_alpha_override_updates_price_kzt(self) -> None:
        meta = GameMetadata(10, 10.0, 2500.0, 450.0, 500, 0.9, 1.0, True)
        vec = build_game_feature_vector(meta, alpha_override=0.6)
        self.assertAlmostEqual(vec["alpha"], 0.6)
        self.assertAlmostEqual(vec["price_kzt"], 0.6 * 10.0 * 450.0)

    def test_alpha_grid_scenarios_and_diagnostics(self) -> None:
        grid = build_alpha_grid(0.25, 1.25, 0.05)
        self.assertEqual(len(grid), 21)
        # Construct smooth unimodal proxy revenue R(alpha) = alpha * exp(-2.2 * alpha), peak at 1/2.2 ~= 0.4545
        p_c0 = np.exp(-2.2 * grid)
        p_c1 = 0.5 * np.exp(-2.2 * grid)
        p_bar = compute_weighted_curve(np.vstack([p_c0, p_c1]), np.array([0.6, 0.4]))
        rec = compute_alpha_scenarios(grid, p_bar, reach_revenue_tolerance_eps=0.05)

        self.assertTrue(rec.is_monotone_nonincreasing)
        self.assertAlmostEqual(rec.alpha_rev, 0.45, places=2)
        self.assertLessEqual(rec.alpha_reach, rec.alpha_rev)
        self.assertGreaterEqual(rec.alpha_reach, 0.25)

        self.assertEqual(diagnose_price_position(rec.alpha_mid, rec.alpha_reach, rec.alpha_rev)[0], "in_interval")
        self.assertEqual(diagnose_price_position(1.10, rec.alpha_reach, rec.alpha_rev)[0], "overpriced")
        self.assertEqual(diagnose_price_position(0.20, rec.alpha_reach, rec.alpha_rev)[0], "underpriced")

    def test_contour_1_and_2_metrics(self) -> None:
        y = np.array([0, 0, 1, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.3, 0.7, 0.9])
        self.assertAlmostEqual(roc_auc_score(y, p), 1.0)
        self.assertAlmostEqual(pr_auc_score(y, p), 1.0)
        self.assertAlmostEqual(accuracy_score(y, p, threshold=0.5), 1.0)
        self.assertAlmostEqual(f1_score(y, p, threshold=0.5), 1.0)
        opt_thr = find_optimal_f1_threshold(y, p)
        self.assertAlmostEqual(f1_score(y, p, threshold=opt_thr), 1.0)
        self.assertLess(brier_score(y, p), 0.05)
        self.assertGreater(brier_skill_score(y, p), 0.8)

        pids = np.array(["u1", "u1", "u1", "u2", "u2", "u2"])
        pt, lo, hi = player_block_bootstrap_ci(pids, y, p, brier_score, n_boot=50, seed=42)
        self.assertLessEqual(lo, pt)
        self.assertLessEqual(pt, hi)

        c2 = evaluate_contour_2([0.5, 0.9, 0.2], [0.4, 0.4, 0.4], [0.7, 0.7, 0.7])
        self.assertAlmostEqual(c2.in_interval_share, 1.0 / 3.0)
        self.assertAlmostEqual(c2.overpriced_share, 1.0 / 3.0)
        self.assertAlmostEqual(c2.underpriced_share, 1.0 / 3.0)


class TestSQLiteCache(unittest.TestCase):
    def test_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cache.sqlite"
            with SteamCacheDB(db_path) as db:
                db.upsert_player_summaries(
                    [{"steamid": "76561198000000001", "communityvisibilitystate": 3, "loccountrycode": "KZ"}]
                )
                self.assertEqual(db.existing_summary_ids(["76561198000000001", "999"]), {"76561198000000001"})
                db.upsert_owned_games("76561198000000001", True, [{"appid": 730, "playtime_forever": 120}])
                self.assertTrue(db.has_owned_games_status("76561198000000001"))


if __name__ == "__main__":
    unittest.main()
