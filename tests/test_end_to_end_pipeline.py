"""End-to-end integration test on synthetic data verifying ML pipeline, MLP bundle, and PNG/CSV export."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from kz_steam_pricing.config import load_config
from kz_steam_pricing.pipeline.run_experiment import run_experiment_pipeline
from kz_steam_pricing.pipeline.synthetic import generate_synthetic_dataset
from kz_steam_pricing.pricing.inference import load_mlp_bundle, predict_game_pricing_with_mlp
from kz_steam_pricing.publish.export_artifacts import export_all_from_summary


def test_end_to_end_synthetic_pipeline_and_exports() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "config" / "experiment.yaml")
    # Use a compact synthetic scale in unit test so it runs in a few seconds.
    games, game_meta, players, proxies, sw_fn = generate_synthetic_dataset(
        seed=cfg.random_seed,
        n_players=360,
        n_paid_games=120,
        n_f2p_games=6,
        fx_kzt_per_usd=cfg.fx_kzt_per_usd,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        summary = run_experiment_pipeline(
            games=games,
            game_meta=game_meta,
            players=players,
            locality_proxies=proxies,
            steamworks_alpha_fn=sw_fn,
            cfg=cfg,
            output_dir=out_dir,
            is_synthetic=True,
        )
        assert summary["is_synthetic_demo"] is True
        assert summary["counts"]["eligible_players"] > 100
        assert summary["contour_2"]["monotone_curve_share"] == 1.0
        assert len(summary["contour_1"]) == 12

        model_names = {row["model"] for row in summary["contour_1"]}
        assert "Activity+Cluster×Alpha LogReg" in model_names
        assert "Activity+Cluster LightGBM (Monotone)" in model_names
        assert "Cluster MLPClassifier" in model_names
        assert "Activity+Cluster MLPClassifier" in model_names

        for row in summary["contour_1"]:
            assert 0.0 <= row["accuracy"] <= 1.0
            assert 0.0 <= row["f1_score"] <= 1.0

        # Verify model_comparison.csv
        comp_path = out_dir / "model_comparison.csv"
        assert comp_path.exists()
        comp_df = pd.read_csv(comp_path)
        assert len(comp_df) == 12
        assert {"model", "accuracy", "f1_score", "roc_auc", "pr_auc"}.issubset(comp_df.columns)

        # Verify mlp_model_bundle.joblib and live inference
        bundle_path = out_dir / "mlp_model_bundle.joblib"
        assert bundle_path.exists()
        bundle = load_mlp_bundle(bundle_path)
        pipe = bundle["pipeline"]
        assert isinstance(pipe, Pipeline)
        assert isinstance(pipe.named_steps["scaler"], StandardScaler)
        assert isinstance(pipe.named_steps["mlp"], MLPClassifier)
        assert pipe.named_steps["mlp"].hidden_layer_sizes == (64, 32)
        assert pipe.named_steps["mlp"].activation == "relu"
        assert pipe.named_steps["mlp"].max_iter == 500
        assert pipe.named_steps["mlp"].random_state == 42

        pred = predict_game_pricing_with_mlp(
            bundle=bundle,
            price_usd=29.99,
            is_indie=False,
            hist_max_discount_pct=0.30,
            steamworks_tiers_csv=repo_root / "data" / "reference" / "steamworks_kzt_tiers.csv",
        )
        assert pred["recommended_kzt"] >= 100
        assert 0.25 <= pred["alpha_optimal"] <= 1.25
        assert pred["steamworks_kzt"] > 0
        assert isinstance(pred["predicted_segment"], str) and len(pred["predicted_segment"]) > 0

        # Verify export_all_from_summary produces PNG/CSV/JSON and zero .docx files
        artifacts = export_all_from_summary(
            out_dir / "experiment_summary.json", out_dir
        )
        fig_path = artifacts["figure"]
        assert fig_path.exists() and fig_path.stat().st_size > 10_000
        assert list(out_dir.glob("*.docx")) == []
