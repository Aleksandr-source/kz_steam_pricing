"""Full end-to-end experiment runner enforcing leakage control and Contour 1 & 2 protocols."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2

from kz_steam_pricing.config import ExperimentConfig
from kz_steam_pricing.eval.metrics import (
    accuracy_score,
    brier_score,
    brier_skill_score,
    evaluate_contour_2,
    f1_score,
    find_optimal_f1_threshold,
    log_loss,
    player_block_bootstrap_multi_ci,
    pr_auc_score,
    roc_auc_score,
)
from kz_steam_pricing.features.build_features import (
    CLUSTERING_FEATURE_NAMES,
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
from kz_steam_pricing.models.classifiers import (
    GAME_FEATURE_COLS_LGBM,
    build_logreg_design_matrix,
    build_mlp_design_matrix,
    fit_lgbm_variant,
    fit_logreg_variant,
    fit_mlp_variant,
)
from kz_steam_pricing.models.segmentation import (
    SegmentationModel,
    fit_kmeans_on_train_calibration,
)
from kz_steam_pricing.pricing.alpha_grid import (
    build_alpha_grid,
    compute_alpha_scenarios,
    compute_weighted_curve,
)
from kz_steam_pricing.publish.export_artifacts import build_model_comparison_frame


def _build_pairwise_frame(
    players: Sequence[PlayerRecord],
    game_appids: Sequence[int],
    game_meta: Mapping[int, GameMetadata],
    cluster_by_sid: Mapping[str, int],
    activity_by_sid: Mapping[str, float],
    playtime_threshold_min: int = 0,
) -> pd.DataFrame:
    """Build full player x game matrix without negative downsampling."""
    base_game_rows = {aid: build_game_feature_vector(game_meta[aid]) for aid in game_appids}
    ordered_aids = list(game_appids)
    n_games = len(ordered_aids)
    n_players = len(players)

    game_df = pd.DataFrame([base_game_rows[aid] for aid in ordered_aids])
    repeated_games = pd.concat([game_df] * n_players, ignore_index=True)

    steamids_col: list[str] = []
    appids_col: list[int] = []
    cluster_col: list[int] = []
    activity_col: list[float] = []
    labels: list[int] = []

    for p in players:
        cid = cluster_by_sid[p.steamid]
        act = activity_by_sid[p.steamid]
        owned = p.owned_playtime_by_appid
        steamids_col.extend([p.steamid] * n_games)
        appids_col.extend(ordered_aids)
        cluster_col.extend([cid] * n_games)
        activity_col.extend([act] * n_games)
        for aid in ordered_aids:
            pt = owned.get(aid, -1)
            is_engaged = int(pt > 0) if playtime_threshold_min == 0 else int(pt >= playtime_threshold_min)
            labels.append(is_engaged)

    repeated_games["steamid"] = steamids_col
    repeated_games["appid"] = appids_col
    repeated_games["cluster_id"] = pd.Series(cluster_col, dtype="category")
    repeated_games["log1p_n_cal_paid"] = np.asarray(activity_col, dtype=np.float64)
    repeated_games["y"] = np.asarray(labels, dtype=np.int64)
    return repeated_games


def _evaluate_predictions(
    name: str,
    model_family: str,
    player_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    decision_threshold: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    cis = player_block_bootstrap_multi_ci(
        player_ids,
        y_true,
        y_prob,
        {
            "roc": roc_auc_score,
            "pr": pr_auc_score,
            "brier": brier_score,
        },
        n_boot=n_boot,
        seed=seed,
    )
    roc, roc_lo, roc_hi = cis["roc"]
    pr, pr_lo, pr_hi = cis["pr"]
    bs, bs_lo, bs_hi = cis["brier"]
    return {
        "model": name,
        "model_family": model_family,
        "accuracy": accuracy_score(y_true, y_prob, threshold=0.5),
        "f1_score": f1_score(y_true, y_prob, threshold=decision_threshold),
        "decision_threshold": float(decision_threshold),
        "roc_auc": roc,
        "roc_auc_ci95": [roc_lo, roc_hi],
        "pr_auc": pr,
        "pr_auc_ci95": [pr_lo, pr_hi],
        "brier_score": bs,
        "brier_score_ci95": [bs_lo, bs_hi],
        "brier_skill_score": brier_skill_score(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob),
        "base_rate": float(np.mean(y_true)),
    }


def _extract_logreg_cluster_slopes(model: Any, n_clusters: int) -> dict[str, float]:
    """Recover unstandardized alpha slopes (gamma_0 + gamma_c) per cluster from LogReg."""
    clf = model.estimator
    scaler = model.scaler
    raw_coefs = clf.coef_[0] / scaler.scale_
    coef_map = dict(zip(model.feature_names, raw_coefs))
    base_slope = float(coef_map["alpha"])
    slopes = {"cluster_0": base_slope}
    for c in range(1, n_clusters):
        slopes[f"cluster_{c}"] = base_slope + float(coef_map.get(f"cluster_{c}_x_alpha", 0.0))
    return slopes


def _build_cluster_mapping(
    cluster_profiles: pd.DataFrame,
    cluster_slopes: Mapping[str, float],
) -> dict[int, dict[str, Any]]:
    """Assign interpretable segment titles and summary stats to each K-Means cluster."""
    df = cluster_profiles.sort_values("cluster_id").reset_index(drop=True)
    n = len(df)
    used_labels: set[str] = set()

    # Rank clusters by key behavioral dimensions to assign meaningful non-overlapping labels.
    usd_rank = df["median_cal_usd"].rank(ascending=False).to_dict()
    f2p_rank = df["f2p_playtime_share"].rank(ascending=False).to_dict()
    act_rank = df["log1p_n_cal_paid"].rank(ascending=False).to_dict()
    indie_rank = df["cal_indie_share"].rank(ascending=False).to_dict()

    mapping: dict[int, dict[str, Any]] = {}
    for idx, row in df.iterrows():
        cid = int(row["cluster_id"])
        if usd_rank[idx] == 1 and "AAA / Core-игроки (высокий чек)" not in used_labels:
            label = "AAA / Core-игроки (высокий чек)"
        elif f2p_rank[idx] == 1 and "F2P-гибридная аудитория" not in used_labels:
            label = "F2P-гибридная аудитория"
        elif act_rank[idx] == 1 and "Активные коллекционеры (Mid-Core)" not in used_labels:
            label = "Активные коллекционеры (Mid-Core)"
        elif indie_rank[idx] == 1 and "Инди / Mid-Core аудитория" not in used_labels:
            label = "Инди / Mid-Core аудитория"
        elif n >= 4 and "Бюджетный / казуальный сегмент" not in used_labels:
            label = "Бюджетный / казуальный сегмент"
        else:
            label = f"Поведенческий сегмент {cid}"
        used_labels.add(label)

        mapping[cid] = {
            "cluster_id": cid,
            "label": label,
            "weight": float(row["weight"]),
            "alpha_slope": float(cluster_slopes.get(f"cluster_{cid}", 0.0)),
            "median_cal_usd": float(row["median_cal_usd"]),
            "median_cal_alpha": float(row["median_cal_alpha"]),
            "f2p_playtime_share": float(row["f2p_playtime_share"]),
            "cal_indie_share": float(row["cal_indie_share"]),
            "log1p_n_cal_paid": float(row["log1p_n_cal_paid"]),
        }
    return mapping


def _run_contour_1_suite(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_clusters: int,
    cfg: ExperimentConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any], Any, Any, Any]:
    """Train and evaluate Global, Global+Activity, and Cluster-aware LogReg, LightGBM & MLPClassifier."""
    y_tr = train_df["y"].to_numpy(dtype=np.int64)
    y_te = test_df["y"].to_numpy(dtype=np.int64)
    pids_te = test_df["steamid"].to_numpy()
    seed = cfg.random_seed
    n_boot = int(cfg.raw["evaluation"]["bootstrap_iterations"])
    lr_cfg = cfg.raw["models"]["logreg"]
    lgbm_cfg = cfg.raw["models"]["lightgbm"]
    mlp_cfg = cfg.raw["models"].get("mlp", {})

    c_tr = train_df["cluster_id"].cat.codes.to_numpy()
    c_te = test_df["cluster_id"].cat.codes.to_numpy()
    act_tr = train_df["log1p_n_cal_paid"].to_numpy()
    act_te = test_df["log1p_n_cal_paid"].to_numpy()

    results: list[dict[str, Any]] = []

    def _eval(model: Any, family: str, x_tr_in: Any, x_te_in: Any) -> np.ndarray:
        p_tr = model.predict_proba(x_tr_in)
        p_te = model.predict_proba(x_te_in)
        thr = find_optimal_f1_threshold(y_tr, p_tr)
        results.append(
            _evaluate_predictions(
                name=model.name,
                model_family=family,
                player_ids=pids_te,
                y_true=y_te,
                y_prob=p_te,
                decision_threshold=thr,
                n_boot=n_boot,
                seed=seed,
            )
        )
        return p_tr

    # 1) LogReg variants
    x_lr_g_tr, n_lr_g = build_logreg_design_matrix(train_df, n_clusters)
    x_lr_g_te, _ = build_logreg_design_matrix(test_df, n_clusters)
    m_lr_g = fit_logreg_variant("Global LogReg", x_lr_g_tr, y_tr, n_lr_g, lr_cfg["c_reg"], lr_cfg["max_iter"], seed)
    _eval(m_lr_g, "Linear (LogReg)", x_lr_g_tr, x_lr_g_te)

    x_lr_a_tr, n_lr_a = build_logreg_design_matrix(train_df, n_clusters, activity_col=act_tr)
    x_lr_a_te, _ = build_logreg_design_matrix(test_df, n_clusters, activity_col=act_te)
    m_lr_a = fit_logreg_variant("Global+Activity LogReg", x_lr_a_tr, y_tr, n_lr_a, lr_cfg["c_reg"], lr_cfg["max_iter"], seed)
    _eval(m_lr_a, "Linear (LogReg)", x_lr_a_tr, x_lr_a_te)

    x_lr_ci_tr, n_lr_ci = build_logreg_design_matrix(train_df, n_clusters, cluster_ids=c_tr, include_cluster_alpha_interaction=False)
    x_lr_ci_te, _ = build_logreg_design_matrix(test_df, n_clusters, cluster_ids=c_te, include_cluster_alpha_interaction=False)
    m_lr_ci = fit_logreg_variant("Cluster Intercept LogReg", x_lr_ci_tr, y_tr, n_lr_ci, lr_cfg["c_reg"], lr_cfg["max_iter"], seed)
    p_lr_ci_tr = _eval(m_lr_ci, "Linear (LogReg)", x_lr_ci_tr, x_lr_ci_te)

    x_lr_ca_tr, n_lr_ca = build_logreg_design_matrix(train_df, n_clusters, cluster_ids=c_tr, include_cluster_alpha_interaction=True)
    x_lr_ca_te, _ = build_logreg_design_matrix(test_df, n_clusters, cluster_ids=c_te, include_cluster_alpha_interaction=True)
    m_lr_ca = fit_logreg_variant("Cluster×Alpha LogReg", x_lr_ca_tr, y_tr, n_lr_ca, lr_cfg["c_reg"], lr_cfg["max_iter"], seed)
    p_lr_ca_tr = _eval(m_lr_ca, "Linear (LogReg)", x_lr_ca_tr, x_lr_ca_te)

    x_lr_aca_tr, n_lr_aca = build_logreg_design_matrix(
        train_df, n_clusters, cluster_ids=c_tr, activity_col=act_tr, include_cluster_alpha_interaction=True
    )
    x_lr_aca_te, _ = build_logreg_design_matrix(
        test_df, n_clusters, cluster_ids=c_te, activity_col=act_te, include_cluster_alpha_interaction=True
    )
    m_lr_aca = fit_logreg_variant("Activity+Cluster×Alpha LogReg", x_lr_aca_tr, y_tr, n_lr_aca, lr_cfg["c_reg"], lr_cfg["max_iter"], seed)
    _eval(m_lr_aca, "Linear (LogReg)", x_lr_aca_tr, x_lr_aca_te)

    # Nested LRT on train log-likelihoods: Cluster Intercept vs Cluster x Alpha.
    ll_ci = -len(y_tr) * log_loss(y_tr, p_lr_ci_tr)
    ll_ca = -len(y_tr) * log_loss(y_tr, p_lr_ca_tr)
    lr_stat = max(0.0, 2.0 * (ll_ca - ll_ci))
    df_diff = max(1, n_clusters - 1)
    lrt_info = {
        "lrt_stat": float(lr_stat),
        "df": int(df_diff),
        "p_value": float(chi2.sf(lr_stat, df_diff)),
        "cluster_alpha_slopes": _extract_logreg_cluster_slopes(m_lr_ca, n_clusters),
    }

    # 2) LightGBM variants
    base_cols = list(GAME_FEATURE_COLS_LGBM)
    mono_flag = bool(lgbm_cfg["enforce_monotone_price"])

    m_lgb_g = fit_lgbm_variant("Global LightGBM", train_df[base_cols], y_tr, enforce_monotone_price=mono_flag, params=lgbm_cfg, seed=seed)
    _eval(m_lgb_g, "Gradient Boosting (LightGBM)", train_df[base_cols], test_df[base_cols])

    act_cols = base_cols + ["log1p_n_cal_paid"]
    m_lgb_a = fit_lgbm_variant("Global+Activity LightGBM", train_df[act_cols], y_tr, enforce_monotone_price=mono_flag, params=lgbm_cfg, seed=seed)
    _eval(m_lgb_a, "Gradient Boosting (LightGBM)", train_df[act_cols], test_df[act_cols])

    clus_cols = base_cols + ["cluster_id"]
    m_lgb_c_mono = fit_lgbm_variant(
        "Cluster LightGBM (Monotone)",
        train_df[clus_cols],
        y_tr,
        categorical_features=["cluster_id"],
        enforce_monotone_price=True,
        params=lgbm_cfg,
        seed=seed,
    )
    _eval(m_lgb_c_mono, "Gradient Boosting (LightGBM)", train_df[clus_cols], test_df[clus_cols])

    act_clus_cols = base_cols + ["log1p_n_cal_paid", "cluster_id"]
    m_lgb_ac_mono = fit_lgbm_variant(
        "Activity+Cluster LightGBM (Monotone)",
        train_df[act_clus_cols],
        y_tr,
        categorical_features=["cluster_id"],
        enforce_monotone_price=True,
        params=lgbm_cfg,
        seed=seed,
    )
    _eval(m_lgb_ac_mono, "Gradient Boosting (LightGBM)", train_df[act_clus_cols], test_df[act_clus_cols])

    m_lgb_c_free = fit_lgbm_variant(
        "Cluster LightGBM (Unconstrained)",
        train_df[clus_cols],
        y_tr,
        categorical_features=["cluster_id"],
        enforce_monotone_price=False,
        params=lgbm_cfg,
        seed=seed,
    )
    _eval(m_lgb_c_free, "Gradient Boosting (LightGBM)", train_df[clus_cols], test_df[clus_cols])

    # 3) Neural Network (MLPClassifier in StandardScaler Pipeline)
    hidden_layers = tuple(int(h) for h in mlp_cfg.get("hidden_layer_sizes", (64, 32)))
    activation = str(mlp_cfg.get("activation", "relu"))
    early_stopping = bool(mlp_cfg.get("early_stopping", True))
    max_iter = int(mlp_cfg.get("max_iter", 500))

    x_mlp_c_tr, n_mlp_c = build_mlp_design_matrix(train_df, n_clusters, cluster_ids=c_tr)
    x_mlp_c_te, _ = build_mlp_design_matrix(test_df, n_clusters, cluster_ids=c_te)
    m_mlp_c = fit_mlp_variant(
        "Cluster MLPClassifier",
        x_mlp_c_tr,
        y_tr,
        n_mlp_c,
        hidden_layer_sizes=hidden_layers,
        activation=activation,
        early_stopping=early_stopping,
        max_iter=max_iter,
        seed=seed,
    )
    _eval(m_mlp_c, "Neural Network (MLP)", x_mlp_c_tr, x_mlp_c_te)

    x_mlp_ac_tr, n_mlp_ac = build_mlp_design_matrix(train_df, n_clusters, cluster_ids=c_tr, activity_col=act_tr)
    x_mlp_ac_te, _ = build_mlp_design_matrix(test_df, n_clusters, cluster_ids=c_te, activity_col=act_te)
    m_mlp_ac = fit_mlp_variant(
        "Activity+Cluster MLPClassifier",
        x_mlp_ac_tr,
        y_tr,
        n_mlp_ac,
        hidden_layer_sizes=hidden_layers,
        activation=activation,
        early_stopping=early_stopping,
        max_iter=max_iter,
        seed=seed,
    )
    _eval(m_mlp_ac, "Neural Network (MLP)", x_mlp_ac_tr, x_mlp_ac_te)

    return results, lrt_info, m_lgb_c_mono, m_mlp_c, m_mlp_ac


def _run_alpha_grid_contour_2(
    model_lgb_cluster: Any,
    seg: SegmentationModel,
    target_test_appids: Sequence[int],
    game_meta: Mapping[int, GameMetadata],
    steamworks_alpha_fn: Callable[[float], float],
    cfg: ExperimentConfig,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]], np.ndarray]:
    """Sweep alpha grid across target_test games and compare Model vs Steamworks vs Direct USD."""
    grid_cfg = cfg.raw["pricing_grid"]
    alpha_grid = build_alpha_grid(
        float(grid_cfg["alpha_min"]),
        float(grid_cfg["alpha_max"]),
        float(grid_cfg["alpha_step"]),
    )
    eps = float(grid_cfg["reach_revenue_tolerance_eps"])
    n_clusters = seg.k
    n_alphas = len(alpha_grid)

    rows: list[dict[str, Any]] = []
    ordered_aids = sorted(target_test_appids)
    for aid in ordered_aids:
        meta = game_meta[aid]
        for cid in range(n_clusters):
            for a_val in alpha_grid:
                vec = build_game_feature_vector(meta, alpha_override=float(a_val))
                vec["cluster_id"] = cid
                rows.append(vec)

    grid_df = pd.DataFrame(rows)
    grid_df["cluster_id"] = grid_df["cluster_id"].astype("category")
    preds = model_lgb_cluster.predict_proba(grid_df[model_lgb_cluster.feature_names])
    preds_3d = preds.reshape(len(ordered_aids), n_clusters, n_alphas)

    rec_rows: list[dict[str, Any]] = []
    sample_curves: list[dict[str, Any]] = []
    for idx, aid in enumerate(ordered_aids):
        meta = game_meta[aid]
        p_bar = compute_weighted_curve(preds_3d[idx], seg.cluster_weights)
        rec = compute_alpha_scenarios(alpha_grid, p_bar, reach_revenue_tolerance_eps=eps)
        sw_alpha = float(steamworks_alpha_fn(meta.price_usd))
        price_kzt_rec = max(100, int(round((rec.alpha_mid * meta.price_usd * meta.fx_kzt_per_usd) / 100.0) * 100))
        rec_rows.append(
            {
                "appid": aid,
                "name": meta.name or f"App {aid}",
                "price_usd": meta.price_usd,
                "price_kzt_obs": meta.price_kzt,
                "price_kzt_rec": price_kzt_rec,
                "alpha_obs": meta.alpha,
                "alpha_steamworks": sw_alpha,
                "alpha_direct_usd": 1.0,
                "alpha_reach": rec.alpha_reach,
                "alpha_rev": rec.alpha_rev,
                "alpha_mid": rec.alpha_mid,
                "compromise_width": rec.compromise_width,
                "is_monotone_nonincreasing": rec.is_monotone_nonincreasing,
                "hits_left_bound": rec.hits_left_bound,
                "hits_right_bound": rec.hits_right_bound,
            }
        )
        if idx < 3:
            sample_curves.append(
                {
                    "appid": aid,
                    "name": meta.name or f"App {aid}",
                    "price_usd": meta.price_usd,
                    "alpha_obs": meta.alpha,
                    "alpha_steamworks": sw_alpha,
                    "alpha_grid": alpha_grid.tolist(),
                    "p_bar": p_bar.tolist(),
                    "proxy_revenue": (alpha_grid * p_bar).tolist(),
                    "cluster_curves": preds_3d[idx].tolist(),
                    "alpha_reach": rec.alpha_reach,
                    "alpha_rev": rec.alpha_rev,
                }
            )

    rec_df = pd.DataFrame(rec_rows)
    m_c2 = evaluate_contour_2(rec_df["alpha_obs"], rec_df["alpha_reach"], rec_df["alpha_rev"])
    sw_c2 = evaluate_contour_2(rec_df["alpha_obs"], rec_df["alpha_steamworks"], rec_df["alpha_steamworks"])
    usd_c2 = evaluate_contour_2(rec_df["alpha_obs"], rec_df["alpha_direct_usd"], rec_df["alpha_direct_usd"])

    contour_2_summary = {
        "model_interval": vars(m_c2),
        "steamworks_point": vars(sw_c2),
        "direct_usd_point": vars(usd_c2),
        "monotone_curve_share": float(rec_df["is_monotone_nonincreasing"].mean()),
        "mean_compromise_width": float(rec_df["compromise_width"].mean()),
    }
    return rec_df, contour_2_summary, sample_curves, alpha_grid


def run_experiment_pipeline(
    games: Sequence[GameRecord],
    game_meta: Mapping[int, GameMetadata],
    players: Sequence[PlayerRecord],
    locality_proxies: Mapping[str, Mapping[str, float]],
    steamworks_alpha_fn: Callable[[float], float],
    cfg: ExperimentConfig,
    output_dir: str | Path,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Run full 3-way split, segmentation, Contour 1 & 2, MLP bundle save, ablation, and sensitivity."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits_cfg = cfg.raw["splits"]
    elig_cfg = cfg.raw["eligibility"]

    game_split = split_games_three_way(
        games,
        calibration_ratio=float(splits_cfg["game_calibration_ratio"]),
        target_train_ratio=float(splits_cfg["game_target_train_ratio"]),
        target_test_ratio=float(splits_cfg["game_target_test_ratio"]),
        seed=cfg.random_seed,
    )
    eligible_players = filter_eligible_players_on_calibration(
        players,
        calibration_paid_appids=game_split.calibration,
        required_country=str(elig_cfg["require_country_code"]),
        min_cal_paid_games=int(elig_cfg["min_cal_paid_games"]),
        require_total_playtime_gt=int(elig_cfg["require_total_playtime_gt"]),
    )
    train_sids, test_sids = split_players_two_way(
        [p.steamid for p in eligible_players],
        train_ratio=float(splits_cfg["player_train_ratio"]),
        seed=cfg.random_seed,
    )
    train_players = [p for p in eligible_players if p.steamid in train_sids]
    test_players = [p for p in eligible_players if p.steamid in test_sids]

    cal_meta = {aid: game_meta[aid] for aid in game_split.calibration if aid in game_meta}
    tr_ids_vec, x_cal_tr = compute_player_calibration_features(
        train_players, cal_meta, game_split.f2p_calibration_only
    )
    te_ids_vec, x_cal_te = compute_player_calibration_features(
        test_players, cal_meta, game_split.f2p_calibration_only
    )

    seg_cfg = cfg.raw["clustering"]
    seg = fit_kmeans_on_train_calibration(
        x_cal_tr,
        k_candidates=seg_cfg["k_candidates"],
        min_cluster_weight=float(seg_cfg["min_cluster_weight"]),
        seed=cfg.random_seed,
    )
    tr_clusters = seg.transform(x_cal_tr)
    te_clusters = seg.transform(x_cal_te)

    cluster_by_sid = {
        **dict(zip(tr_ids_vec, tr_clusters.tolist())),
        **dict(zip(te_ids_vec, te_clusters.tolist())),
    }
    activity_by_sid = {
        **dict(zip(tr_ids_vec, x_cal_tr[:, 0].tolist())),
        **dict(zip(te_ids_vec, x_cal_te[:, 0].tolist())),
    }

    # Export cluster summary on train_players.
    cal_df = pd.DataFrame(x_cal_tr, columns=list(CLUSTERING_FEATURE_NAMES))
    cal_df["cluster_id"] = tr_clusters
    cluster_profiles = cal_df.groupby("cluster_id").mean().reset_index()
    cluster_profiles["weight"] = [float(seg.cluster_weights[int(c)]) for c in cluster_profiles["cluster_id"]]
    cluster_profiles.to_csv(out / "cluster_profiles.csv", index=False)

    t_train_aids = sorted(aid for aid in game_split.target_train if aid in game_meta)
    t_test_aids = sorted(aid for aid in game_split.target_test if aid in game_meta)

    train_df = _build_pairwise_frame(train_players, t_train_aids, game_meta, cluster_by_sid, activity_by_sid, 0)
    test_df = _build_pairwise_frame(test_players, t_test_aids, game_meta, cluster_by_sid, activity_by_sid, 0)

    contour1_rows, lrt_info, m_lgb_c_mono, m_mlp_c, m_mlp_ac = _run_contour_1_suite(
        train_df, test_df, seg.k, cfg
    )
    pd.DataFrame(contour1_rows).to_csv(out / "contour1_table.csv", index=False)
    build_model_comparison_frame(contour1_rows).to_csv(out / "model_comparison.csv", index=False)

    rec_df, contour2_summary, sample_curves, alpha_grid = _run_alpha_grid_contour_2(
        m_lgb_c_mono, seg, t_test_aids, game_meta, steamworks_alpha_fn, cfg
    )
    rec_df.to_csv(out / "alpha_recommendations.csv", index=False)

    # Save trained neural network bundle (Pipeline + feature metadata + segment mapping + defaults) for live UI inference.
    cluster_mapping = _build_cluster_mapping(cluster_profiles, lrt_info["cluster_alpha_slopes"])
    row_by_name = {row["model"]: row for row in contour1_rows}
    mlp_cfg = cfg.raw["models"].get("mlp", {})
    mlp_estimator = m_mlp_c.estimator.named_steps["mlp"]
    grid_cfg = cfg.raw["pricing_grid"]

    train_meta_list = [game_meta[aid] for aid in t_train_aids]
    defaults = {
        "price_usd": float(np.median([m.price_usd for m in train_meta_list])) if train_meta_list else 19.99,
        "reviews_total": int(np.median([m.reviews_total for m in train_meta_list])) if train_meta_list else 5000,
        "positive_ratio": float(np.median([m.positive_ratio for m in train_meta_list])) if train_meta_list else 0.85,
        "game_age_years": float(np.median([m.game_age_years for m in train_meta_list])) if train_meta_list else 1.0,
        "is_indie": bool(np.mean([1.0 if m.is_indie else 0.0 for m in train_meta_list]) >= 0.5) if train_meta_list else False,
        "hist_max_discount_pct": float(np.median([m.hist_max_discount_pct for m in train_meta_list])) if train_meta_list else 0.30,
        "in_bundles": False,
        "log1p_n_cal_paid": float(np.median(x_cal_tr[:, 0])) if len(x_cal_tr) > 0 else 2.5,
    }

    mlp_architecture = {
        "hidden_layer_sizes": [int(h) for h in mlp_cfg.get("hidden_layer_sizes", (64, 32))],
        "activation": str(mlp_cfg.get("activation", "relu")),
        "early_stopping": bool(mlp_cfg.get("early_stopping", True)),
        "max_iter": int(mlp_cfg.get("max_iter", 500)),
        "random_state": int(cfg.random_seed),
        "n_iter_": int(getattr(mlp_estimator, "n_iter_", 0)),
        "n_layers_": int(getattr(mlp_estimator, "n_layers_", 4)),
    }

    mlp_bundle = {
        "model_name": m_mlp_c.name,
        "pipeline": m_mlp_c.estimator,
        "feature_names": list(m_mlp_c.feature_names),
        "n_clusters": int(seg.k),
        "cluster_weights": seg.cluster_weights.tolist(),
        "cluster_mapping": cluster_mapping,
        "alpha_grid": alpha_grid.tolist(),
        "alpha_grid_config": {
            "alpha_min": float(grid_cfg["alpha_min"]),
            "alpha_max": float(grid_cfg["alpha_max"]),
            "alpha_step": float(grid_cfg["alpha_step"]),
            "reach_revenue_tolerance_eps": float(grid_cfg["reach_revenue_tolerance_eps"]),
        },
        "fx_kzt_per_usd": float(cfg.fx_kzt_per_usd),
        "defaults": defaults,
        "architecture": mlp_architecture,
        "metrics": row_by_name[m_mlp_c.name],
        "activity_mlp_metrics": row_by_name[m_mlp_ac.name],
        "is_synthetic_demo": bool(is_synthetic),
    }
    bundle_path = out / "mlp_model_bundle.joblib"
    joblib.dump(mlp_bundle, bundle_path)

    # Ablation: playtime >= 60 min threshold.
    ablation_pt = int(cfg.raw["evaluation"]["ablation_playtime_thresholds_min"][-1])
    train_df_ab = _build_pairwise_frame(train_players, t_train_aids, game_meta, cluster_by_sid, activity_by_sid, ablation_pt)
    test_df_ab = _build_pairwise_frame(test_players, t_test_aids, game_meta, cluster_by_sid, activity_by_sid, ablation_pt)
    ablation_rows, _, _, _, _ = _run_contour_1_suite(train_df_ab, test_df_ab, seg.k, cfg)

    # Sensitivity: verified KZ locality proxy subset.
    kz_min = float(cfg.raw["evaluation"]["sensitivity_kz_friend_share_min"])
    strict_sids = {
        p.steamid
        for p in eligible_players
        if locality_proxies.get(p.steamid, {}).get("has_kz_city", 0.0) >= 1.0
        or locality_proxies.get(p.steamid, {}).get("kz_friend_share", 0.0) >= kz_min
    }
    train_strict = train_df[train_df["steamid"].isin(strict_sids)].reset_index(drop=True)
    test_strict = test_df[test_df["steamid"].isin(strict_sids)].reset_index(drop=True)
    sensitivity_rows, _, _, _, _ = _run_contour_1_suite(train_strict, test_strict, seg.k, cfg)

    summary = {
        "is_synthetic_demo": is_synthetic,
        "counts": {
            "raw_players": len(players),
            "eligible_players": len(eligible_players),
            "train_players": len(train_players),
            "test_players": len(test_players),
            "strict_kz_players": len(strict_sids),
            "calibration_paid_games": len(cal_meta),
            "target_train_games": len(t_train_aids),
            "target_test_games": len(t_test_aids),
            "f2p_games": len(game_split.f2p_calibration_only),
            "excluded_giveaways": len(game_split.excluded_giveaways),
        },
        "segmentation": {
            "k": seg.k,
            "silhouette_train": seg.silhouette_train,
            "cluster_weights": seg.cluster_weights.tolist(),
            "cluster_mapping": {str(k): v for k, v in cluster_mapping.items()},
        },
        "mlp_summary": {
            "bundle_file": bundle_path.name,
            "inference_model": m_mlp_c.name,
            "activity_model": m_mlp_ac.name,
            "architecture": mlp_architecture,
            "metrics": row_by_name[m_mlp_c.name],
            "activity_metrics": row_by_name[m_mlp_ac.name],
        },
        "contour_1": contour1_rows,
        "logreg_lrt": lrt_info,
        "contour_2": contour2_summary,
        "ablation_playtime_ge_60": ablation_rows,
        "sensitivity_strict_kz": sensitivity_rows,
        "sample_curves": sample_curves,
    }
    with (out / "experiment_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary
