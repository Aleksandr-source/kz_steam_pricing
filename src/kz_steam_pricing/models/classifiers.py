"""Global, Global+Activity, and Cluster-aware LogReg, Monotone LightGBM & MLPClassifier models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


GAME_FEATURE_COLS_LOGREG = (
    "log_p_usd",
    "alpha",
    "log1p_reviews",
    "positive_ratio",
    "game_age_years",
    "is_indie",
    "hist_max_discount_pct",
    "in_bundles",
)

GAME_FEATURE_COLS_LGBM = GAME_FEATURE_COLS_LOGREG + ("price_kzt",)
GAME_FEATURE_COLS_MLP = GAME_FEATURE_COLS_LGBM


def build_logreg_design_matrix(
    game_df: Any,
    n_clusters: int,
    cluster_ids: np.ndarray | None = None,
    activity_col: np.ndarray | None = None,
    include_cluster_alpha_interaction: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Construct design matrix for LogReg variants without collinear price_kzt."""
    cols = list(GAME_FEATURE_COLS_LOGREG)
    blocks = [game_df[cols].to_numpy(dtype=np.float64)]
    names = list(cols)

    if activity_col is not None:
        blocks.append(np.asarray(activity_col, dtype=np.float64)[:, None])
        names.append("log1p_n_cal_paid")

    if cluster_ids is not None:
        cids = np.asarray(cluster_ids, dtype=np.int64)
        alpha_vec = game_df["alpha"].to_numpy(dtype=np.float64)
        # Drop cluster 0 as reference category for identifiable intercept and slope shifts.
        for c in range(1, n_clusters):
            ind = (cids == c).astype(np.float64)
            blocks.append(ind[:, None])
            names.append(f"cluster_{c}")
            if include_cluster_alpha_interaction:
                blocks.append((ind * alpha_vec)[:, None])
                names.append(f"cluster_{c}_x_alpha")

    return np.hstack(blocks), names


def build_mlp_design_matrix(
    game_df: Any,
    n_clusters: int,
    cluster_ids: np.ndarray | None = None,
    activity_col: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Construct numeric design matrix for MLPClassifier with symmetric cluster one-hot indicators."""
    cols = list(GAME_FEATURE_COLS_MLP)
    blocks = [game_df[cols].to_numpy(dtype=np.float64)]
    names = list(cols)

    if activity_col is not None:
        blocks.append(np.asarray(activity_col, dtype=np.float64)[:, None])
        names.append("log1p_n_cal_paid")

    if cluster_ids is not None:
        cids = np.asarray(cluster_ids, dtype=np.int64)
        for c in range(n_clusters):
            ind = (cids == c).astype(np.float64)
            blocks.append(ind[:, None])
            names.append(f"cluster_{c}")

    return np.hstack(blocks), names


@dataclass
class FittedClassifier:
    """Wrapper holding fitted estimator, scaler (if linear), and feature metadata."""

    name: str
    estimator: Any
    feature_names: list[str]
    scaler: Any | None = None

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_in = self.scaler.transform(x) if self.scaler is not None else x
        return self.estimator.predict_proba(x_in)[:, 1]


def fit_logreg_variant(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    c_reg: float = 1.0,
    max_iter: int = 1000,
    seed: int = 42,
) -> FittedClassifier:
    """Fit L2-regularized Logistic Regression with standardization."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)
    clf = LogisticRegression(C=c_reg, max_iter=max_iter, random_state=seed)
    clf.fit(x_scaled, y_train)
    return FittedClassifier(name=name, estimator=clf, feature_names=feature_names, scaler=scaler)


def fit_lgbm_variant(
    name: str,
    x_train: Any,
    y_train: np.ndarray,
    categorical_features: list[str] | None = None,
    enforce_monotone_price: bool = True,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> FittedClassifier:
    """Fit LightGBM binary classifier with optional non-increasing price/alpha monotonicity."""
    import lightgbm as lgb

    feature_names = list(x_train.columns)
    monotone = []
    for col in feature_names:
        if enforce_monotone_price and col in ("alpha", "price_kzt"):
            monotone.append(-1)
        else:
            monotone.append(0)

    cfg = dict(params or {})
    model = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=cfg.get("learning_rate", 0.05),
        num_leaves=cfg.get("num_leaves", 31),
        n_estimators=cfg.get("n_estimators", 300),
        min_child_samples=cfg.get("min_child_samples", 100),
        subsample=cfg.get("subsample", 0.8),
        colsample_bytree=cfg.get("colsample_bytree", 0.8),
        monotone_constraints=monotone if enforce_monotone_price else None,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        x_train,
        y_train,
        categorical_feature=categorical_features or "auto",
    )
    return FittedClassifier(name=name, estimator=model, feature_names=feature_names)


def fit_mlp_variant(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    hidden_layer_sizes: Sequence[int] = (64, 32),
    activation: str = "relu",
    early_stopping: bool = True,
    max_iter: int = 500,
    seed: int = 42,
) -> FittedClassifier:
    """Fit MLPClassifier neural network wrapped in sklearn Pipeline with StandardScaler."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # Ensure early_stopping does not fail on tiny toy splits with fewer than 2 minority samples in val.
    y_arr = np.asarray(y_train, dtype=np.int64)
    min_class_count = int(min(np.sum(y_arr == 0), np.sum(y_arr == 1)))
    use_early_stopping = bool(early_stopping and min_class_count >= 20)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=tuple(int(h) for h in hidden_layer_sizes),
                    activation=str(activation),
                    early_stopping=use_early_stopping,
                    max_iter=int(max_iter),
                    random_state=int(seed),
                ),
            ),
        ]
    )
    pipeline.fit(np.asarray(x_train, dtype=np.float64), y_arr)
    return FittedClassifier(name=name, estimator=pipeline, feature_names=list(feature_names), scaler=None)
