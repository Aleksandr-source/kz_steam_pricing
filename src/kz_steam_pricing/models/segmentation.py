"""Train-only K-Means segmentation on calibration behavioral profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SegmentationModel:
    """Fitted scaler and K-Means centroids plus empirical train cluster shares."""

    k: int
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    centroids_scaled: np.ndarray
    cluster_weights: np.ndarray
    silhouette_train: float

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Assign cluster IDs to unseen players using frozen scaler and centroids."""
        x = np.asarray(features, dtype=np.float64)
        safe_scale = np.where(self.scaler_scale > 1e-12, self.scaler_scale, 1.0)
        x_scaled = (x - self.scaler_mean) / safe_scale
        dists = np.linalg.norm(
            x_scaled[:, None, :] - self.centroids_scaled[None, :, :], axis=2
        )
        return np.argmin(dists, axis=1).astype(np.int64)


def fit_kmeans_on_train_calibration(
    train_features: np.ndarray,
    k_candidates: Sequence[int] = (3, 4, 5, 6),
    min_cluster_weight: float = 0.05,
    seed: int = 42,
) -> SegmentationModel:
    """Select K by train Silhouette (subject to min_cluster_weight) and freeze centroids."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    x = np.asarray(train_features, dtype=np.float64)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    best_model: SegmentationModel | None = None
    best_score = -1.0

    for k in k_candidates:
        km = KMeans(n_clusters=int(k), n_init=20, random_state=seed)
        labels = km.fit_predict(x_scaled)
        counts = np.bincount(labels, minlength=int(k))
        weights = counts / len(labels)
        if np.any(weights < min_cluster_weight):
            continue
        score = float(silhouette_score(x_scaled, labels))
        if score > best_score:
            best_score = score
            best_model = SegmentationModel(
                k=int(k),
                scaler_mean=scaler.mean_.copy(),
                scaler_scale=scaler.scale_.copy(),
                centroids_scaled=km.cluster_centers_.copy(),
                cluster_weights=weights.astype(np.float64),
                silhouette_train=score,
            )

    if best_model is None:
        # Fallback to smallest candidate if weight constraint rejects all K.
        k0 = int(min(k_candidates))
        km = KMeans(n_clusters=k0, n_init=20, random_state=seed)
        labels = km.fit_predict(x_scaled)
        counts = np.bincount(labels, minlength=k0)
        weights = counts / len(labels)
        best_model = SegmentationModel(
            k=k0,
            scaler_mean=scaler.mean_.copy(),
            scaler_scale=scaler.scale_.copy(),
            centroids_scaled=km.cluster_centers_.copy(),
            cluster_weights=weights.astype(np.float64),
            silhouette_train=float(silhouette_score(x_scaled, labels)),
        )

    return best_model
