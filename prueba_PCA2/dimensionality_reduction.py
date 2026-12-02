"""PCA utilities for sparse one-hot encoded traffic features."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.utils.extmath import safe_sparse_dot


FIXED_COMPONENTS = (10, 15, 17, 20, 25, 30, 35)
VARIANCE_TARGETS = (0.90, 0.95, 0.99)


def fit_full_pca(X_train, random_state: int) -> PCA:
    """Fit exact centered PCA on encoded training rows, never on validation/test rows."""
    dense_train = X_train.toarray() if sparse.issparse(X_train) else np.asarray(X_train)
    dense_train = dense_train.astype(np.float32, copy=False)
    return PCA(n_components=None, svd_solver="full", random_state=random_state).fit(dense_train)


def project_to_components(X, pca: PCA, n_components: int) -> np.ndarray:
    """Project only the requested leading components without materializing X densely."""
    components = pca.components_[:n_components].T
    projected = safe_sparse_dot(X, components, dense_output=True)
    projected -= pca.mean_ @ components
    return np.asarray(projected, dtype=np.float32)


def component_configurations(pca: PCA) -> list[dict]:
    n_features = int(pca.n_features_in_)
    configurations = []
    for count in FIXED_COMPONENTS:
        if count <= n_features:
            configurations.append(
                {
                    "configuration": f"k_{count}",
                    "components": count,
                    "target_variance_pct": None,
                    "variance_pct": explained_variance_percent(pca, count),
                }
            )
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    for target in VARIANCE_TARGETS:
        count = int(np.searchsorted(cumulative, target, side="left") + 1)
        configurations.append(
            {
                "configuration": f"variance_{int(target * 100)}",
                "components": count,
                "target_variance_pct": target * 100,
                "variance_pct": explained_variance_percent(pca, count),
            }
        )
    return configurations


def explained_variance_percent(pca: PCA, n_components: int) -> float:
    return float(np.sum(pca.explained_variance_ratio_[:n_components]) * 100)


def reconstruction_error_percent(X, pca: PCA, projected: np.ndarray, n_components: int) -> float:
    """Compute relative Frobenius reconstruction error from orthogonal PCA energies."""
    n_rows = X.shape[0]
    squared_norm = float(X.multiply(X).sum()) if sparse.issparse(X) else float(np.square(X).sum())
    centered_norm = max(squared_norm - n_rows * float(np.square(pca.mean_).sum()), 0.0)
    retained_norm = float(np.square(projected[:, :n_components]).sum())
    if centered_norm == 0:
        return 0.0
    residual_norm = max(centered_norm - retained_norm, 0.0)
    return float(np.sqrt(residual_norm / centered_norm) * 100)


def transform_for_pipeline(X, pca: PCA, n_components: int) -> np.ndarray:
    return project_to_components(X, pca, n_components)


class PCAProjection(BaseEstimator, TransformerMixin):
    """Serializable pipeline step that applies a previously train-fitted PCA basis."""

    def __init__(self, pca: PCA, n_components: int):
        self.pca = pca
        self.n_components = n_components

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return project_to_components(X, self.pca, self.n_components)