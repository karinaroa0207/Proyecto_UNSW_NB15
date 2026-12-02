"""Reproducible, bounded-cost classifier configurations."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder


class EncodedTargetClassifier(ClassifierMixin, BaseEstimator):
    """Adapt estimators that require integer targets to string class labels."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder().fit(y)
        self.estimator_ = self.estimator
        self.estimator_.fit(X, self.label_encoder_.transform(y))
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict(self, X):
        return self.label_encoder_.inverse_transform(self.estimator_.predict(X).astype(int))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def build_classifiers(random_state: int, requested: list[str] | None = None) -> tuple[dict, dict]:
    available = {
        "DecisionTree": lambda: DecisionTreeClassifier(max_depth=15, random_state=random_state),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=120,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state,
        ),
        "KNN": lambda: KNeighborsClassifier(n_neighbors=5, weights="distance", algorithm="brute", n_jobs=-1),
    }
    skipped = {}
    try:
        from xgboost import XGBClassifier

        available["XGBoost"] = lambda: XGBClassifier(
            n_estimators=160,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=random_state,
        )
    except ImportError as error:
        skipped["XGBoost"] = f"Not installed: {error}"

    requested_names = requested or list(available)
    unknown = sorted(set(requested_names) - set(available))
    if unknown:
        raise ValueError(f"Unknown or unavailable classifier(s): {unknown}. Available: {sorted(available)}")
    return {name: available[name]() for name in requested_names}, skipped