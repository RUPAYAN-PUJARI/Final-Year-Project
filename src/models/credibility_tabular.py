"""Tabular credibility branch (BUILD_SPEC §7.3.1).

A gradient-boosted tree over the assembled feature matrix. Class imbalance is
handled with ``scale_pos_weight`` rather than resampling, because resampling
distorts the base rate and a distorted base rate produces a miscalibrated
probability — which is exactly the quantity we need to be trustworthy.

Scope note: §7.3.1 names the behavioural, temporal and relational families. The
**linguistic** features are included here too. They are ordinary numeric
columns, not text, and excluding them would make the ``− linguistic`` row of the
ablation (§8.2) vacuous. The "text branch" of the fusion is the separate
transformer over raw review text (:mod:`src.models.credibility_text`), which is
what §7.3.3 warns against concatenating.

LightGBM is used when installed; sklearn's ``HistGradientBoostingClassifier`` is
the documented fallback and is close enough in both accuracy and API that the
rest of the pipeline is unaffected.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.compat import HAS_LIGHTGBM
from src.config import Config
from src.logging_conf import get_logger

log = get_logger(__name__)


class TabularCredibilityModel:
    """Binary classifier: P(review is manipulated)."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.model = None
        self.feature_names_: list[str] = []
        self.backend = "lightgbm" if HAS_LIGHTGBM else "sklearn-histgb"

    # -- training ----------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TabularCredibilityModel":
        self.feature_names_ = list(X.columns)
        y = np.asarray(y, dtype="int64")
        n_pos = int(y.sum())
        n_neg = int(len(y) - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise ValueError(
                f"training split contains only one class (pos={n_pos}, neg={n_neg}); "
                "the credibility model cannot be fitted"
            )
        scale_pos_weight = n_neg / n_pos
        params = self.cfg.credibility.lgbm

        if HAS_LIGHTGBM:
            import lightgbm as lgb

            self.model = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=params.n_estimators,
                learning_rate=params.learning_rate,
                num_leaves=params.num_leaves,
                min_child_samples=params.min_child_samples,
                subsample=params.subsample,
                subsample_freq=1,
                colsample_bytree=params.colsample_bytree,
                scale_pos_weight=scale_pos_weight,
                random_state=self.cfg.seed,
                n_jobs=-1,
                verbose=-1,
            )
            self.model.fit(X, y)
        else:  # pragma: no cover - fallback path
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.model = HistGradientBoostingClassifier(
                max_iter=params.n_estimators,
                learning_rate=params.learning_rate,
                max_leaf_nodes=params.num_leaves,
                min_samples_leaf=params.min_child_samples,
                random_state=self.cfg.seed,
                class_weight="balanced",
            )
            self.model.fit(X, y)

        log.info(
            "tabular[%s]: fitted on %d rows, %d features, scale_pos_weight=%.2f",
            self.backend,
            len(X),
            len(self.feature_names_),
            scale_pos_weight,
        )
        return self

    # -- inference ---------------------------------------------------------

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("TabularCredibilityModel is not fitted")
        aligned = self._align(X)
        return self.model.predict_proba(aligned)[:, 1].astype("float64")

    def _align(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_names_ if c not in X.columns]
        if missing:
            raise KeyError(
                f"feature matrix is missing columns the model was trained on: {missing}. "
                "Rebuild features with the same config/features.yaml."
            )
        return X[self.feature_names_]

    def feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("TabularCredibilityModel is not fitted")
        if HAS_LIGHTGBM and hasattr(self.model, "feature_importances_"):
            values = np.asarray(self.model.feature_importances_, dtype="float64")
        else:  # pragma: no cover - fallback has no native importances
            values = np.zeros(len(self.feature_names_))
        total = values.sum()
        return (
            pd.DataFrame(
                {
                    "feature": self.feature_names_,
                    "importance": values,
                    "share": values / total if total else values,
                }
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    # -- persistence -------------------------------------------------------

    def save(self, path: Path) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "features": self.feature_names_, "backend": self.backend}, path
        )

    @classmethod
    def load(cls, path: Path, cfg: Config) -> "TabularCredibilityModel":
        import joblib

        if not path.exists():
            raise FileNotFoundError(
                f"No tabular credibility model at {path}. Run `python -m src.cli train-credibility`."
            )
        payload = joblib.load(path)
        out = cls(cfg)
        out.model = payload["model"]
        out.feature_names_ = payload["features"]
        out.backend = payload["backend"]
        return out
