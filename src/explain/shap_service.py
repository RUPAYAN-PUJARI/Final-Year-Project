"""SHAP attribution over the tabular credibility branch (BUILD_SPEC §7.6).

``TreeExplainer`` on the gradient-boosted branch, cached per review. Explanations
are attributed to the **tabular** branch only: it holds the behavioural,
temporal, relational and stylometric evidence, all of which correspond to
something a reader can check. The text branch is a bag of n-grams whose
per-token attributions would not survive being read aloud.

Falls back to LightGBM's native ``pred_contrib=True`` when the `shap` package is
unavailable — the same Tree SHAP values, computed inside LightGBM.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.compat import HAS_LIGHTGBM, HAS_SHAP
from src.explain.narrate import Reason, disclaimer, narrate, summarise
from src.logging_conf import get_logger
from src.models.fusion import CredibilityBundle

log = get_logger(__name__)


class ShapService:
    """Per-review attribution for one feature plan's tabular branch."""

    def __init__(self, bundle: CredibilityBundle) -> None:
        self.bundle = bundle
        self.feature_names = bundle.tabular.feature_names_
        self._explainer = None
        self.backend = "unavailable"
        model = bundle.tabular.model
        if HAS_SHAP:
            try:
                import shap

                self._explainer = shap.TreeExplainer(model)
                self.backend = "shap.TreeExplainer"
                return
            except Exception as exc:  # pragma: no cover - version dependent
                log.warning("shap.TreeExplainer unavailable (%s); using native contributions", type(exc).__name__)
        if HAS_LIGHTGBM and hasattr(model, "booster_"):
            self.backend = "lightgbm.pred_contrib"
        else:  # pragma: no cover - fallback of a fallback
            log.warning("no SHAP backend available; explanations will be empty")

    def shap_values(self, features: pd.DataFrame) -> np.ndarray:
        """(n_rows, n_features) attributions toward P(manipulated)."""
        X = features[self.feature_names]
        if self.backend == "shap.TreeExplainer":
            values = self._explainer.shap_values(X)
            if isinstance(values, list):  # older shap returns one array per class
                values = values[1]
            values = np.asarray(values)
            if values.ndim == 3:  # (n, features, classes)
                values = values[:, :, 1]
            return values
        if self.backend == "lightgbm.pred_contrib":
            raw = self.bundle.tabular.model.booster_.predict(X, pred_contrib=True)
            return np.asarray(raw)[:, :-1]  # the last column is the expected value
        return np.zeros((len(X), len(self.feature_names)))

    def explain(self, features: pd.DataFrame, scored: pd.DataFrame, top_k: int = 3) -> list[dict]:
        """One explanation per row. `scored` carries the run's own w and branch scores."""
        values = self.shap_values(features)
        out: list[dict] = []
        for i, (_, row) in enumerate(features.iterrows()):
            feature_values = {name: float(row[name]) for name in self.feature_names}
            shap_map = {name: float(values[i, j]) for j, name in enumerate(self.feature_names)}
            weight = float(scored["w"].iloc[i])
            reasons: list[Reason] = narrate(feature_values, shap_map, weight=weight, top_k=top_k)
            contributions = sorted(
                (
                    {"feature": name, "value": feature_values[name], "shap_value": shap_map[name]}
                    for name in self.feature_names
                ),
                key=lambda c: abs(c["shap_value"]),
                reverse=True,
            )
            out.append(
                {
                    "weight": weight,
                    "p_manipulated": float(scored["p_manipulated"].iloc[i]),
                    "p_tabular": float(scored["p_tabular"].iloc[i]),
                    "p_text": float(scored["p_text"].iloc[i]),
                    "summary": summarise(reasons, weight),
                    "reasons": [r.text for r in reasons],
                    "reason_detail": [r.as_dict() for r in reasons],
                    "contributions": contributions[:12],
                    "backend": self.backend,
                    "disclaimer": disclaimer(),
                }
            )
        return out
