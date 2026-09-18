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

from functools import lru_cache

import numpy as np
import pandas as pd

from src.compat import HAS_LIGHTGBM, HAS_SHAP
from src.config import Config, FeatureFamilies, get_feature_families
from src.explain.narrate import Reason, disclaimer, narrate, summarise
from src.logging_conf import get_logger

log = get_logger(__name__)


class ShapService:
    """Per-review attribution for the tabular credibility branch."""

    def __init__(self, cfg: Config, slug: str = "full") -> None:
        from src.models.fusion import CredibilityBundle

        self.cfg = cfg
        self.slug = slug
        self.bundle = CredibilityBundle.load(cfg, slug)
        self.feature_names = self.bundle.tabular.feature_names_
        self._explainer = None
        self.backend = "unavailable"
        self._init_explainer()

    def _init_explainer(self) -> None:
        model = self.bundle.tabular.model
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
            self.backend = "unavailable"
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
            return np.asarray(raw)[:, :-1]  # last column is the expected value
        return np.zeros((len(X), len(self.feature_names)))

    def explain(self, features: pd.DataFrame, texts: list[str], top_k: int = 3) -> list[dict]:
        """Full explanation payload for each row of `features`."""
        values = self.shap_values(features)
        scores = self.bundle.branch_scores(features, texts)

        out: list[dict] = []
        for i, (_, row) in enumerate(features.iterrows()):
            feature_values = {name: float(row[name]) for name in self.feature_names}
            shap_map = {name: float(values[i, j]) for j, name in enumerate(self.feature_names)}
            reasons: list[Reason] = narrate(feature_values, shap_map, top_k=top_k)
            weight = float(scores["w"][i])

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
                    "p_manipulated": float(scores["p_manipulated"][i]),
                    "p_tabular": float(scores["p_tabular"][i]),
                    "p_text": float(scores["p_text"][i]),
                    "summary": summarise(reasons, weight),
                    "reasons": [r.text for r in reasons],
                    "reason_detail": [r.as_dict() for r in reasons],
                    "contributions": contributions[:12],
                    "backend": self.backend,
                    "disclaimer": disclaimer(),
                }
            )
        return out


@lru_cache(maxsize=4)
def _service(config_path: str, slug: str) -> ShapService:
    from src.config import get_config

    return ShapService(get_config(config_path), slug)


def get_service(cfg: Config, slug: str | None = None) -> ShapService:
    """Cached service — building the explainer costs more than using it."""
    from src.config import DEFAULT_CONFIG_PATH

    slug = slug or get_feature_families().slug()
    return _service(str(DEFAULT_CONFIG_PATH), slug)


def explain_review(cfg: Config, review_id: str, families: FeatureFamilies | None = None) -> dict:
    """Explanation for a single review, by id."""
    from src.features.assemble import load_all_features
    from src.models.credibility_text import texts_from
    from src.pipeline import load_scored

    families = families or get_feature_families()
    slug = families.slug()

    scored = load_scored(cfg, slug)
    rows = scored[scored["review_id"] == review_id]
    if rows.empty:
        raise KeyError(f"review {review_id!r} is not in the scored corpus")

    features = load_all_features(cfg, slug)
    if review_id not in features.index:
        raise KeyError(f"review {review_id!r} has no feature row; rebuild features")

    service = get_service(cfg, slug)
    payload = service.explain(features.loc[[review_id]], texts_from(rows), top_k=3)[0]
    payload["review_id"] = review_id
    payload["product_id"] = str(rows["product_id"].iloc[0])
    payload["rating"] = float(rows["rating"].iloc[0])
    payload["sentiment"] = float(rows["s"].iloc[0])
    return payload
