"""Wrapper preference: P(wrapper | client, exposure) from past buys (LightGBM multiclass).
Unavailable wrappers are masked at prediction time."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from wow_nba.models.registry import LGB_PARAMS


class WrapperModel:
    def __init__(self, wrappers: list[str]) -> None:
        self.wrappers = wrappers
        self.model = lgb.LGBMClassifier(objective="multiclass", **{**LGB_PARAMS, "n_estimators": 200})

    def fit(self, X: pd.DataFrame, wrapper: np.ndarray) -> WrapperModel:
        y = np.array([self.wrappers.index(w) for w in wrapper])
        self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X: pd.DataFrame, available: np.ndarray | None = None) -> np.ndarray:
        """Probabilities over all wrappers (columns follow self.wrappers), masked and renormalised."""
        p = np.zeros((len(X), len(self.wrappers)))
        p[:, self.classes_] = self.model.predict_proba(X)
        if available is not None:
            p = p * available
            s = p.sum(axis=1, keepdims=True)
            p = np.where(s > 0, p / np.where(s > 0, s, 1), available / np.maximum(available.sum(1, keepdims=True), 1))
        return p
