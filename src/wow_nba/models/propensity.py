"""Exposure propensity: P(exposure hit in window | client, exposure, context). No action input:
this is 'who will buy this anyway', which is exactly why ranking by it favours sure things (P1)."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from wow_nba.models.registry import LGB_PARAMS


class PropensityModel:
    def __init__(self) -> None:
        self.model = lgb.LGBMClassifier(objective="binary", **LGB_PARAMS)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> PropensityModel:
        self.model.fit(X, y.astype(int))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]
