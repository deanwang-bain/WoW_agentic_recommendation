"""Moment detector: LightGBM multiclass over the 5 decision stages, from session features."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from wow_nba.config import STAGES
from wow_nba.features.session import SESSION_CATEGORICAL, SESSION_NUMERIC
from wow_nba.models.registry import LGB_PARAMS

FEATURES = SESSION_NUMERIC + SESSION_CATEGORICAL + ["segment_pred"]


class MomentDetector:
    def __init__(self) -> None:
        self.model = lgb.LGBMClassifier(objective="multiclass", **{**LGB_PARAMS, "n_estimators": 200})

    @staticmethod
    def _X(f: pd.DataFrame) -> pd.DataFrame:
        X = f.reindex(columns=FEATURES).copy()
        X["segment_pred"] = pd.Categorical(X["segment_pred"].fillna("none").astype(str),
                                           categories=["AD", "VA", "BD", "PR", "none"])
        return X

    def fit(self, f: pd.DataFrame, stage: np.ndarray) -> MomentDetector:
        y = np.array([STAGES.index(s) for s in stage])
        self.model.fit(self._X(f), y)
        return self

    def predict_proba(self, f: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._X(f))

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        return np.array(STAGES)[self.predict_proba(f).argmax(axis=1)]
