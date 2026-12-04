"""Step 6, AI-based: does a push make a booking more likely? A T-learner on the logged, randomized pushes.

Treated: pushes delivered to customers outside the holdout. Control: the same kinds of decision for the
global holdout, logged but never delivered (the holdout is drawn at random per customer). Pushes held back by
the weekly cap or an opt-out are in neither group. One LightGBM classifier per group predicts a booking in
the decision's window from the decision-time inputs (`features/decisions.py`); the uplift is the difference.
WoW pushes only where the uplift is positive, inside the rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from wow_hp.config import Config
from wow_hp.features.decisions import design_matrix
from wow_hp.models.common import lgbm


@dataclass
class Uplift:
    columns: list[str]
    treated: LGBMClassifier
    control: LGBMClassifier

    def predict(self, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(P(booked | pushed), P(booked | not pushed)) per row."""
        x = x[self.columns]
        return self.treated.predict_proba(x)[:, 1], self.control.predict_proba(x)[:, 1]

    def uplift(self, x: pd.DataFrame) -> np.ndarray:
        p1, p0 = self.predict(x)
        return p1 - p0


def push_rows(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(treated, control) masks over the logged push decisions."""
    push = (frame["channel"] == "push").to_numpy()
    treated = push & frame["delivered"].to_numpy(dtype=bool) & ~frame["holdout"].to_numpy(dtype=bool)
    control = push & frame["holdout"].to_numpy(dtype=bool)
    return treated, control


def fit_uplift(cfg: Config, frame: pd.DataFrame, rows: np.ndarray) -> Uplift:
    """Fit on the push decisions at `rows` (a boolean mask, e.g. the training customers)."""
    treated, control = push_rows(frame)
    x = design_matrix(cfg, frame)
    y = frame["booked"].to_numpy(dtype=int)
    settings = cfg.models.action.lightgbm
    m1 = lgbm(cfg, "action.uplift.treated", settings).fit(x[rows & treated], y[rows & treated])
    m0 = lgbm(cfg, "action.uplift.control", settings).fit(x[rows & control], y[rows & control])
    return Uplift(columns=list(x.columns), treated=m1, control=m0)
