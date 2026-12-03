"""Share-of-wallet: estimated held-away band (0-4 for 0-20%, ..., 80-100%) per client.

Labels exist only where clients linked external accounts (the bank then sees the balances), so the
model learns from that subset and generalises; ordinal target fitted as regression and rounded."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from wow_nba.models.registry import LGB_PARAMS

FEATURES = ["declared_wealth_band", "log_aum", "ha_heuristic", "transfers_in_90d", "transfers_out_90d",
            "inflow_to_aum", "log_trades_pw", "n_positions", "cash_share", "age_num", "consent", "tier_num"]


def band(share: np.ndarray) -> np.ndarray:
    return np.minimum(4, (np.clip(share, 0, 0.999) / 0.2).astype(int))


class SoWModel:
    def __init__(self) -> None:
        self.model = lgb.LGBMRegressor(objective="regression", **{**LGB_PARAMS, "n_estimators": 200,
                                                                  "min_child_samples": 30})

    def fit(self, X: pd.DataFrame, band_y: np.ndarray) -> SoWModel:
        self.model.fit(X[FEATURES], band_y.astype(float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(np.rint(self.model.predict(X[FEATURES])), 0, 4).astype(int)
