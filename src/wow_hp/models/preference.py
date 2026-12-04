"""Step 4 (Which product fits), AI-based: which product type the customer tends to choose.

Multiclass gradient boosting (LightGBM, `models.yaml: product.lightgbm`) on take-ups outside WoW: the label is the
product type taken up, the inputs what the bank knew at the month end before (`features/preference.py`).
The output is a share per product type for each customer. It orders the products that pass the rules
(`rules/suitability.py: order_scores`); it never decides pass or block.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from wow_hp.config import PRODUCT_TYPES, Config
from wow_hp.models.common import lgbm


@dataclass
class PreferenceModel:
    features: list[str]
    model: LGBMClassifier
    base: pd.Series  # share of each product type among training take-ups

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        """Rows x product types: the predicted share of each type (types never taken up get 0)."""
        p = self.model.predict_proba(x[self.features])
        cols = [PRODUCT_TYPES[int(k)] for k in self.model.classes_]
        return pd.DataFrame(p, index=x.index, columns=cols).reindex(columns=list(PRODUCT_TYPES)).fillna(0.0)


def type_codes(types: pd.Series) -> np.ndarray:
    lookup = {t: i for i, t in enumerate(PRODUCT_TYPES)}
    return types.map(lookup).to_numpy(dtype=int)


def fit_preference(cfg: Config, x: pd.DataFrame, types: pd.Series) -> PreferenceModel:
    y = type_codes(types)
    model = lgbm(cfg, "product.preference", cfg.models.product.lightgbm).fit(x, y)
    base = pd.Series(np.bincount(y, minlength=len(PRODUCT_TYPES)) / len(y), index=list(PRODUCT_TYPES))
    return PreferenceModel(features=list(x.columns), model=model, base=base)
