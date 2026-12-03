"""Unsupervised segmentation: Gaussian mixture (k=4) on 8 behaviour features, with confidence.

Diagonal covariance: with 8 standardised features and ~thousands of clients, full covariance
over-fits elongated clusters along correlated activity features; diagonal recovered the planted
styles better on the dev world (ARI 0.58 vs 0.54).

Clusters are named from their centroid profiles (interpretable rules, no truth): most
self-directed traders -> AD, most RM-reliant -> BD, lowest holding risk -> PR, the rest -> VA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from wow_nba.features.client import SEG_FEATURES


class Segmenter:
    def __init__(self, k: int = 4, seed: int = 7) -> None:
        self.k = k
        self.scaler = StandardScaler()
        self.gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=5, random_state=seed)
        self.names: list[str] = []

    def fit(self, X: pd.DataFrame) -> Segmenter:
        Z = self.scaler.fit_transform(X[SEG_FEATURES])
        self.gmm.fit(Z)
        cent = pd.DataFrame(self.scaler.inverse_transform(self.gmm.means_), columns=SEG_FEATURES)
        names = [""] * self.k
        left = set(range(self.k))
        ad = max(left, key=lambda i: cent.loc[i, "app_trade_share"] + cent.loc[i, "log_trades_pw"])
        names[ad] = "AD"
        left.discard(ad)
        bd = max(left, key=lambda i: cent.loc[i, "rm_share"] - cent.loc[i, "app_trade_share"])
        names[bd] = "BD"
        left.discard(bd)
        pr = min(left, key=lambda i: cent.loc[i, "holding_risk"] - cent.loc[i, "cash_share"])
        names[pr] = "PR"
        left.discard(pr)
        for i in left:
            names[i] = "VA"
        self.names = names
        self.centroids = cent.assign(segment=names)
        return self

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (segment label, confidence = max posterior)."""
        Z = self.scaler.transform(X[SEG_FEATURES].fillna(X[SEG_FEATURES].median()))
        p = self.gmm.predict_proba(Z)
        return np.array(self.names)[p.argmax(axis=1)], p.max(axis=1)
