"""The observable view of the world on a given day: what a bank's systems would know.

The simulator fills an `ObservableView` from its internal state; a bank loader would fill it from
the contract tables (`view_from_tables`). Policies, needs and rules only ever see this view, so
they cannot touch simulator truth.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def exposure_weights(
    client_idx: np.ndarray, product_idx: np.ndarray, value: np.ndarray,
    lookthrough: np.ndarray, n_clients: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Look-through exposure weights per client (n x K) and AUM, from position-level values."""
    k = lookthrough.shape[1]
    contrib = value[:, None] * lookthrough[product_idx]
    exp_val = np.zeros((n_clients, k))
    np.add.at(exp_val, client_idx, contrib)
    aum = exp_val.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(aum[:, None] > 0, exp_val / aum[:, None], 0.0)
    return w, aum


def lookthrough_matrix(products: pd.DataFrame, product_exposures: pd.DataFrame,
                       exposure_ids: list[str]) -> np.ndarray:
    pidx = {p: i for i, p in enumerate(products["product_id"])}
    eidx = {e: j for j, e in enumerate(exposure_ids)}
    L = np.zeros((len(products), len(exposure_ids)))
    for p, e, w in product_exposures[["product_id", "exposure_id", "weight"]].itertuples(index=False):
        L[pidx[p], eidx[e]] += w
    return L


@dataclass
class ObservableView:
    """Observable state on `day`. Arrays are indexed by client position in `clients`."""

    day: int
    ts: pd.Timestamp
    clients: pd.DataFrame
    exposures: pd.DataFrame
    products: pd.DataFrame
    lookthrough: np.ndarray
    weights: np.ndarray  # n x K look-through weights (cash included)
    aum: np.ndarray
    cash_sgd: np.ndarray  # SGD savings balance (idle cash)
    dd10: np.ndarray  # 10-day portfolio drawdown (<= 0)
    live_products: np.ndarray  # bool per product
    stance: np.ndarray  # K, -1/0/1
    conviction: np.ndarray  # K
    market_events_today: pd.DataFrame  # type, exposure_idx, magnitude
    hv_changes_today: pd.DataFrame  # exposure_idx, delta
    client_events_today: pd.DataFrame  # client_idx, type, amount_sgd
    upcoming_maturities: pd.DataFrame  # key, client_idx, product_idx, exposure_idx, mat_day, amount
    pushes_7d: np.ndarray
    opted_out: np.ndarray
    linked: np.ndarray
    recent: Callable[[str, int], pd.DataFrame] = field(repr=False)
    is_quarter_start: bool = False
    is_month_start: bool = False
    is_week_start: bool = False

    @property
    def n(self) -> int:
        return len(self.clients)

    @property
    def exposure_ids(self) -> list[str]:
        return list(self.exposures["exposure_id"])

    @property
    def exposure_risk(self) -> np.ndarray:
        return self.exposures["risk_rating"].to_numpy(int)

    @property
    def exposure_class(self) -> np.ndarray:
        return self.exposures["asset_class"].to_numpy(str)

    @property
    def risk_profile(self) -> np.ndarray:
        return self.clients["risk_profile"].to_numpy(int)
