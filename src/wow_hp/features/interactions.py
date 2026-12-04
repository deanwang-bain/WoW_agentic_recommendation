"""Step 3 (What may interest you) training data: what customers took up after each concern profile.

A profile is taken at every `interest.cutoff_every_months`-th month end; the take-ups that follow within
`interest.window_days` belong to it. Only cutoffs whose window has closed outcomes are used (`takeup.resolved`
is filled once the outcome window has passed), so every take-up has a known outcome.

Take-ups that followed a WoW decision (they carry a tracking ID) are left out: they reflect what the logged
policy chose to show. The uplift model (step 6) uses them instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.features.tables import Tables, month_ends, window_end

GOOD = "good"  # the take-up resolved a concern and was held 90 days
RAW = "raw"  # any take-up


def cutoffs(cfg: Config, t: Tables) -> list[pd.Timestamp]:
    """Month ends with a full 90-day behaviour window behind them and closed outcomes ahead."""
    ic = cfg.models.interest
    ends = month_ends(t)
    tk = t["takeup"]
    open_ = tk.loc[tk["resolved"].isna(), "ts"]
    closed_until = open_.min() if len(open_) else tk["ts"].max() + pd.Timedelta(days=1)
    first = 2  # the third month end: profile windows are full from here (`profile_features`: 90 days)
    picks = ends[first::ic.cutoff_every_months]
    return [e for e in picks if window_end(e) + pd.Timedelta(days=ic.window_days) <= closed_until]


def window_takeups(cfg: Config, t: Tables, when: list[pd.Timestamp]) -> pd.DataFrame:
    """customer_id, cutoff, l2, raw, good: one row per customer, cutoff and L2 taken up in the window."""
    days = pd.Timedelta(days=cfg.models.interest.window_days)
    tk = t["takeup"]
    tk = tk[tk["tracking_id"].isna()]
    good = (tk["resolved"].fillna(False) & tk["held_90d"].fillna(False)).to_numpy(dtype=bool)
    rows = []
    for c in when:
        start = window_end(c)
        inside = ((tk["ts"] >= start) & (tk["ts"] < start + days)).to_numpy()
        w = pd.DataFrame({"customer_id": tk["customer_id"].to_numpy()[inside], "l2": tk["l2"].to_numpy()[inside],
                          GOOD: good[inside]})
        w = w.groupby(["customer_id", "l2"], as_index=False)[GOOD].max().assign(cutoff=c, **{RAW: True})
        rows.append(w)
    cols = ["customer_id", "cutoff", "l2", RAW, GOOD]
    return pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame(columns=cols)


def label_matrix(examples: pd.DataFrame, takeups: pd.DataFrame, l2: list[str], kind: str) -> np.ndarray:
    """Examples (customer_id, cutoff) x L2: 1 where the example's window has a take-up of that kind."""
    key = pd.MultiIndex.from_frame(examples[["customer_id", "cutoff"]])
    hit = takeups[takeups[kind]]
    m = pd.crosstab([hit["customer_id"], hit["cutoff"]], hit["l2"]).clip(upper=1)
    m = m.reindex(index=key, columns=l2).fillna(0)
    return m.to_numpy(dtype=float)
