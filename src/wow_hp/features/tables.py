"""Observable tables as the models see them: read through the contracts, nothing else.

`Tables` is a plain mapping from contract name to DataFrame, so the same features run on tables read
from disk (`load`), on a world built in memory (tests), or on a bank's loaders.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from wow_hp import contracts
from wow_hp.config import Config

Tables = dict[str, pd.DataFrame]

# The observable tables steps 1–2 read.
STEP12 = ("customers", "profile_features", "stated_goals", "concerns_rule", "holdings", "products_l2",
          "app_events", "rm_notes")


def load(cfg: Config, names: Iterable[str] = STEP12, run: str = "history") -> Tables:
    return {n: contracts.read(n, run=run, cfg=cfg) for n in names}


def latest_as_of(t: Tables) -> pd.Timestamp:
    """The last month end with behaviour on file: the date steps 1–2 describe."""
    return pd.Timestamp(t["profile_features"]["as_of"].max())


def month_ends(t: Tables) -> list[pd.Timestamp]:
    return [pd.Timestamp(x) for x in sorted(t["profile_features"]["as_of"].unique())]


def window_end(as_of: pd.Timestamp) -> pd.Timestamp:
    """Month-end rows describe the whole of their last day."""
    return as_of + pd.Timedelta(days=1)


def customer_ids(t: Tables) -> pd.Index:
    return pd.Index(t["customers"]["customer_id"].sort_values().to_numpy(), name="customer_id")


def at(df: pd.DataFrame, as_of: pd.Timestamp, ids: pd.Index) -> pd.DataFrame:
    """One row per customer from a month-end table, in `ids` order (missing customers are NaN)."""
    return df[df["as_of"] == as_of].set_index("customer_id").reindex(ids)


def ages(t: Tables, as_of: pd.Timestamp, ids: pd.Index) -> pd.Series:
    return as_of.year - t["customers"].set_index("customer_id").loc[ids, "birth_year"].astype(int)


def l1_mix(t: Tables, as_of: pd.Timestamp, ids: pd.Index, l1_ids: list[str]) -> pd.DataFrame:
    """Share of holdings value in each L1 asset class; zeros for a customer with no holdings."""
    h = t["holdings"]
    h = h[h["as_of"] == as_of].merge(t["products_l2"][["l2", "l1"]], on="l2")
    mix = h.pivot_table(index="customer_id", columns="l1", values="value_sgd", aggfunc="sum", fill_value=0.0)
    mix = mix.reindex(index=ids, columns=l1_ids).fillna(0.0)
    total = mix.sum(axis=1)
    return mix.div(total.where(total > 0, 1.0), axis=0)
