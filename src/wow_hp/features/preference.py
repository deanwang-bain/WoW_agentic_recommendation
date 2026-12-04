"""Step 4 (Which product fits) inputs for the product-type preference model, from contracts only.

The label is the product type of a take-up outside WoW (`products_l3.type`, so an index ETF inside an equity-fund
L2 counts as an ETF). The inputs are what the bank knows at the month end before it (`models.yaml:
product.preference_features`): behaviour, who the customer is, the portfolio, and the share of holdings in each
product type. Concerns are left out on purpose: step 3 already matches on them, and the preference is about
which kind of product a customer chooses, not why.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_hp.config import PREFERENCE_GROUPS, PRODUCT_TYPES, Config
from wow_hp.features.tables import Tables, ages, customer_ids, month_ends, window_end

HOLD_PREFIX = "hold_"
CUSTOMER_COLUMNS = ("dependants", "tier", "cka_passed", "risk_profile")
PORTFOLIO_COLUMNS = ("aum", "cash_share", "portfolio_yield", "portfolio_risk")


def l3_types(t: Tables) -> pd.Series:
    """L3 id -> product type, for every SKU on file (launched notes included)."""
    return t["products_l3"].set_index("l3")["type"]


def feature_names(cfg: Config) -> list[str]:
    out = []
    for f in cfg.models.product.preference_features:
        if f == "holdings_by_type":
            out += [f"{HOLD_PREFIX}{x}" for x in PRODUCT_TYPES]
        else:
            out.append(f)
    return out


def holdings_by_type(t: Tables, as_of: pd.Timestamp, ids: pd.Index) -> pd.DataFrame:
    """Share of holdings value in each product type; zeros for a customer with no holdings."""
    h = t["holdings"]
    h = h[h["as_of"] == as_of]
    typ = l3_types(t).reindex(h["l3"]).to_numpy()
    mix = pd.DataFrame({"customer_id": h["customer_id"].to_numpy(), "type": typ,
                        "value": h["value_sgd"].to_numpy(dtype=float)})
    mix = mix.pivot_table(index="customer_id", columns="type", values="value", aggfunc="sum", fill_value=0.0)
    mix = mix.reindex(index=ids, columns=list(PRODUCT_TYPES)).fillna(0.0)
    total = mix.sum(axis=1).replace(0.0, np.nan)
    return mix.div(total, axis=0).fillna(0.0).add_prefix(HOLD_PREFIX)


def preference_inputs(cfg: Config, t: Tables, as_of: pd.Timestamp, ids: pd.Index | None = None) -> pd.DataFrame:
    """Customers x inputs at one month end, in `feature_names(cfg)` order."""
    ids = customer_ids(t) if ids is None else ids
    want = set(cfg.models.product.preference_features)
    cu = t["customers"].set_index("customer_id").reindex(ids)
    x = pd.DataFrame(index=ids)
    x["age"] = ages(t, as_of, ids).to_numpy()
    tiers = {k: i for i, k in enumerate(cfg.world.customers.tiers)}
    for c in CUSTOMER_COLUMNS:
        x[c] = (cu[c].map(tiers) if c == "tier" else cu[c]).astype(float).to_numpy()
    pf = t["profile_features"]
    pf = pf[pf["as_of"] == as_of].set_index("customer_id").reindex(ids)
    for c in pf.columns.drop("as_of"):
        x[c] = pf[c].astype(float).to_numpy()
    cr = t["concerns_rule"]
    cr = cr[cr["as_of"] == as_of].set_index("customer_id").reindex(ids)
    for c in PORTFOLIO_COLUMNS:
        x[c] = cr[c].astype(float).to_numpy()
    x["aum"] = np.log1p(x["aum"])
    if want & set(PREFERENCE_GROUPS):
        x = x.join(holdings_by_type(t, as_of, ids))
    return x[feature_names(cfg)]


def takeup_examples(t: Tables) -> pd.DataFrame:
    """Take-ups outside WoW with the month end before them: customer_id, as_of, ts, l2, l3, type.

    Take-ups in the first month have no month end before them and are left out."""
    tk = t["takeup"]
    tk = tk[tk["tracking_id"].isna()]
    ends = np.array(month_ends(t), dtype="datetime64[ns]")
    # the month end whose window covers the day before the take-up: last end with end + 1 day <= ts
    k = np.searchsorted(ends + np.timedelta64(1, "D"), tk["ts"].to_numpy(dtype="datetime64[ns]"), side="right") - 1
    ok = k >= 0
    out = pd.DataFrame({"customer_id": tk["customer_id"].to_numpy()[ok], "as_of": ends[k[ok]],
                        "ts": tk["ts"].to_numpy()[ok], "l2": tk["l2"].to_numpy()[ok],
                        "l3": tk["l3"].to_numpy()[ok]})
    out["type"] = l3_types(t).reindex(out["l3"]).to_numpy()
    assert (out["as_of"].map(window_end) <= out["ts"]).all()
    return out.reset_index(drop=True)


def inputs_for(cfg: Config, t: Tables, rows: pd.DataFrame) -> pd.DataFrame:
    """Inputs for each (customer_id, as_of) row, in row order."""
    parts = []
    for when, grp in rows.groupby("as_of", sort=True):
        x = preference_inputs(cfg, t, pd.Timestamp(when), pd.Index(grp["customer_id"].unique(), name="customer_id"))
        parts.append(grp[["customer_id"]].join(x, on="customer_id").drop(columns="customer_id"))
    return pd.concat(parts).loc[rows.index]
