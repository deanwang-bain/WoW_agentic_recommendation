"""Step 1 (Who you are) inputs: the behaviour features listed in `models.yaml: who.features`.

`profile_features` already holds 90-day aggregates (`who.window_days`). Two features are derived
(`contracts.DERIVED_FEATURES`): product_mix becomes one share per L1 class (`mix_<l1>`), tenure is years
since `customer_since`. Values stay in their natural units here; the segment model transforms them.
"""

from __future__ import annotations

import pandas as pd

from wow_hp.config import Config
from wow_hp.features.tables import Tables, ages, at, customer_ids, l1_mix

MIX_PREFIX = "mix_"


def segment_features(cfg: Config, t: Tables, as_of: pd.Timestamp, features: list[str] | None = None) -> pd.DataFrame:
    """The inputs in `who.features` (or `features`, for the input ablation), one row per customer."""
    ids = customer_ids(t)
    pf = at(t["profile_features"], as_of, ids)
    out = pd.DataFrame(index=ids)
    for f in features or cfg.models.who.features:
        if f == "product_mix":
            mix = l1_mix(t, as_of, ids, [x.id for x in cfg.products.l1])
            out = out.join(mix.add_prefix(MIX_PREFIX))
        elif f == "tenure":
            since = t["customers"].set_index("customer_id").loc[ids, "customer_since"]
            out["tenure"] = (as_of - since).dt.days.to_numpy() / 365.25
        elif f in pf.columns:
            out[f] = pf[f].astype(float)
        else:
            raise KeyError(f"models.yaml who.features: no source for {f!r}")
    missing = out.isna().any(axis=1)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} customers have no step 1 features at {as_of.date()}")
    return out


def naming_profile(cfg: Config, t: Tables, as_of: pd.Timestamp, x: pd.DataFrame) -> pd.DataFrame:
    """What the label-free naming reads: the step 1 features plus age (observable, not a clustering input)."""
    return x.assign(age=ages(t, as_of, x.index).to_numpy())
