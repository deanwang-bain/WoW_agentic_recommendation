"""Step 2 (What matters to you) inputs, per customer at one month end. Contracts only.

- who the customer is: age, dependants, tier, risk profile, CKA, consent, RM, tenure;
- behaviour (`profile_features`), including the life signals (new dependant, foreign tuition payments);
- what the rules read (`concerns_rule`), with the ratios the rules use, and the rule results themselves;
- holdings: L1 mix, positions, a retirement plan held, and age over 50 with no pension (`DERIVED_SIGNALS`);
- app events by type and keyword text mentions over `matters.text_window_days`.

Inputs that exist only after a fact-find (for example the planned cash share) are left out: the stated
goals come from the same fact-find, so the model would learn "has a fact-find" and fail on everyone else.
Which columns those are is read from the data, so the same rule holds on the bank's tables.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.features.segment import MIX_PREFIX
from wow_hp.features.tables import Tables, ages, at, customer_ids, l1_mix, window_end
from wow_hp.features.text import mentions, text_volume
from wow_hp.rules.concerns import evaluable, fired, rule_inputs

MENTION_PREFIX = "mentions_"
RULE_PREFIX = "rule_"
EVENT_PREFIX = "n_event_"


@dataclass
class GoalInputs:
    x: pd.DataFrame  # customers x features, in customer_id order
    rule: pd.DataFrame  # customers x rule concerns: the rule-based result (False when not evaluable)
    evaluable: pd.DataFrame  # customers x rule concerns: all rule inputs on file
    mentions: pd.DataFrame  # customers x concerns: keyword matches in the window
    evidence: pd.DataFrame  # customers x concerns: the latest matching text, or NaN
    fact_find: pd.Series  # customer has a fact-find on file
    fact_find_only: list[str]  # concerns_rule columns left out because only fact-finds have them


def fact_find_only_columns(cr: pd.DataFrame, fact_find: pd.Series) -> list[str]:
    """Columns that are never filled for a customer without a fact-find."""
    without = cr.loc[~fact_find.reindex(cr.index).fillna(False).to_numpy(dtype=bool)]
    if without.empty:
        return []
    return [c for c in cr.columns if cr[c].notna().any() and without[c].isna().all()]


def goal_inputs(cfg: Config, t: Tables, as_of: pd.Timestamp) -> GoalInputs:
    m = cfg.models.matters
    ids = customer_ids(t)
    cu = t["customers"].set_index("customer_id").loc[ids]
    fact_find = cu["fact_find_date"].notna()
    x = pd.DataFrame(index=ids)

    x["age"] = ages(t, as_of, ids).to_numpy()
    x["dependants"] = cu["dependants"].to_numpy()
    tiers = list(cfg.world.customers.tiers)
    x["tier"] = cu["tier"].map({k: i for i, k in enumerate(tiers)}).to_numpy()
    x["risk_profile"] = cu["risk_profile"].to_numpy()
    x["cka_passed"] = cu["cka_passed"].astype(int).to_numpy()
    x["consent_data_sharing"] = cu["consent_data_sharing"].astype(int).to_numpy()
    x["has_rm"] = cu["rm_id"].notna().astype(int).to_numpy()
    x["tenure"] = (as_of - cu["customer_since"]).dt.days.to_numpy() / 365.25

    pf = at(t["profile_features"], as_of, ids).drop(columns=["as_of"])
    for c in pf.columns:
        x[c] = pf[c].astype(float).to_numpy()

    cr = at(t["concerns_rule"], as_of, ids).drop(columns=["as_of"])
    ff_only = fact_find_only_columns(cr, fact_find)
    num = cr.drop(columns=ff_only).select_dtypes(include=["number", "bool"])
    for c in num.columns:
        if c not in x.columns:
            x[c] = num[c].astype(float).to_numpy()
    aum = cr["aum"].astype(float)
    x["log_aum"] = np.log1p(aum.to_numpy())
    x["log_income"] = np.log1p(cr["annual_income"].astype(float).to_numpy())
    x["risk_gap"] = (cr["portfolio_risk"] - cr["risk_profile"]).astype(float).to_numpy()
    x["maturing_share"] = (cr["maturing_90d"] / aum.where(aum > 0)).astype(float).to_numpy()
    x["cover_multiple"] = (cr["sum_assured"] / cr["annual_income"].where(cr["annual_income"] > 0)).astype(float).to_numpy()

    rule = fired(cfg, cr)
    ok = evaluable(cfg, cr)
    usable = [c for c, need in rule_inputs(cfg, cr).items() if not set(need) & set(ff_only)]
    for c in usable:
        x[RULE_PREFIX + c] = rule[c].astype(int).to_numpy()

    mix = l1_mix(t, as_of, ids, [l.id for l in cfg.products.l1])
    for c in mix.columns:
        x[MIX_PREFIX + c] = mix[c].to_numpy()
    h = t["holdings"]
    h = h[h["as_of"] == as_of]
    x["n_holdings"] = h.groupby("customer_id").size().reindex(ids).fillna(0).to_numpy()
    pension = set(h.loc[h["l2"] == m.pension.l2, "customer_id"])
    x["holds_pension"] = ids.isin(pension).astype(int)
    x["age_over_50_no_pension"] = ((x["age"] > m.pension.older_than) & (x["holds_pension"] == 0)).astype(int)

    ev = t["app_events"]
    end = window_end(as_of)
    ev = ev[(ev["ts"] >= end - pd.Timedelta(days=m.text_window_days)) & (ev["ts"] < end)]
    counts = ev.groupby(["customer_id", "event"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=ids, columns=cfg.taxonomy.event_ids).fillna(0)
    for c in counts.columns:
        x[EVENT_PREFIX + c] = counts[c].to_numpy()

    said, evidence = mentions(cfg, t, as_of, ids)
    for c in said.columns:
        x[MENTION_PREFIX + c] = said[c].to_numpy()
    vol = text_volume(cfg, t, as_of, ids)
    for c in vol.columns:
        x[c] = vol[c].to_numpy()

    return GoalInputs(x=x.astype(float), rule=rule.set_axis(ids), evaluable=ok.set_axis(ids), mentions=said,
                      evidence=evidence, fact_find=fact_find, fact_find_only=ff_only)
