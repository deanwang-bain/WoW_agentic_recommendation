"""truth_effects: one row per planted parameter, so the truth check can compare planted with recovered."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.simulator.fit import TrueFit
from wow_hp.simulator.stages import Activity, stationary, transition_matrix

E7_LEADS = (1, 5, 7, 15, 25, 30, 35, 45, 60)


def truth_effects(cfg: Config, fit: TrueFit, yield_median: float, act: Activity, uplift) -> pd.DataFrame:
    pe, tx = cfg.world.planted_effects, cfg.taxonomy
    rows: list[dict] = []

    def add(effect: str, k1: str, k2: str | None, k3: str | None, value: float, note: str | None = None) -> None:
        rows.append({"effect": effect, "key_1": k1, "key_2": k2, "key_3": k3, "value": float(value), "note": note})

    for prod, spec in pe.E3_sales_push_bias.pushed.items():
        for c, rate in spec.push_from.items():
            add("E3", prod, c, "push_from", rate, "RM push rate a year, customers with the concern and an RM")
        add("E3", prod, None, "resolve_rate", spec.resolve_rate, "share of pushed sales that resolve a concern")
    e4 = pe.E4_type_preference
    w = cfg.world.takeup_process.type_preference
    add("E4", "yield_taste_median", None, None, yield_median, "yield seekers: yield_taste above this")
    for t in e4.yield_seekers_prefer:
        add("E4", t, "yield_seekers", None, w, "take-up weight on the preferred type")
    for t in e4.others_prefer:
        add("E4", t, "others", None, w, "take-up weight on the preferred type")
    for goal, signals in pe.E5_unstated_goals.signals.items():
        for s in signals:
            add("E5", goal, s, None, 1.0, "signal that reveals the goal")
    p = transition_matrix(cfg)
    for i, a in enumerate(tx.stage_ids):
        for j, b in enumerate(tx.stage_ids):
            add("E6", a, b, "transition", p[i, j], "per day")
    for s, pi in zip(tx.stage_ids, stationary(p), strict=True):
        add("E6", s, None, "stationary", pi, "long-run share of days")
    for s, row in cfg.world.stage_process.emissions.items():
        for e, v in row.items():
            add("E6", s, e, "emission", v, "P(event | stage) in a session")
    e7 = pe.E7_maturity_timing
    add("E7", "base_reinvest_no_contact", None, None, e7.base_reinvest_no_contact)
    for lead, u in zip(E7_LEADS, uplift(cfg, np.array(E7_LEADS, dtype=float)), strict=True):
        add("E7", "uplift", str(lead), None, u, "reinvestment uplift of a contact this many days ahead")
    e8 = pe.E8_anxiety_backfire
    add("E8", "idea_push_engagement_uplift", None, None, e8.idea_push_engagement_uplift)
    add("E8", "early_redemption_uplift", None, None, e8.early_redemption_uplift)
    for start in act.anxious_months:
        d = int(np.searchsorted(act.days, start))
        add("E8", "anxious_month", str(start.date()), None, float(act.anxious[:, d].mean()), "share anxious")
    e9 = pe.E9_rm_channel
    for s in e9.segments:
        add("E9", s, None, None, 1.0, "books through the RM when it has one")
    add("E9", "rm_booking_lag_days", "min", None, e9.rm_booking_lag_days[0])
    add("E9", "rm_booking_lag_days", "max", None, e9.rm_booking_lag_days[1])
    e10 = pe.E10_fatigue
    add("E10", "free_pushes_per_week", None, None, e10.free_pushes_per_week)
    add("E10", "opt_out_per_extra_push", None, None, e10.opt_out_per_extra_push)
    e11 = pe.E11_held_away
    add("E11", "consolidation_uplift_per_held_away_share", None, None, e11.consolidation_uplift_per_held_away_share)
    add("E11", "requires_consent", None, None, float(e11.requires_consent))
    return pd.concat([fit.effects(), pd.DataFrame(rows)], ignore_index=True)
