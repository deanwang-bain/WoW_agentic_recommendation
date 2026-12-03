"""Customers: segment and traits (truth), observable profile, true concern intensities, E5 signals and goals.

Order of generation, so each observable field has a clear cause:
1. segment (truth) -> traits (truth), age, dependants, CKA, life events;
2. segment -> true concern intensities (world.yaml: concern_means plus noise; 0 below the floor);
3. concern intensities -> the measurable inputs the rules read (world.yaml: measurement), except the
   portfolio-based ones, which `portfolio.py` builds from holdings;
4. concerns and the E5 signals -> true goals; the 40% with a fact-find have them on file as stated goals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.simulator.streams import Streams, history_end, is_score


def _by(values: dict[str, float], keys: pd.Series) -> np.ndarray:
    return keys.map(values).to_numpy(dtype=float)


def _lerp(cfg: Config, concern: str, c: np.ndarray) -> np.ndarray:
    a, b = cfg.world.measurement[concern].coef
    return a + b * c


def build_customers(cfg: Config, streams: Streams) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (people, intensity, goals).

    `people` holds observable and latent columns side by side; the writer picks contract columns.
    `intensity` is customers x concerns, true intensity in [0, 1]. `goals` is the true goals, long.
    """
    w = cfg.world
    pop = w.population
    n = w.customers.n
    end = history_end(cfg)
    rng = streams("customers")

    people = pd.DataFrame({"customer_id": [f"C{i:05d}" for i in range(1, n + 1)]})
    segs = list(w.segment_mix)
    people["segment"] = rng.choice(segs, size=n, p=list(w.segment_mix.values()))
    seg = people["segment"]

    trait_rng = streams("traits")
    for trait, by in w.segment_traits.items():
        mean = seg.map({s: v[0] for s, v in by.items()}).to_numpy(dtype=float)
        sd = seg.map({s: v[1] for s, v in by.items()}).to_numpy(dtype=float)
        x = trait_rng.normal(mean, sd)
        people[trait] = np.clip(x, 0, 1) if is_score(by) else np.maximum(x, 0)

    tiers = list(w.customers.tiers)
    people["tier"] = rng.choice(tiers, size=n, p=list(w.customers.tiers.values()))
    age_mean = seg.map({s: v[0] for s, v in pop.age.items()}).to_numpy(dtype=float)
    age_sd = seg.map({s: v[1] for s, v in pop.age.items()}).to_numpy(dtype=float)
    lo, hi = pop.age_range
    people["age"] = np.clip(np.rint(rng.normal(age_mean, age_sd)), lo, hi).astype(int)
    people["birth_year"] = end.year - people["age"]

    life = streams("life_events")
    people["new_dependant"] = life.random(n) < _by(pop.new_dependant, seg)
    people["new_dependant_date"] = pd.NaT
    k = int(people["new_dependant"].sum())
    people.loc[people["new_dependant"], "new_dependant_date"] = end - pd.to_timedelta(life.integers(0, 365, k), "D")
    people["dependants"] = life.poisson(_by(pop.dependants, seg)) + people["new_dependant"].astype(int)

    people["cka_passed"] = rng.random(n) < _by(pop.cka_passed, seg)
    people["consent_data_sharing"] = rng.random(n) < w.customers.consent_data_sharing

    has_rm = rng.random(n) < _by(pop.has_rm, people["tier"])
    n_rm = max(1, int(np.ceil(has_rm.sum() / pop.customers_per_rm)))
    rm_ids = np.array([f"RM{i:03d}" for i in range(1, n_rm + 1)], dtype=object)
    people["rm_id"] = np.where(has_rm, rm_ids[rng.integers(0, n_rm, n)], None)

    t_lo, t_hi = pop.tenure_years
    tenure_days = rng.uniform(t_lo, t_hi, n) * 365.25
    people["customer_since"] = (pd.Timestamp(cfg.world.calendar.start) - pd.to_timedelta(tenure_days, "D")).normalize()
    has_ff = rng.random(n) < w.customers.fact_find_share
    ff_days = rng.integers(0, pop.fact_find_months * 30, n)
    people["fact_find_date"] = (end - pd.to_timedelta(ff_days, "D")).where(has_ff, pd.NaT)

    # Wealth and income by tier.
    med = _by({t: v[0] for t, v in pop.aum_sgd.items()}, people["tier"])
    sig = _by({t: v[1] for t, v in pop.aum_sgd.items()}, people["tier"])
    people["aum_start"] = rng.lognormal(np.log(med), sig)
    i_med, i_sig = pop.income_to_aum
    people["annual_income"] = people["aum_start"] * rng.lognormal(np.log(i_med), i_sig, n)
    p_mean, p_sd = pop.planned_cash_share
    people["planned_cash_true"] = np.clip(rng.normal(p_mean, p_sd, n), 0, 0.5)

    intensity = _concerns(cfg, streams, seg)

    # Measurable inputs that do not come from the portfolio.
    m = streams("measurement")
    c = intensity
    people["no_nominee_or_trust"] = m.random(n) < np.clip(_lerp(cfg, "legacy_unplanned", c["legacy_unplanned"]), 0, 1)
    cover = _lerp(cfg, "protection_short", c["protection_short"])
    cover += m.normal(0, w.measurement["protection_short"].noise_sd, n)
    people["sum_assured"] = people["annual_income"] * np.maximum(cover, 0)
    p_plan = np.clip(_lerp(cfg, "retirement_short", c["retirement_short"]), 0, 1)
    people["holds_retirement_plan"] = (people["age"] >= 35) & (m.random(n) < p_plan)
    ft_a, ft_b = pop.foreign_tuition
    people["foreign_tuition_payments"] = m.random(n) < np.clip(ft_a + ft_b * c["currency_mismatch"], 0, 1)
    people["age_over_50_no_pension"] = (people["age"] > pop.pension_age) & ~people["holds_retirement_plan"]

    goals = _goals(cfg, people, intensity)
    return people, intensity.assign(customer_id=people["customer_id"]).set_index("customer_id"), goals


def _concerns(cfg: Config, streams: Streams, seg: pd.Series) -> pd.DataFrame:
    w = cfg.world
    rng = streams("concerns")
    out = {}
    for cid in cfg.taxonomy.concern_ids:
        mean = seg.map({s: w.concern_means[s].get(cid, 0.0) for s in w.concern_means}).to_numpy(dtype=float)
        x = np.clip(mean + rng.normal(0, w.concern_noise_sd, len(seg)), 0, 1)
        out[cid] = np.where(x < w.concern_floor, 0.0, x)
    return pd.DataFrame(out)


def _goals(cfg: Config, people: pd.DataFrame, intensity: pd.DataFrame) -> pd.DataFrame:
    """True goals: a goal is held when one of its concerns is present, or when an E5 signal implies it.

    The E5 signals (world.yaml: planted_effects.E5_unstated_goals.signals) are observable behaviour. Rules
    see concerns, never goals; the AI-based goal model learns the link from the 40% with stated goals.
    """
    tx, pop = cfg.taxonomy, cfg.world.population
    signal_values = {
        "family_spend_share": people["family_spend_share"] > pop.family_spend_goal_share,
        "new_dependant": people["new_dependant"],
        "foreign_tuition_payments": people["foreign_tuition_payments"],
        "age_over_50_no_pension": people["age_over_50_no_pension"],
    }
    signals = cfg.world.planted_effects.E5_unstated_goals.signals
    rows = []
    for g in tx.goal_ids:
        linked = [c.id for c in tx.concerns if c.goal == g]
        score = intensity[linked].max(axis=1).to_numpy() if linked else np.zeros(len(people))
        implied = np.zeros(len(people), dtype=bool)
        for s in signals.get(g, []):
            implied |= signal_values[s].to_numpy(dtype=bool)
        has = (score > 0) | implied
        # Priority follows strength; a goal implied only by a signal ranks after concern-backed ones.
        strength = np.where(score > 0, 1 + score, np.where(implied, 0.5, 0.0))
        rows.append(pd.DataFrame({"customer_id": people["customer_id"], "goal": g, "has_goal": has,
                                  "strength": strength, "implied_only": implied & (score == 0)}))
    goals = pd.concat(rows, ignore_index=True)
    goals["priority"] = (
        goals.where(goals["has_goal"]).groupby("customer_id")["strength"].rank(ascending=False, method="first")
    ).astype("Int64")
    return goals
