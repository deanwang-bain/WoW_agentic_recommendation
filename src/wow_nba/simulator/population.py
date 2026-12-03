"""Clients: latent traits (truth) and the observable attributes derived from them with noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_nba.config import SEGMENTS, Config

WEALTH_MEDIAN = {"premier_private": 3_000_000.0, "premier": 600_000.0, "emerging_affluent": 180_000.0}
WEALTH_BANDS = np.array([200_000, 500_000, 1_000_000, 3_000_000])  # band edges, 0..4
TRAIT_BOUNDS = {
    "self_direction": (0.0, 1.0),
    "risk_appetite": (1.0, 5.0),
    "digital_affinity": (0.0, 1.0),
    "anxiety_baseline": (0.0, 0.9),
    "held_away_share": (0.0, 0.9),
    "yield_enhancement_taste": (0.0, 1.0),
}


@dataclass
class Population:
    clients: pd.DataFrame  # observable contract
    truth: pd.DataFrame  # truth_clients contract
    segment: np.ndarray  # int index into SEGMENTS
    traits: dict[str, np.ndarray]
    affinity: np.ndarray  # n x n_exposures, latent utility
    pi: np.ndarray  # n x n_exposures, organic buy choice probabilities (softmax of affinity)
    trade_rate: np.ndarray
    total_wealth: np.ndarray
    tier: np.ndarray  # str


def _affinity(cfg: Config, seg: np.ndarray, risk_app: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Latent taste over exposures: risk match, home bias, a segment tilt, and idiosyncratic noise."""
    exps = cfg.exposures.exposures
    n, k = len(seg), len(exps)
    risk = np.array([e.risk for e in exps], dtype=float)
    a = -0.6 * np.abs(risk[None, :] - risk_app[:, None])
    a += np.array([0.5 if e.region == "SG" else 0.0 for e in exps])[None, :]
    tilt = {
        "AD": lambda e: 0.6 if (e.style == "growth" or e.asset_class == "commodity") else 0.0,
        "VA": lambda e: 0.4 if e.style in ("core", "income") else 0.0,
        "BD": lambda e: 0.6 if e.asset_class == "multi" else 0.0,
        "PR": lambda e: 0.8 if (e.asset_class == "cash" or e.credit == "govt") else 0.0,
    }
    for s_idx, s in enumerate(SEGMENTS):
        row = np.array([tilt[s](e) for e in exps])
        a[seg == s_idx] += row
    a += rng.normal(0.0, 0.7, size=(n, k))
    return a


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def _calibrate_ad_rate(
    cfg: Config, seg: np.ndarray, base_rate: np.ndarray, pi: np.ndarray, window: int = 30
) -> np.ndarray:
    """Scale AD trade rates so the planted P1 base-hit lift is what world.yaml says.

    Lift is measured as the 30-day chance of an organic buy into an exposure drawn from the
    client's own taste (what a good propensity model would recommend), AD minus everyone else.
    """
    target = float(cfg.world.planted_effects["P1_sure_things"]["base_hit_lift"])
    buy = cfg.world.behaviour.buy_share
    is_ad = seg == SEGMENTS.index("AD")

    def p0(rate: np.ndarray, p: np.ndarray) -> np.ndarray:
        h = rate[:, None] * buy * p
        return (p * (1.0 - (1.0 - h) ** window)).sum(axis=1)

    others = p0(base_rate[~is_ad], pi[~is_ad]).mean()
    lo, hi = 0.05, 60.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lift = p0(base_rate[is_ad] * mid, pi[is_ad]).mean() - others
        lo, hi = (mid, hi) if lift < target else (lo, mid)
    rate = base_rate.copy()
    rate[is_ad] *= 0.5 * (lo + hi)
    return rate


def make_population(cfg: Config, rng: np.random.Generator) -> Population:
    w = cfg.world
    n = w.clients.n
    seg = rng.choice(len(SEGMENTS), size=n, p=[w.clients.segment_mix[s] for s in SEGMENTS])
    tiers = list(w.clients.tiers)
    tier = rng.choice(tiers, size=n, p=[w.clients.tiers[t] for t in tiers])

    traits: dict[str, np.ndarray] = {}
    for name, by_seg in w.latent_traits.items():
        mu = np.array([by_seg[s][0] for s in SEGMENTS])[seg]
        sd = np.array([by_seg[s][1] for s in SEGMENTS])[seg]
        lo, hi = TRAIT_BOUNDS[name]
        traits[name] = np.clip(rng.normal(mu, sd), lo, hi)

    wealth = np.array([WEALTH_MEDIAN[t] for t in tier]) * np.exp(rng.normal(0, 0.5, n))
    affinity = _affinity(cfg, seg, traits["risk_appetite"], rng)
    pi = softmax(affinity)

    b = w.behaviour
    base_rate = np.array([b.organic_trade_rate_per_day[s] for s in SEGMENTS])[seg]
    base_rate = base_rate * np.array([b.tier_activity_mult[t] for t in tier])
    base_rate = base_rate * np.exp(rng.normal(0, 0.3, n))
    trade_rate = _calibrate_ad_rate(cfg, seg, base_rate, pi)

    # Observable attributes: noisy readings of the latent traits.
    risk_profile = np.clip(np.rint(traits["risk_appetite"] + rng.normal(0, 0.5, n)), 1, 5).astype(int)
    cka = rng.random(n) < (0.15 + 0.65 * traits["self_direction"])
    consent = rng.random(n) < 0.6
    age_bands = np.array(["25-34", "35-44", "45-54", "55-64", "65+"])
    age_p = {
        "AD": [0.25, 0.35, 0.25, 0.10, 0.05], "VA": [0.15, 0.30, 0.30, 0.15, 0.10],
        "BD": [0.05, 0.15, 0.30, 0.30, 0.20], "PR": [0.05, 0.10, 0.25, 0.30, 0.30],
    }
    age = np.empty(n, dtype=object)
    for s_idx, s in enumerate(SEGMENTS):
        m = seg == s_idx
        age[m] = rng.choice(age_bands, size=m.sum(), p=age_p[s])
    declared = np.digitize(wealth * np.exp(rng.normal(0, 0.25, n)), WEALTH_BANDS)
    n_rm = max(1, n // 150)
    rm = np.array([f"RM{i:03d}" for i in rng.integers(0, n_rm, n)])
    lang = rng.choice(["en", "zh", "ms"], size=n, p=[0.7, 0.25, 0.05])
    ids = np.array([f"C{i:06d}" for i in range(n)])

    clients = pd.DataFrame(
        {
            "client_id": ids, "tier": tier, "age_band": age.astype(str), "risk_profile": risk_profile,
            "cka_passed": cka, "consent_data_sharing": consent, "rm_id": rm, "language": lang,
            "declared_wealth_band": declared.astype(int),
        }
    )
    truth = pd.DataFrame(
        {
            "client_id": ids,
            "segment": np.array(SEGMENTS)[seg],
            **{k: v for k, v in traits.items()},
            "trade_rate": trade_rate,
            "total_wealth_sgd": wealth,
        }
    )
    aff_cols = pd.DataFrame(affinity, columns=[f"aff__{e}" for e in cfg.exposures.ids])
    truth = pd.concat([truth, aff_cols], axis=1)
    return Population(clients, truth, seg, traits, affinity, pi, trade_rate, wealth, tier)
