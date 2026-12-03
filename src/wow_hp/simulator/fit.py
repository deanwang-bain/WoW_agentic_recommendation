"""True concern-to-product fit (E1, E2), product-type preference (E4) and held-away wealth (E11).

These decide what a customer actually takes up and whether it resolves anything, both in the sales history
and in response to WoW. The expert model in `products.yaml` knows only the main links; the secondary links
drawn here are what the AI-based matching has to find.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.simulator.streams import Streams


@dataclass
class TrueFit:
    concerns: list[str]
    l2: list[str]  # every L2, in products.yaml order
    matrix: np.ndarray  # concerns x L2: true fit in [0, 1]
    kind: np.ndarray  # concerns x L2: "expert", "secondary" or "background"
    combos: list[tuple[int, int, int, float]]  # (concern, concern, L2, lift) as indices (E2)

    def effects(self) -> pd.DataFrame:
        """truth_effects rows for E1 and E2."""
        rows = [{"effect": "E1", "key_1": c, "key_2": p, "key_3": str(self.kind[i, j]),
                 "value": float(self.matrix[i, j]), "note": None}
                for i, c in enumerate(self.concerns) for j, p in enumerate(self.l2) if self.kind[i, j] != "background"]
        rows.append({"effect": "E1", "key_1": "background", "key_2": None, "key_3": None,
                     "value": float(self.matrix[self.kind == "background"].max(initial=0)),
                     "note": "fit of every other concern-product pair"})
        rows += [{"effect": "E2", "key_1": self.concerns[a], "key_2": self.concerns[b], "key_3": self.l2[j],
                  "value": lift, "note": "fit lift when both concerns are present"} for a, b, j, lift in self.combos]
        return pd.DataFrame(rows)


def build_fit(cfg: Config, streams: Streams) -> TrueFit:
    tf, pe = cfg.world.true_fit, cfg.world.planted_effects
    rng = streams("true_fit")
    concerns = list(cfg.taxonomy.concern_ids)
    l2 = [x.id for x in cfg.products.l2]
    matrix = np.full((len(concerns), len(l2)), tf.background)
    kind = np.full(matrix.shape, "background", dtype=object)
    for j, x in enumerate(cfg.products.l2):
        for c in x.expert:
            i = concerns.index(c)
            matrix[i, j] = rng.uniform(*tf.expert)
            kind[i, j] = "expert"
    pushed = set(pe.E3_sales_push_bias.pushed)
    candidates = np.array([x.id not in pushed and x.type != "service" for x in cfg.products.l2])
    for i in range(len(concerns)):
        pool = np.flatnonzero(candidates & (kind[i] == "background"))
        k = min(tf.secondary_per_concern, len(pool))
        for j in rng.choice(pool, size=k, replace=False):
            matrix[i, j] = rng.uniform(*tf.secondary)
            kind[i, j] = "secondary"
    combos = [(concerns.index(a), concerns.index(b), l2.index(p), float(lift))
              for a, b, p, lift in pe.E2_concern_combinations.links]
    return TrueFit(concerns=concerns, l2=l2, matrix=matrix, kind=kind, combos=combos)


def customer_fit(fit: TrueFit, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per customer and L2: (appeal, fit).

    appeal: how strongly the customer's concerns pull towards the product (sum of intensity x fit, plus E2
    lifts), which sets what they take up. fit: the best fit to any concern they have, plus E2 lifts, capped
    at 1, which sets whether a take-up resolves anything.
    """
    present = intensity > 0
    appeal = intensity @ fit.matrix
    best = np.where(present[:, :, None], fit.matrix[None, :, :], 0.0).max(axis=1)
    best = np.maximum(best, fit.matrix[fit.kind == "background"].max(initial=0))
    for a, b, j, lift in fit.combos:
        both = present[:, a] & present[:, b]
        appeal[both, j] += lift
        best[both, j] += lift
    return appeal, np.minimum(best, 1.0)


def type_preference(cfg: Config, people: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    """E4: weight per customer and L2 (L2 type), the yield-seeker flag and the yield_taste median."""
    pe = cfg.world.planted_effects.E4_type_preference
    w = cfg.world.takeup_process.type_preference
    taste = people["yield_taste"].to_numpy()
    median = float(np.median(taste))
    seeker = taste > median
    types = np.array([x.type for x in cfg.products.l2], dtype=object)
    for_seekers = np.isin(types, pe.yield_seekers_prefer)
    for_others = np.isin(types, pe.others_prefer)
    weight = np.where(seeker[:, None], np.where(for_seekers, w, 1.0)[None, :], np.where(for_others, w, 1.0)[None, :])
    return weight, seeker, median


def held_away(cfg: Config, streams: Streams, people: pd.DataFrame, intensity: pd.DataFrame) -> np.ndarray:
    """E11: true wealth held at other banks, in SGD, from the spread_across_banks intensity."""
    h = cfg.world.held_away_process
    rng = streams("held_away")
    a, b = h.share
    share = np.clip(a + b * intensity["spread_across_banks"].to_numpy() + rng.normal(0, h.noise_sd, len(people)),
                    0, 0.95)
    return people["aum_start"].to_numpy() * share / (1 - share)
