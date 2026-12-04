"""Rule-based segment (step 1, Who you are): tier, life stage and products held, as the RM tool shows them.

Available from day one and the same every time. The rules live in `models.yaml: who.rule_based`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_hp.config import Config, LifeStage


def tier_name(tier: str) -> str:
    return tier.replace("_", " ").title()


def life_stage(stages: list[LifeStage], age: np.ndarray, dependants: np.ndarray) -> np.ndarray:
    """First matching life stage per customer; the last stage has no conditions and catches the rest."""
    out = np.full(len(age), stages[-1].id, dtype=object)
    done = np.zeros(len(age), dtype=bool)
    for s in stages:
        ok = ~done
        if s.min_age is not None:
            ok &= age >= s.min_age
        if s.max_age is not None:
            ok &= age <= s.max_age
        if s.min_dependants is not None:
            ok &= dependants >= s.min_dependants
        out[ok] = s.id
        done |= ok
    return out


def rule_segments(cfg: Config, customers: pd.DataFrame, age: pd.Series, mix: pd.DataFrame) -> pd.DataFrame:
    """life_stage and rule_segment ("Premier · Family · Equities") per customer, in `mix` index order.

    `customers` is indexed by customer_id; `mix` holds L1 shares of holdings (columns are L1 ids)."""
    rb = cfg.models.who.rule_based
    cu = customers.loc[mix.index]
    stage = life_stage(rb.life_stages, age.loc[mix.index].to_numpy(), cu["dependants"].to_numpy())
    stage_name = {s.id: s.name for s in rb.life_stages}
    l1_name = {x.id: x.name for x in cfg.products.l1}
    top = mix.idxmax(axis=1)
    share = mix.max(axis=1)
    held = np.where(mix.sum(axis=1) <= 0, "No holdings",
                    np.where(share >= rb.main_holding_share, top.map(l1_name), "Diversified"))
    label = [f"{tier_name(t)} · {stage_name[s]} · {h}" for t, s, h in zip(cu["tier"], stage, held, strict=True)]
    return pd.DataFrame({"life_stage": stage, "rule_segment": label}, index=mix.index)
