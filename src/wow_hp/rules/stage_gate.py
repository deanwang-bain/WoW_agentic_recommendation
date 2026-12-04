"""Step 6, rule-based: what each stage lets WoW do (policies.yaml: stage_gate).

Monitor and review stays quiet unless a material trigger is live; Plan answers planning questions and may show
products inside the plan; Understand explains what is happening and why, with no products; Optimize shows
the step 4 picks; Transact nudges to execute.
"""

from __future__ import annotations

import numpy as np

from wow_hp.config import Config


def gated_action(cfg: Config, stage: np.ndarray, trigger_live: np.ndarray) -> np.ndarray:
    """The action each stage allows, given whether a material trigger is live."""
    out = np.empty(len(stage), dtype=object)
    for s, g in cfg.policies.stage_gate.items():
        sel = stage == s
        out[sel] = g.does
        if g.on_trigger:
            out[sel & trigger_live] = g.on_trigger
    return out


def products_allowed(cfg: Config, stage: np.ndarray) -> np.ndarray:
    """True where the stage may show products (inside the plan counts)."""
    ok = {s: g.show_products is not False for s, g in cfg.policies.stage_gate.items()}
    return np.array([ok[s] for s in stage], dtype=bool)


def stage_text(cfg: Config, stage: str) -> str:
    return cfg.policies.stage_gate[stage].action
