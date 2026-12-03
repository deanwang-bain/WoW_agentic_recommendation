"""Deterministic rules gate. Every block or route carries a reason, which is logged with the
decision. Regulatory rules (suitability, CKA, consent, opt-out) apply to every policy; quality rules
(concentration, cooling-off, fatigue) are what P2 adds and what the ablation switches off.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from wow_nba.config import Config
from wow_nba.features.state import ObservableView

REGULATORY = ("suitability", "consent", "opt_out")
QUALITY = ("concentration", "cooling_off", "fatigue")
PUSH_ACTIONS = {"explain", "show_impact", "idea", "reinvest", "link_accounts", "execute"}
RECOMMEND_ACTIONS = {"idea", "execute", "reinvest", "rm_handoff", "hold_for_brief"}
TRADE_ACTIONS = {"idea", "execute", "reinvest"}


def anxiety_score(view: ObservableView, neg_share_7d: np.ndarray | None = None) -> np.ndarray:
    """Observable anxiety proxy (rule, not a model): the larger of recent negative-sentiment share
    (from the sentiment classifier) and a drawdown score that reaches 1 at an 8% 10-day fall."""
    dd = np.clip(-view.dd10 / 0.08, 0.0, 1.0)
    if neg_share_7d is None:
        return dd
    return np.maximum(dd, neg_share_7d)


def evaluate(
    cands: pd.DataFrame, view: ObservableView, cfg: Config, enabled: set[str],
    anxiety: np.ndarray | None = None, ticket_share: float = 0.05, push_mode: bool = True,
) -> pd.DataFrame:
    """Return one boolean column per rule (True = pass) plus `allowed`.

    `cands` needs client_idx, action, exposure_idx. Quality rules outside `enabled` always pass.
    """
    r = cfg.policies.rules
    c = cands["client_idx"].to_numpy(int)
    e = cands["exposure_idx"].to_numpy(int)
    act = cands["action"].to_numpy(str)
    is_push = np.isin(act, list(PUSH_ACTIONS)) & push_mode
    rec = np.isin(act, list(RECOMMEND_ACTIONS))
    trade = np.isin(act, list(TRADE_ACTIONS))
    out = pd.DataFrame(index=cands.index)
    out["suitability"] = ~rec | (view.exposure_risk[e] <= view.risk_profile[c])
    consent = view.clients["consent_data_sharing"].to_numpy(bool)[c]
    out["consent"] = (act != "link_accounts") | consent | (not r.link_accounts_requires_consent)
    out["opt_out"] = ~(is_push & view.opted_out[c])
    if "concentration" in enabled:
        out["concentration"] = ~trade | (view.weights[c, e] + ticket_share <= r.concentration_limit)
    else:
        out["concentration"] = True
    if "cooling_off" in enabled and anxiety is not None:
        out["cooling_off"] = ~trade | (anxiety[c] < r.cooling_off_anxiety)
    else:
        out["cooling_off"] = True
    if "fatigue" in enabled:
        out["fatigue"] = ~is_push | (view.pushes_7d[c] < cfg.pushes.max_per_week)
    else:
        out["fatigue"] = True
    out["allowed"] = out[list(REGULATORY + QUALITY)].all(axis=1)
    return out


REASONS = {
    "suitability": "block:exposure_risk_above_profile",
    "consent": "block:no_data_sharing_consent",
    "opt_out": "block:client_opted_out",
    "concentration": "block:post_trade_weight_above_limit",
    "cooling_off": "block:anxiety_above_threshold",
    "fatigue": "block:weekly_push_cap",
}


def outcomes_json(row: pd.Series, enabled: set[str], route: str = "") -> str:
    """Serialise one decision's rule outcomes: rule -> pass | block:<reason> | off."""
    d: dict[str, str] = {}
    for rule in REGULATORY + QUALITY:
        if rule in QUALITY and rule not in enabled:
            d[rule] = "off"
        else:
            d[rule] = "pass" if bool(row[rule]) else REASONS[rule]
    d["cka"] = route or "pass"
    return json.dumps(d, sort_keys=True)
