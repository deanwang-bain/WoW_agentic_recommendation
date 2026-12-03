"""Rule-based concerns (step 2, What matters to you): each rule in `taxonomy.yaml` evaluated as written.

Reads only `concerns_rule`, so it runs the same on synthetic and real data. Missing inputs (for example a
plan that is only on file after a fact-find) make a rule not fire, never fire by default.
"""

from __future__ import annotations

import pandas as pd

from wow_hp.config import Config


def rule_concerns(cfg: Config) -> list[str]:
    """Concerns the rule-based track can measure, in taxonomy order."""
    return [c.id for c in cfg.taxonomy.concerns if c.rule]


def fired(cfg: Config, concerns_rule: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per rule-measurable concern, aligned with `concerns_rule`'s rows."""
    out = {}
    for c in cfg.taxonomy.concerns:
        if c.rule:
            out[c.id] = concerns_rule.eval(c.rule).astype("boolean").fillna(False).astype(bool).to_numpy()
    return pd.DataFrame(out, index=concerns_rule.index)
