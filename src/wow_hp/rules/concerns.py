"""Rule-based concerns (step 2, What matters to you): each rule in `taxonomy.yaml` evaluated as written.

Reads only `concerns_rule`, so it runs the same on synthetic and real data. Missing inputs (for example a
plan that is only on file after a fact-find) make a rule not fire, never fire by default.
"""

from __future__ import annotations

import re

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


def rule_inputs(cfg: Config, concerns_rule: pd.DataFrame) -> dict[str, list[str]]:
    """The `concerns_rule` columns each rule reads, from the rule text in `taxonomy.yaml`."""
    return {c.id: [col for col in concerns_rule.columns if re.search(rf"\b{re.escape(col)}\b", c.rule)]
            for c in cfg.taxonomy.concerns if c.rule}


def evaluable(cfg: Config, concerns_rule: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per rule: are all its inputs on file? Where not, a rule that did not fire is unknown,
    not a "no" (for example idle cash needs the planned cash share from a fact-find)."""
    cols = rule_inputs(cfg, concerns_rule)
    return pd.DataFrame({c: concerns_rule[need].notna().all(axis=1).to_numpy() for c, need in cols.items()},
                        index=concerns_rule.index)
