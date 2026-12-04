"""The concern profile step 3 matches on: one value in [0, 1] per concern and customer, at any month end.

Built from step 2 at that month end, with the step 2 concern models applied to that month's inputs:
- the AI-based concern score;
- 1 where the rule-based concern fires and the rule can judge;
- 1 for a concern with no rule that the customer named in an avatar ask or an RM note (its concern model
  leaves its own mentions out, so the mention is added back here).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.features.goals import GoalInputs
from wow_hp.models.goals import GoalModels


def concern_scores_at(cfg: Config, inputs: GoalInputs, models: GoalModels) -> pd.DataFrame:
    """Customers x concerns: the step 2 concern models applied to one month end's inputs."""
    out = {}
    for c in cfg.taxonomy.concern_ids:
        m = models.concerns[c]
        if m is None:  # one class only when it was trained: a constant
            out[c] = np.zeros(len(inputs.x))
        else:
            out[c] = m.predict_proba(inputs.x[models.concern_features[c]])[:, 1]
    return pd.DataFrame(out, index=inputs.x.index)


def concern_profile(cfg: Config, inputs: GoalInputs, scores: pd.DataFrame) -> pd.DataFrame:
    prof = scores.reindex(columns=cfg.taxonomy.concern_ids).copy()
    for c in cfg.taxonomy.concern_ids:
        if c in inputs.rule.columns:
            fires = (inputs.rule[c] & inputs.evaluable[c]).to_numpy(dtype=bool)
            prof.loc[fires, c] = 1.0
        else:
            prof.loc[(inputs.mentions[c] > 0).to_numpy(), c] = 1.0
    return prof.clip(0, 1)
