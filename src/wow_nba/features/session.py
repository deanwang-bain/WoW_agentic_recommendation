"""Session features for the moment detector, from session metadata and predicted intents."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_nba.config import INTENTS

SESSION_NUMERIC = ["n_turns", "trig_push", "voice", "neg_share", "pos_share", "hour",
                   "cta_options", "cta_rm"] + [f"i_{i}" for i in INTENTS]
SESSION_CATEGORICAL = ["first_intent", "last_intent"]


def session_features(sessions: pd.DataFrame, utter_pred: pd.DataFrame) -> pd.DataFrame:
    """One row per session (indexed by session_id).

    Note: `cta` is the call-to-action the client tapped during the session; it is observable at the
    time the session reaches a decision point in this mock-up (decisions are made at session end).
    """
    up = utter_pred.sort_values(["session_id", "turn"])
    counts = pd.crosstab(up["session_id"], up["intent_pred"]).reindex(columns=list(INTENTS), fill_value=0)
    n = counts.sum(axis=1).clip(lower=1)
    shares = counts.div(n, axis=0)
    shares.columns = [f"i_{c}" for c in shares.columns]
    g = up.groupby("session_id")
    f = shares.copy()
    f["neg_share"] = g["p_neg"].mean()
    f["pos_share"] = (up["sent_pred"] == "positive").groupby(up["session_id"]).mean()
    f["first_intent"] = g["intent_pred"].first()
    f["last_intent"] = g["intent_pred"].last()
    s = sessions.set_index("session_id")
    f = f.reindex(s.index)
    f["n_turns"] = s["n_turns"].astype(float)
    f["trig_push"] = (s["triggered_by"] == "push").astype(float)
    f["voice"] = (s["channel"] == "voice").astype(float)
    f["hour"] = s["start"].dt.hour.astype(float) + s["start"].dt.minute.astype(float) / 60
    f["cta_options"] = (s["cta"] == "options").astype(float)
    f["cta_rm"] = (s["cta"] == "rm_call").astype(float)
    for c in SESSION_CATEGORICAL:
        f[c] = pd.Categorical(f[c].fillna("none"), categories=[*INTENTS, "none"])
    num = [c for c in SESSION_NUMERIC if c in f]
    f[num] = f[num].astype(float).fillna(0.0)
    f["client_id"] = s["client_id"]
    f["start"] = s["start"]
    return f


def neg_share_7d(sessions: pd.DataFrame, utter_pred: pd.DataFrame, client_ids: np.ndarray,
                 as_of: pd.Timestamp) -> np.ndarray:
    """Share of negative utterances in each client's sessions over the last 7 days (rules input)."""
    se = sessions[(sessions["start"] >= as_of - pd.Timedelta(days=7)) & (sessions["start"] < as_of)]
    if se.empty:
        return np.zeros(len(client_ids))
    up = utter_pred.merge(se[["session_id", "client_id"]], on="session_id")
    m = up.groupby("client_id")["p_neg"].mean()
    return m.reindex(client_ids).fillna(0.0).to_numpy()
