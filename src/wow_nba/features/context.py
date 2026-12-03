"""Decision-context feature matrices shared by propensity, uplift, wrapper and bandit models.

`decision_features` builds them for logged decisions (training); `candidate_features` builds the
identical columns for candidates the engine is about to score. Same columns, same categories, so
a model trained on the log scores live candidates without translation.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from wow_nba.config import SEGMENTS, STAGES
from wow_nba.contracts.schemas import MODES, NEEDS, TIERS
from wow_nba.features.client import CLIENT_FEATURES
from wow_nba.features.state import ObservableView

CTX_FIELDS = ["need_magnitude", "stance", "conviction", "w_exposure", "cash_share", "pushes_7d", "dd10",
              "hv_delta"]
NUMERIC = (["ctx_" + c for c in CTX_FIELDS] + ["lead_days", "risk_profile", "cka", "consent",
           "declared_wealth_band", "exp_risk", "risk_gap", "seg_conf"] + CLIENT_FEATURES)
CATEGORICAL = ["need", "mode", "exposure_id", "asset_class", "tier", "age_band", "segment_pred", "moment_pred"]
AGE_BANDS = ["25-34", "35-44", "45-54", "55-64", "65+"]


def _categories(exposures: pd.DataFrame) -> dict[str, list[str]]:
    return {
        "need": NEEDS, "mode": MODES, "exposure_id": list(exposures["exposure_id"]),
        "asset_class": sorted(exposures["asset_class"].unique()), "tier": TIERS, "age_band": AGE_BANDS,
        "segment_pred": [*SEGMENTS, "none"], "moment_pred": [*STAGES, "none"],
    }


def _finish(X: pd.DataFrame, exposures: pd.DataFrame) -> pd.DataFrame:
    cats = _categories(exposures)
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].fillna("none").astype(str), categories=cats[c])
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X[NUMERIC + CATEGORICAL]


def _static(clients: pd.DataFrame, exposures: pd.DataFrame, client_ids: np.ndarray,
            exposure_ids: np.ndarray) -> pd.DataFrame:
    cl = clients.set_index("client_id").loc[client_ids]
    ex = exposures.set_index("exposure_id").loc[exposure_ids]
    return pd.DataFrame({
        "risk_profile": cl["risk_profile"].to_numpy(float), "cka": cl["cka_passed"].to_numpy(float),
        "consent": cl["consent_data_sharing"].to_numpy(float),
        "declared_wealth_band": cl["declared_wealth_band"].to_numpy(float),
        "tier": cl["tier"].to_numpy(str), "age_band": cl["age_band"].to_numpy(str),
        "exposure_id": exposure_ids, "asset_class": ex["asset_class"].to_numpy(str),
        "exp_risk": ex["risk_rating"].to_numpy(float),
        "risk_gap": cl["risk_profile"].to_numpy(float) - ex["risk_rating"].to_numpy(float),
    })


def decision_features(
    decisions: pd.DataFrame, client_week: pd.DataFrame, clients: pd.DataFrame, exposures: pd.DataFrame,
    start: pd.Timestamp, moment_pred: pd.Series | None = None,
) -> pd.DataFrame:
    """Features for logged decisions, using client features as of the start of the decision week."""
    d = decisions.reset_index(drop=True)
    X = _static(clients, exposures, d["client_id"].to_numpy(str), d["exposure_id"].to_numpy(str))
    ctx = pd.DataFrame([json.loads(s) for s in d["context"]])
    for c in CTX_FIELDS:
        X["ctx_" + c] = ctx[c].to_numpy(float)
    X["lead_days"] = d["lead_days"].to_numpy(float)
    X["need"] = d["need"].to_numpy(str)
    X["mode"] = d["mode"].to_numpy(str)
    week = ((d["ts"] - start).dt.days // 7).clip(lower=0).to_numpy()
    week = np.minimum(week, client_week["week"].max())
    key = pd.DataFrame({"client_id": d["client_id"].to_numpy(), "week": week})
    cw = key.merge(client_week, on=["client_id", "week"], how="left")
    for c in CLIENT_FEATURES + ["seg_conf"]:
        X[c] = cw[c].to_numpy(float) if c in cw else np.nan
    X["segment_pred"] = cw["segment_pred"].to_numpy() if "segment_pred" in cw else "none"
    if moment_pred is not None:
        X["moment_pred"] = d["session_id"].map(moment_pred).fillna("none").to_numpy()
    else:
        X["moment_pred"] = "none"
    return _finish(X, exposures)


def candidate_features(
    cands: pd.DataFrame, view: ObservableView, client_now: pd.DataFrame,
) -> pd.DataFrame:
    """Features for candidates. `cands` has client_idx, exposure_idx, need, mode, need_magnitude,
    hv_delta, lead_days and optionally moment_pred. `client_now` is indexed by client_id."""
    c = cands["client_idx"].to_numpy(int)
    e = cands["exposure_idx"].to_numpy(int)
    cid = view.clients["client_id"].to_numpy(str)[c]
    eid = np.array(view.exposure_ids)[e]
    X = _static(view.clients, view.exposures, cid, eid)
    cash_share = np.divide(view.cash_sgd, view.aum, out=np.zeros(view.n), where=view.aum > 0)
    X["ctx_need_magnitude"] = cands["need_magnitude"].to_numpy(float)
    X["ctx_stance"] = view.stance[e].astype(float)
    X["ctx_conviction"] = view.conviction[e].astype(float)
    X["ctx_w_exposure"] = view.weights[c, e]
    X["ctx_cash_share"] = cash_share[c]
    X["ctx_pushes_7d"] = view.pushes_7d[c].astype(float)
    X["ctx_dd10"] = view.dd10[c]
    X["ctx_hv_delta"] = cands["hv_delta"].to_numpy(float)
    X["lead_days"] = cands["lead_days"].to_numpy(float)
    X["need"] = cands["need"].to_numpy(str)
    X["mode"] = cands["mode"].to_numpy(str)
    cn = client_now.reindex(cid)
    for col in CLIENT_FEATURES + ["seg_conf"]:
        X[col] = cn[col].to_numpy(float) if col in cn else np.nan
    X["segment_pred"] = cn["segment_pred"].to_numpy() if "segment_pred" in cn else "none"
    X["moment_pred"] = cands["moment_pred"].to_numpy() if "moment_pred" in cands else "none"
    return _finish(X, view.exposures)
