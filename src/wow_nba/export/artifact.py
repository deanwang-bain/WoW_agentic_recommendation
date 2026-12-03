"""Export `exports/artifact_data.json` for the HTML artifact (design section 9).

- **moments (20):** predicted segment x predicted decision stage (4 x 5). For each: how often it
  occurs, the incremental value of recommending at that moment (model-scored on the P0 log, with
  the randomised observed lift beside it), and a coverage proxy (share of those sessions where
  P0 vs P2 made a recommendation in the forward runs).
- **presets:** for each predicted segment x need (events) and segment x stage (conversation), the
  real model scores per action (uplift, P(hit), expected incremental value), P2's choice and
  WoW-today's choice. They replace the hand-set weights in the artifact's simulator.
- **policies:** the forward-simulation headline per policy.

Observable data and trained models only; no truth.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from wow_nba import contracts
from wow_nba.config import DISCLAIMER, SEGMENTS, STAGES, Config, repo_root
from wow_nba.decision.engine import ELIGIBLE
from wow_nba.features.session import session_features
from wow_nba.models import registry
from wow_nba.models.train import wrapper_availability, wrapper_features

P0, P2 = "P0_wow_today_proxy", "P2_uplift_rules"
STAGE_LABEL = {"Monitor": "checking in", "Learn": "trying to understand a move", "Explore": "browsing ideas",
               "Consider": "weighing options", "Act": "ready to act"}
SEG_LABEL = {"AD": "Active Director", "VA": "Validator", "BD": "Delegator", "PR": "Preserver"}


def _session_moments(run: str, seg_of: pd.Series) -> pd.DataFrame:
    """Predicted segment and moment for every session of a run (intent model -> moment model)."""
    se = contracts.read("sessions", run)
    ut = contracts.read("utterances", run)
    ip, sp, pn = registry.load("intent").predict(list(ut["text"]))
    up = pd.DataFrame({"session_id": ut["session_id"], "turn": ut["turn"], "intent_pred": ip, "sent_pred": sp,
                       "p_neg": pn})
    sf = session_features(se, up)
    sf["segment_pred"] = seg_of.reindex(sf["client_id"]).to_numpy()
    sf["moment_pred"] = registry.load("moment").predict(sf)
    return sf[["client_id", "segment_pred", "moment_pred"]].reset_index()


def _values(cfg: Config, meta: pd.DataFrame, cw: pd.DataFrame) -> np.ndarray:
    st = {t: contracts.read(t) for t in ("clients", "exposures", "products", "product_exposures")}
    wrappers = list(cfg.exposures.wrappers)
    margin = st["products"].groupby("wrapper")["margin_bps"].mean() / 1e4
    margin = margin.reindex(wrappers).fillna(margin.mean()).to_numpy(float)
    start = pd.Timestamp(cfg.world.calendar.start)
    WX = wrapper_features(meta["client_id"].to_numpy(str), meta["exposure_id"].to_numpy(str), meta["ts"], cw,
                          st, start)
    W = registry.load("wrapper").predict_proba(WX, wrapper_availability(st, cfg)[meta["exposure_id"].to_numpy(str)])
    tier = st["clients"].set_index("client_id").loc[meta["client_id"], "tier"].to_numpy(str)
    ticket = np.array([cfg.policies.value.expected_ticket_sgd[t] for t in tier])
    return ticket * (W @ margin)


def _model_scores(cfg: Config) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """P0-log decisions with model uplift, P(hit) and value for every eligible action."""
    fdir = registry.features_dir()
    meta = pd.read_parquet(fdir / "decision_meta.parquet")
    X = pd.read_parquet(fdir / "decision_X.parquet")
    keep = (meta["policy"] == P0).to_numpy()
    meta, X = meta[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
    meta["ts"] = contracts.read("decisions", columns=["rec_id", "ts"]).set_index("rec_id").loc[meta["rec_id"], "ts"].to_numpy()
    meta["segment_pred"] = X["segment_pred"].astype(str).to_numpy()
    meta["moment_pred"] = X["moment_pred"].astype(str).to_numpy()
    cw = pd.read_parquet(fdir / "client_week.parquet")
    value = _values(cfg, meta, cw) * (1 + cfg.policies.ranker.fit_weight * X["ctx_stance"].to_numpy(float))
    metrics = json.loads((registry.model_dir() / "metrics.json").read_text())
    up = registry.load(f"uplift_{metrics.get('uplift_choice', 'T')}")
    prop = registry.load("propensity").predict(X)
    acts = sorted({a for v in ELIGIBLE.values() for a in v})
    scores = {a: up.predict(X, a) for a in acts}
    meta["value"], meta["p_hit"] = value, prop
    return meta, scores


def _moments(cfg: Config, meta: pd.DataFrame, scores: dict[str, np.ndarray], seg_of: pd.Series) -> list[dict]:
    conv = meta["mode"] == "conversation"
    cands = ELIGIBLE["conversation"]
    U = np.column_stack([scores[a] for a in cands])
    best_u = U.max(axis=1)
    best_a = np.array(cands)[U.argmax(axis=1)]
    sess_h = _session_moments("history", seg_of)
    freq = sess_h.groupby(["segment_pred", "moment_pred"]).size()
    cover: dict[str, pd.Series] = {}
    for pol in (P0, P2):
        run = contracts.forward_run(pol)
        if not contracts.exists("decisions", run):
            continue
        sm = _session_moments(run, seg_of)
        d = contracts.read("decisions", run, columns=["session_id", "mode"])
        made = set(d.loc[d["mode"] == "conversation", "session_id"].dropna())
        sm["rec"] = sm["session_id"].isin(made)
        cover[pol] = sm.groupby(["segment_pred", "moment_pred"])["rec"].mean()
    out = []
    for s in SEGMENTS:
        for t in STAGES:
            m = (conv & (meta["segment_pred"] == s) & (meta["moment_pred"] == t)).to_numpy()
            dl = m & meta["delivered"].to_numpy()
            ho = m & (meta["holdout_flag"] == "global").to_numpy()
            obs = (float(meta.loc[dl, "exposure_hit"].mean() - meta.loc[ho, "exposure_hit"].mean())
                   if dl.sum() >= 20 and ho.sum() >= 20 else None)
            acts, counts = np.unique(best_a[m], return_counts=True) if m.any() else (np.array([]), np.array([]))
            out.append({
                "id": f"{s}-{t}", "segment": s, "segment_label": SEG_LABEL[s], "stage": t,
                "label": f"{SEG_LABEL[s]}, {STAGE_LABEL[t]}",
                "frequency": float(freq.get((s, t), 0) / max(len(sess_h), 1)),
                "sessions_history": int(freq.get((s, t), 0)),
                "incremental_hit_rate_model": float(best_u[m].mean()) if m.any() else None,
                "incremental_value_sgd_model": float((best_u[m] * meta.loc[m, "value"]).mean()) if m.any() else None,
                "observed_lift_randomised": obs, "observed_n": int(dl.sum() + ho.sum()),
                "best_action_model": str(acts[counts.argmax()]) if len(acts) else None,
                "recommend_under_p2": STAGES.index(t) >= STAGES.index(cfg.policies.ranker.recommend_from_stage),
                "coverage": {p.split("_")[0]: (float(c.get((s, t), np.nan)) if (s, t) in c.index else None)
                             for p, c in cover.items()},
            })
    return out


def _presets(cfg: Config, meta: pd.DataFrame, scores: dict[str, np.ndarray]) -> list[dict]:
    cost = cfg.policies.ranker.push_cost_sgd
    out = []
    for s in SEGMENTS:
        for need, acts in ELIGIBLE.items():
            if need == "conversation":
                ctxs = [("conversation", t, (meta["mode"] == "conversation") & (meta["moment_pred"] == t)) for t in STAGES]
            else:
                ctxs = [("event", need, (meta["mode"] == "event") & (meta["need"] == need))]
            for mode, ctx, mask in ctxs:
                m = (mask & (meta["segment_pred"] == s)).to_numpy()
                if m.sum() < 30:
                    continue
                val = float(meta.loc[m, "value"].mean())
                row = {a: {"uplift": float(scores[a][m].mean()), "eiv_sgd": float((scores[a][m] * meta.loc[m, "value"]).mean())}
                       for a in acts}
                p2 = max(row, key=lambda a: row[a]["eiv_sgd"])
                out.append({
                    "segment": s, "mode": mode, "context": ctx, "n": int(m.sum()),
                    "p_hit_no_contact_model": float(meta.loc[m, "p_hit"].mean()), "value_per_hit_sgd": val,
                    "actions": row, "p2_choice": p2 if (mode == "conversation" or row[p2]["eiv_sgd"] >= cost) else "none",
                    "p0_choice": acts[0],
                })
    return out


def _policies(cfg: Config) -> list[dict]:
    from wow_nba.evaluation.compare import policy_table, runs

    rs = runs(cfg)
    if not rs:
        return []
    pt, _ = policy_table(cfg, rs, contracts.read("clients"))
    return json.loads(pt.to_json(orient="records"))


def export(cfg: Config) -> str:
    seg_of = (pd.read_parquet(registry.features_dir() / "client_week.parquet")
              .sort_values("week").groupby("client_id")["segment_pred"].last())
    meta, scores = _model_scores(cfg)
    metrics = json.loads((registry.model_dir() / "metrics.json").read_text())
    data = {
        "disclaimer": DISCLAIMER,
        "world": {"clients": int(cfg.world.clients.n), "history_weeks": cfg.world.calendar.history_weeks,
                  "forward_weeks": cfg.world.calendar.forward_weeks, "seed": cfg.world.seed},
        "moments": _moments(cfg, meta, scores, seg_of),
        "presets": _presets(cfg, meta, scores),
        "policies": _policies(cfg),
        "models": {k: metrics[k] for k in ("intent_acc_labelled_holdout", "moment_macro_f1_labelled_holdout",
                                           "propensity_auc", "uplift_choice", "segment_mix", "wrapper_logloss",
                                           "sow_mae_linked_holdout") if k in metrics},
    }
    path = Path(repo_root()) / "exports" / "artifact_data.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(data), indent=2, default=float, allow_nan=False))
    return str(path)


def _clean(x: object) -> object:
    """NaN is not valid JSON; the artifact reads null as 'not enough data'."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x
