"""Fit every model from the observable history (M3-M5) and cache model-derived features.

Order matters: intent -> client features -> segmentation -> session features -> moment ->
decision features -> propensity, uplift (T, X, naive), wrapper, share-of-wallet. Splits are by
client so test metrics are out-of-sample. Only observable metrics are computed here; recovery of
planted truth is measured separately in evaluation/truth_check.py.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, roc_auc_score

from wow_nba import contracts
from wow_nba.config import Config
from wow_nba.decision.engine import ELIGIBLE
from wow_nba.evaluation.hit_ladder import complete_window
from wow_nba.features.client import CLIENT_FEATURES, weekly_client_features
from wow_nba.features.context import CATEGORICAL, NUMERIC, _categories, _static, decision_features
from wow_nba.features.session import session_features
from wow_nba.models import registry
from wow_nba.models.bandit import fit_warm_start
from wow_nba.models.intent import IntentClassifier
from wow_nba.models.moment import MomentDetector
from wow_nba.models.propensity import PropensityModel
from wow_nba.models.segmentation import Segmenter
from wow_nba.models.sow import SoWModel, band
from wow_nba.models.uplift import UpliftModel, qini_coefficient
from wow_nba.models.wrapper import WrapperModel

WRAPPER_FEATURES = ["risk_profile", "cka", "declared_wealth_band", "exp_risk", "risk_gap", "seg_conf",
                    *CLIENT_FEATURES, "tier", "exposure_id", "asset_class", "segment_pred"]


def _split(ids: pd.Series, share: float = 0.2, salt: str = "split") -> np.ndarray:
    """Deterministic client-level test split."""
    u = ids.map(lambda s: int(hashlib.sha256(f"{salt}:{s}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
    return (u < share).to_numpy()


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(p, bins, duplicates="drop")
    return pd.DataFrame({"p": p, "y": y}).groupby(q, observed=True).agg(
        n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")).reset_index(drop=True)


def random_arm(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Rows usable for uplift and their arm.

    Control = the global holdout, assigned by a client hash that is independent of everything else.
    Treated = every action the logging policy delivered (greedy, explored or local holdout). Its
    choice depends only on logged context plus logged randomisation (propensity stored), so given
    the features the treated and control arms are exchangeable. Greedy rows are needed: the
    logging policy almost always reinvests at maturity and proposes linking on a held-away gap,
    so explored rows alone are too few to fit those actions. RM-discretion rows are excluded
    because the RM chooses on information the log does not hold (P10).
    """
    p0 = (d["policy"] == "P0_wow_today_proxy").to_numpy()
    treated = p0 & d["delivered"].to_numpy()
    control = p0 & (d["holdout_flag"] == "global").to_numpy()
    arm = np.where(control, "control", d["action"].to_numpy(str))
    return treated | control, arm


def train_all(cfg: Config, log: Callable[[str], None] = print) -> list[str]:
    st = {t: contracts.read(t) for t in ("clients", "exposures", "products", "product_exposures")}
    h = {t: contracts.read(t) for t in ("decisions", "transactions", "sessions", "utterances", "client_events",
                                        "holdings", "utterance_labels", "session_labels", "outcomes")}
    start = pd.Timestamp(cfg.world.calendar.start)
    n_weeks = cfg.world.calendar.history_weeks
    metrics: dict = {}
    fdir = registry.features_dir()

    # 1. Intent and sentiment on half the labelled sessions; the other half trains the moment model.
    ul = h["utterance_labels"].merge(h["utterances"], on=["session_id", "turn"])
    half = _split(ul["session_id"], 0.5, "intent")
    clf = IntentClassifier().fit(list(ul.loc[~half, "text"]), ul.loc[~half, "intent"].to_numpy(),
                                 ul.loc[~half, "sentiment"].to_numpy())
    ip, sp, _ = clf.predict(list(ul.loc[half, "text"]))
    metrics["intent_acc_labelled_holdout"] = float((ip == ul.loc[half, "intent"]).mean())
    metrics["sentiment_acc_labelled_holdout"] = float((sp == ul.loc[half, "sentiment"]).mean())
    registry.save("intent", clf)
    u = h["utterances"]
    i_all, s_all, neg = clf.predict(list(u["text"]))
    utter_pred = pd.DataFrame({"session_id": u["session_id"], "turn": u["turn"], "intent_pred": i_all,
                               "sent_pred": s_all, "p_neg": neg})
    utter_pred.to_parquet(fdir / "utter_pred.parquet", index=False)
    log(f"intent: holdout accuracy {metrics['intent_acc_labelled_holdout']:.3f}")

    # 2. Weekly client features (overnight batch) and segmentation.
    tables = {**h, **st}
    cw = weekly_client_features(st["clients"], start, n_weeks + 1, tables, utter_pred, log)
    last = cw[cw["week"] == n_weeks].set_index("client_id")
    seg = Segmenter().fit(last)
    lab, conf = seg.predict(cw)
    cw["segment_pred"], cw["seg_conf"] = lab, conf
    cw.to_parquet(fdir / "client_week.parquet", index=False)
    registry.save("segmentation", seg)
    metrics["segment_mix"] = pd.Series(lab[cw["week"] == n_weeks]).value_counts(normalize=True).round(3).to_dict()
    log(f"segmentation: mix {metrics['segment_mix']}")

    # 3. Session features and moment detector.
    sf = session_features(h["sessions"], utter_pred)
    wk = ((sf["start"] - start).dt.days // 7).clip(lower=0, upper=n_weeks)
    seg_key = cw.set_index(["client_id", "week"])["segment_pred"]
    sf["segment_pred"] = seg_key.reindex(pd.MultiIndex.from_arrays([sf["client_id"], wk])).to_numpy()
    sl = h["session_labels"].set_index("session_id")["stage"]
    lab_sess = sf.index.intersection(sl.index)
    in_b = pd.Series(_split(pd.Series(lab_sess), 0.5, "intent"), index=lab_sess)
    sess_b = in_b[in_b].index  # sessions whose utterances the intent model did not train on
    tr_b = _split(pd.Series(sess_b), 0.25, "moment")
    md = MomentDetector().fit(sf.loc[sess_b[~tr_b]], sl.loc[sess_b[~tr_b]].to_numpy())
    pred_b = md.predict(sf.loc[sess_b[tr_b]])
    metrics["moment_macro_f1_labelled_holdout"] = float(f1_score(sl.loc[sess_b[tr_b]], pred_b, average="macro"))
    registry.save("moment", md)
    moment_pred = pd.Series(md.predict(sf), index=sf.index, name="moment_pred")
    moment_pred.to_frame().to_parquet(fdir / "session_moment.parquet")
    log(f"moment: holdout macro-F1 {metrics['moment_macro_f1_labelled_holdout']:.3f}")

    # 4. Decision features; drop censored outcomes.
    d = h["decisions"].merge(h["outcomes"], on="rec_id")
    end = h["transactions"]["ts"].max()
    d = d[complete_window(d, h["outcomes"], end)].reset_index(drop=True)
    X = decision_features(d, cw, st["clients"], st["exposures"], start, moment_pred)
    y = d["exposure_hit"].to_numpy(bool)
    test = _split(d["client_id"])
    X.to_parquet(fdir / "decision_X.parquet", index=False)
    d[["rec_id", "client_id", "policy", "action", "need", "mode", "delivered", "explored", "holdout_flag",
       "exposure_hit", "logging_propensity", "exposure_id", "hit_value"]].assign(test=test).to_parquet(
        fdir / "decision_meta.parquet", index=False)

    # 5. Propensity on the P0 log.
    p0 = (d["policy"] == "P0_wow_today_proxy").to_numpy()
    prop = PropensityModel().fit(X[p0 & ~test], y[p0 & ~test])
    pp = prop.predict(X[p0 & test])
    metrics["propensity_auc"] = float(roc_auc_score(y[p0 & test], pp))
    metrics["propensity_calibration"] = calibration_table(pp, y[p0 & test]).round(4).to_dict("list")
    registry.save("propensity", prop)
    log(f"propensity: AUC {metrics['propensity_auc']:.3f}")

    # 6. Uplift on the randomised arm (T and X), and a naive version on everything (P10).
    ra, arm = random_arm(d)
    qini: dict[str, dict[str, float]] = {}
    models = {}
    for kind in ("T", "X"):
        m = UpliftModel(kind).fit(X[ra & ~test], arm[ra & ~test], y[ra & ~test])
        models[kind] = m
        qini[kind] = {}
        for a in m.actions:
            rows = ra & test & ((arm == a) | ((arm == "control") & d["need"].isin(m.needs_for[a]).to_numpy()))
            if (arm[rows] == a).sum() < 30:
                continue
            s = m.predict(X[rows], a)
            qini[kind][a] = qini_coefficient(y[rows], arm[rows] == a, s)
        registry.save(f"uplift_{kind}", m)
    metrics["qini"] = qini
    best = max(("T", "X"), key=lambda k: np.mean(list(qini[k].values()) or [0]))
    metrics["uplift_choice"] = best
    log(f"uplift: Qini T {np.mean(list(qini['T'].values())):.4f}, X {np.mean(list(qini['X'].values())):.4f}; using {best}")
    # Bandit warm start (P3) on the same rows: one linear arm per action plus the control arm.
    bc = cfg.policies.bandit
    arms = sorted({a for acts in ELIGIBLE.values() for a in acts}) + ["control"]
    ts = fit_warm_start(X[ra], arm[ra], y[ra], arms, bc.warm_weight)
    ts.noise_var, ts.scale = bc.noise_var, bc.posterior_scale
    registry.save("bandit", ts)
    # Same warm start on training clients only, so off-policy evaluation can score P3 out of sample.
    ts_ope = fit_warm_start(X[ra & ~test], arm[ra & ~test], y[ra & ~test], arms, bc.warm_weight)
    ts_ope.noise_var, ts_ope.scale = bc.noise_var, bc.posterior_scale
    registry.save("bandit_ope", ts_ope)
    log(f"bandit: warm start on {int(ra.sum()):,} rows, {len(arms)} arms, d={ts.d}")
    naive_rows = (d["delivered"].to_numpy() | (d["holdout_flag"] == "global").to_numpy())
    naive_arm = np.where(d["holdout_flag"] == "global", "control", d["action"].to_numpy(str))
    registry.save("uplift_naive", UpliftModel("T").fit(X[naive_rows & ~test], naive_arm[naive_rows & ~test],
                                                       y[naive_rows & ~test]))

    # 7. Wrapper preference from buys.
    tx = h["transactions"]
    buys = tx[tx["side"] == "buy"].merge(st["products"][["product_id", "wrapper", "primary_exposure"]], on="product_id")
    buys = buys.reset_index(drop=True)
    WX = wrapper_features(buys["client_id"].to_numpy(str), buys["primary_exposure"].to_numpy(str),
                          buys["ts"], cw, st, start)
    wtest = _split(buys["client_id"])
    wrappers = list(cfg.exposures.wrappers)
    wm = WrapperModel(wrappers).fit(WX[~wtest], buys.loc[~wtest, "wrapper"].to_numpy())
    avail = wrapper_availability(st, cfg)[buys.loc[wtest, "primary_exposure"].to_numpy()]
    pw = wm.predict_proba(WX[wtest], avail)
    yt = np.array([wrappers.index(w) for w in buys.loc[wtest, "wrapper"]])
    pw_c = np.clip(pw, 1e-6, 1)
    metrics["wrapper_logloss"] = float(log_loss(yt, pw_c / pw_c.sum(axis=1, keepdims=True), labels=list(range(len(wrappers)))))
    freq = pd.crosstab(buys.loc[~wtest, "primary_exposure"], buys.loc[~wtest, "wrapper"], normalize="index")
    freq = freq.reindex(columns=wrappers, fill_value=0)
    base = freq.reindex(buys.loc[wtest, "primary_exposure"]).fillna(1 / len(wrappers)).to_numpy()
    base = np.clip(base, 1e-6, 1)
    metrics["wrapper_logloss_exposure_baseline"] = float(log_loss(yt, base / base.sum(axis=1, keepdims=True),
                                                                  labels=list(range(len(wrappers)))))
    registry.save("wrapper", wm)
    pd.DataFrame({"test": wtest}).to_parquet(fdir / "wrapper_split.parquet", index=False)
    log(f"wrapper: log-loss {metrics['wrapper_logloss']:.3f} vs exposure baseline {metrics['wrapper_logloss_exposure_baseline']:.3f}")

    # 8. Share-of-wallet from clients who linked accounts.
    ce = h["client_events"]
    link = ce[ce["type"] == "accounts_linked"].drop_duplicates("client_id")
    SX_all = sow_features(cw[cw["week"] == n_weeks].set_index("client_id"), st["clients"])
    lw = ((link["ts"] - start).dt.days // 7).clip(0, n_weeks)
    at_link = cw.set_index(["client_id", "week"]).reindex(pd.MultiIndex.from_arrays([link["client_id"], lw]))
    aum = np.expm1(at_link["log_aum"].to_numpy())
    share = link["amount_sgd"].to_numpy() / (link["amount_sgd"].to_numpy() + np.maximum(aum, 1))
    SX = sow_features(at_link.reset_index(level=1, drop=True), st["clients"])
    stest = _split(link["client_id"])
    sw = SoWModel().fit(SX[~stest], band(share[~stest]))
    if stest.any():
        metrics["sow_mae_linked_holdout"] = float(np.abs(sw.predict(SX[stest]) - band(share[stest])).mean())
    metrics["sow_labels"] = int(len(link))
    registry.save("sow", sw)
    pd.DataFrame({"client_id": SX_all.index, "sow_band": sw.predict(SX_all)}).to_parquet(fdir / "sow_pred.parquet", index=False)
    log(f"share-of-wallet: {len(link)} labelled clients")

    (registry.model_dir() / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    return ["intent", "segmentation", "moment", "propensity", "uplift_T", "uplift_X", "uplift_naive",
            "bandit", "wrapper", "sow"]


def wrapper_features(client_ids: np.ndarray, exposure_ids: np.ndarray, ts: pd.Series | pd.Timestamp,
                     cw: pd.DataFrame, st: dict[str, pd.DataFrame], start: pd.Timestamp,
                     client_now: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features for the wrapper model: client behaviour as of the week, plus exposure."""
    X = _static(st["clients"], st["exposures"], client_ids, exposure_ids)
    if client_now is not None:
        cn = client_now.reindex(client_ids)
    else:
        wk = ((pd.Series(ts) - start).dt.days // 7).clip(lower=0, upper=cw["week"].max()).to_numpy()
        cn = cw.set_index(["client_id", "week"]).reindex(pd.MultiIndex.from_arrays([client_ids, wk]))
    for c in CLIENT_FEATURES + ["seg_conf"]:
        X[c] = cn[c].to_numpy(float)
    X["segment_pred"] = cn["segment_pred"].to_numpy()
    cats = _categories(st["exposures"])
    for c in ("tier", "exposure_id", "asset_class", "segment_pred"):
        X[c] = pd.Categorical(pd.Series(X[c]).fillna("none").astype(str), categories=cats[c])
    return X[WRAPPER_FEATURES]


def wrapper_availability(st: dict[str, pd.DataFrame], cfg: Config) -> _AvailLookup:
    """Which wrappers can deliver each exposure (from the shelf), as a 0/1 lookup by exposure id."""
    pr = st["products"]
    wrappers = list(cfg.exposures.wrappers)
    m = (pd.crosstab(pr["primary_exposure"], pr["wrapper"]).reindex(columns=wrappers, fill_value=0) > 0)
    return _AvailLookup(m.astype(float).reindex(st["exposures"]["exposure_id"], fill_value=0.0))


class _AvailLookup:
    def __init__(self, m: pd.DataFrame) -> None:
        self.m = m

    def __getitem__(self, exposure_ids: np.ndarray) -> np.ndarray:
        return self.m.loc[exposure_ids].to_numpy()


def sow_features(cw_rows: pd.DataFrame, clients: pd.DataFrame) -> pd.DataFrame:
    cl = clients.set_index("client_id").loc[cw_rows.index]
    X = cw_rows[["log_aum", "ha_heuristic", "transfers_in_90d", "transfers_out_90d", "inflow_to_aum",
                 "log_trades_pw", "n_positions", "cash_share"]].copy()
    X["declared_wealth_band"] = cl["declared_wealth_band"].to_numpy(float)
    X["age_num"] = cl["age_band"].str[:2].astype(float).to_numpy()
    X["consent"] = cl["consent_data_sharing"].to_numpy(float)
    X["tier_num"] = cl["tier"].map({"emerging_affluent": 0, "premier": 1, "premier_private": 2}).to_numpy(float)
    return X


__all__ = ["train_all", "random_arm", "wrapper_features", "wrapper_availability", "sow_features",
           "NUMERIC", "CATEGORICAL"]
