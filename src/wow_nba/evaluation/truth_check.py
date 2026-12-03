"""Truth check: the ONLY module outside the simulator allowed to read simulator ground truth.

It compares what the observable measurement and the models recover against the planted truth:
world summary (M1), planted effects visible in the randomised arm (M2), and model recovery (M3-M5).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from wow_nba import contracts
from wow_nba.config import SEGMENTS, Config
from wow_nba.evaluation.data import load_run, load_static
from wow_nba.evaluation.reporting import diff_ci, pct, table, write_report

IDEA_LIKE = ["idea", "execute", "reinvest"]


def _truth(name: str, run: str = "history") -> pd.DataFrame:
    return contracts.read(name, run)


def _joined(run: str = "history") -> pd.DataFrame:
    d = contracts.read("decisions", run)
    o = contracts.read("outcomes", run)
    te = _truth("truth_effects", run)
    df = d.merge(o, on="rec_id").merge(te, on="rec_id")
    df["arm"] = np.where(df["holdout_flag"] == "global", "holdout", "delivered")
    return df


def strat_diff(df: pd.DataFrame, by: list[str], y: str = "exposure_hit", min_n: int = 5) -> dict:
    """Delivered minus global holdout within strata (client-randomised), weighted by delivered n."""
    rows = []
    for _, g in df.groupby(by, observed=True):
        a = g.loc[g["arm"] == "delivered", y].astype(float).to_numpy()
        b = g.loc[g["arm"] == "holdout", y].astype(float).to_numpy()
        if len(a) >= min_n and len(b) >= min_n:
            rows.append((len(a), a.mean() - b.mean(), a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b),
                         g.loc[g["arm"] == "delivered", "true_cate"].mean()))
    if not rows:
        return {"n": 0, "diff": np.nan, "ci": np.nan, "truth": np.nan}
    n, d, v, t = (np.array(x, dtype=float) for x in zip(*rows, strict=True))
    w = n / n.sum()
    return {"n": int(n.sum()), "diff": float((w * d).sum()), "ci": float(1.96 * np.sqrt((w**2 * v).sum())),
            "truth": float((w * t).sum())}


def _fmt(r: dict) -> list:
    return [r["n"], r["diff"], r["ci"], r["truth"]]


# ------------------------------------------------------------------------------ M1
def m1_report(cfg: Config) -> str:
    st = load_static()
    tc = _truth("truth_clients")
    cl = st["clients"].merge(tc, on="client_id")
    run = load_run("history", ["transactions", "sessions", "client_events", "holdings", "decisions"])
    weeks = cfg.world.calendar.history_weeks
    secs = []

    seg = cl.groupby("segment").agg(
        clients=("client_id", "size"), risk_profile=("risk_profile", "mean"),
        risk_appetite_true=("risk_appetite", "mean"), self_direction=("self_direction", "mean"),
        digital=("digital_affinity", "mean"), held_away=("held_away_share", "mean"),
        yield_taste=("yield_enhancement_taste", "mean"), cka_passed=("cka_passed", "mean"),
        trade_rate_per_week=("trade_rate", lambda x: 7 * x.mean()),
    ).reindex(SEGMENTS)
    secs.append("## Clients by true segment\n" + table(seg, index=True))
    tier = cl.groupby("tier").agg(clients=("client_id", "size"),
                                  median_total_wealth=("total_wealth_sgd", "median")).reset_index()
    secs.append("## Tiers\n" + table(tier, "{:,.0f}"))

    pr = st["products"]
    start = pd.Timestamp(cfg.world.calendar.start)
    days = pd.date_range(start, periods=weeks, freq="7D")
    live = [((pr["launch"] <= d) & (pr["expiry"].isna() | (pr["expiry"] >= d))).sum() for d in days]
    notes = pr[pr["wrapper"] == "structured_note"]
    nl = notes[(notes["launch"] >= start) & (notes["launch"] < start + pd.Timedelta(weeks=weeks))]
    mix = pr[(pr["launch"] <= start) & (pr["expiry"].isna() | (pr["expiry"] >= start))]["wrapper"].value_counts()
    secs.append(
        "## Shelf\n"
        f"- Products ever on the shelf: {len(pr)}; live per week: mean {np.mean(live):.0f}, "
        f"min {min(live)}, max {max(live)} (target {cfg.world.shelf.live_products_target}).\n"
        f"- Structured notes launched in history: {len(nl)} ({len(nl) / weeks:.1f} per week); each sits on "
        f"the shelf for {cfg.world.shelf.note_offer_weeks} weeks, so the product list churns while the "
        f"{len(st['exposures'])} exposures stay fixed.\n\n"
        + table(mix.rename("live_at_start").reset_index().rename(columns={"index": "wrapper"}))
    )

    ev = st["market_events"].drop_duplicates("event_id")
    epw = (ev.groupby("type").size() / (weeks + cfg.world.calendar.forward_weeks)).rename("per_week")
    hv = st["house_views"]
    secs.append("## Market events per week (history + forward path)\n"
                + table(epw.reset_index()) + f"\n\nHouse-view rows (initial + changes): {len(hv)}.")

    tx = run["transactions"].merge(tc[["client_id", "segment"]], on="client_id")
    tt = _truth("truth_trades")
    tx = tx.merge(tt, on="txn_id")
    act = tx[tx["side"].isin(["buy", "sell"])].groupby(["segment", "channel"]).size().unstack(fill_value=0)
    act = act / (seg["clients"].to_numpy()[:, None] if len(act) == 4 else 1) / weeks
    secs.append("## Trades per client-week by channel\n" + table(act.reindex(SEGMENTS), index=True))
    cause = tx.groupby("cause").size().rename("trades")
    secs.append("## Trades by cause (truth)\n" + table(cause.reset_index(), "{:.0f}"))
    se = run["sessions"].merge(tc[["client_id", "segment"]], on="client_id")
    spw = se.groupby("segment").size() / seg["clients"] / weeks
    trig = se.groupby("triggered_by").size()
    secs.append("## Sessions\n" + table(spw.rename("sessions_per_client_week").reset_index())
                + f"\n\nTriggered by: {trig.to_dict()}.")
    ce = run["client_events"]["type"].value_counts()
    secs.append("## Client events\n" + table(ce.rename("events").reset_index(), "{:.0f}"))
    h = run["holdings"]
    last = h[h["date"] == h["date"].max()]
    pos = last.groupby("client_id").size()
    secs.append(f"## Holdings\nWeekly snapshots: {h['date'].nunique()}; positions per client at the end: "
                f"mean {pos.mean():.1f}, median {pos.median():.0f}.")
    dec = run["decisions"]
    secs.append("## Decisions logged under P0\n"
                + table(dec.groupby(["mode", "need"]).size().rename("n").reset_index(), "{:.0f}")
                + f"\n\nDelivered {pct(dec['delivered'].mean())}; explored {pct(dec['explored'].mean())}; "
                f"holdout flags {dec['holdout_flag'].value_counts().to_dict()}.")
    return str(write_report("m1_world.md", "M1: synthetic world", secs))


# ------------------------------------------------------------------------------ M2
def m2_report(cfg: Config) -> str:
    df = _joined()
    tc = _truth("truth_clients")
    df = df.merge(tc[["client_id", "held_away_share", "yield_enhancement_taste"]], on="client_id")
    pe = cfg.world.planted_effects
    pol = df[df["policy"] != "rm_discretion"]
    rows = []
    secs = ["Each planted effect, measured the way it would be measured live: delivered decisions "
            "minus the global holdout (randomised by client) within the same need and action, "
            "stratified and weighted by delivered volume. `truth` is the mean planted CATE of the same "
            "delivered decisions. CI is a 95% normal half-width."]

    ad = pol[pol["segment"] == "AD"]
    base_ad = pol[(pol["arm"] == "holdout") & (pol["segment"] == "AD")]["exposure_hit"].mean()
    base_other = pol[(pol["arm"] == "holdout") & (pol["segment"] != "AD")]["exposure_hit"].mean()
    r = strat_diff(ad, ["need", "action"])
    rows.append(["P1 sure things", "AD: contact effect, all actions", *_fmt(r), pe["P1_sure_things"]["idea_uplift"]])
    p1_note = (f"P1 baseline: holdout hit rate AD {pct(base_ad)} vs others {pct(base_other)} "
               f"(planted base-hit lift {pe['P1_sure_things']['base_hit_lift']}, on a taste-drawn exposure).")

    va = pol[(pol["segment"] == "VA") & (pol["need"] == "house_view_change_on_holding")]
    for a in ("explain", "idea"):
        sub = pd.concat([va[(va["arm"] == "delivered") & (va["action"] == a)], va[va["arm"] == "holdout"]])
        r = strat_diff(sub.assign(s=1), ["s"])
        planted = pe["P2_persuadable_validators"]["uplift" if a == "explain" else "idea_without_explain_uplift"]
        rows.append(["P2 persuadable validators", f"VA, house-view change: {a}", *_fmt(r), planted])

    bd = pol[pol["segment"] == "BD"]
    for a in ("rm_handoff", "idea"):
        sub = bd[bd["action"] == a]
        sub = pd.concat([sub, bd[(bd["arm"] == "holdout") & bd["need"].isin(sub["need"].unique())]])
        r = strat_diff(sub, ["need"])
        rows.append(["P3 delegators via RM", f"BD: {a}", *_fmt(r),
                     pe["P3_delegators_via_rm"]["rm_handoff_uplift" if a == "rm_handoff" else "idea_uplift"]])

    pr = pol[(pol["segment"] == "PR") & (pol["need"] == "maturity") & pol["action"].isin(["reinvest", "rm_handoff"])]
    pr = pr.assign(lead=pd.cut(pr["lead_days"], [-1, 6.5, 24.5, 35.5, 60], labels=["<7", "7-24", "25-35", ">35"]))
    p4 = []
    hold_all = pr[pr["arm"] == "holdout"]  # no contact: lead time cannot matter, so pool the holdout
    for lb, g in pr[pr["arm"] == "delivered"].groupby("lead", observed=True):
        r = strat_diff(pd.concat([g, hold_all]).assign(s=1), ["s"], min_n=3)
        p4.append([lb, *_fmt(r)])
        if lb in ("<7", "25-35"):
            planted = pe["P4_maturity_timing"]["push_25_35d_uplift" if lb == "25-35" else "push_under_7d_uplift"]
            rows.append(["P4 maturity timing", f"PR reinvest push, lead {lb} days", *_fmt(r), planted])
    hold_pr = pr[pr["arm"] == "holdout"]["exposure_hit"].mean()

    non_ad = pol[pol["segment"] != "AD"]
    push = non_ad[(non_ad["mode"] == "event") & (non_ad["arm"] == "delivered")]
    idea_push = push[push["action"].isin(IDEA_LIKE)]
    e_anx = idea_push[idea_push["anxious"]]["engaged"].astype(float)
    e_calm = idea_push[~idea_push["anxious"]]["engaged"].astype(float)
    d, ci = diff_ci(e_anx, e_calm)
    rows.append(["P5 anxiety backfire", "idea push engagement, anxious minus calm", len(e_anx), d, ci, np.nan,
                 pe["P5_anxiety_backfire"]["idea_engagement_uplift"]])
    hits = non_ad[(non_ad["arm"] == "delivered") & non_ad["exposure_hit"] & non_ad["action"].isin(IDEA_LIKE)]
    qa = (~hits[hits["anxious"]]["quality_ok"].astype(bool)).astype(float)
    qc = (~hits[~hits["anxious"]]["quality_ok"].astype(bool)).astype(float)
    d, ci = diff_ci(qa, qc)
    rows.append(["P5 anxiety backfire", "quality failures after idea hits, anxious minus calm", len(qa), d, ci,
                 np.nan, pe["P5_anxiety_backfire"]["early_redemption_uplift"]])
    anx = non_ad[non_ad["anxious"] & non_ad["action"].isin(["explain", "rm_handoff"])]
    anx = pd.concat([anx, non_ad[non_ad["anxious"] & (non_ad["arm"] == "holdout")]])
    r = strat_diff(anx.assign(s=1), ["s"], min_n=3)
    rows.append(["P5 anxiety backfire", "anxious: explain or RM vs holdout", *_fmt(r), np.nan])

    lk = pol[(pol["need"] == "held_away_gap")]
    lk = lk[(lk["action"] == "link_accounts") | (lk["arm"] == "holdout")]
    lk = lk.assign(ha=pd.cut(lk["held_away_share"], [-0.01, 0.25, 0.5, 1.0], labels=["<25%", "25-50%", ">50%"]))
    p6 = []
    for hb, g in lk.groupby("ha", observed=True):
        r = strat_diff(g.assign(s=1), ["s"], min_n=3)
        p6.append([hb, *_fmt(r)])
    r = strat_diff(lk.assign(s=1), ["s"])
    rows.append(["P6 split wallet", "link-accounts invite vs holdout (consenting)", *_fmt(r),
                 f"{pe['P6_split_wallet']['uplift_per_held_away_share']} x held-away"])

    tx = contracts.read("transactions")
    pr_ = contracts.read("products")[["product_id", "wrapper", "primary_exposure"]]
    cl = contracts.read("clients")[["client_id", "cka_passed"]]
    buys = tx[tx["side"] == "buy"].merge(pr_, on="product_id").merge(cl, on="client_id").merge(
        tc[["client_id", "yield_enhancement_taste"]], on="client_id")
    note_exps = set(pr_[pr_["wrapper"] == "structured_note"]["primary_exposure"])
    b7 = buys[buys["cka_passed"] & buys["primary_exposure"].isin(note_exps)]
    b7 = b7.assign(taste=pd.qcut(b7["yield_enhancement_taste"], 3, labels=["low", "mid", "high"]),
                   yield_w=b7["wrapper"].isin(pe["P7_wrapper_taste"]["yield_wrappers"]))
    p7 = b7.groupby("taste", observed=True)["yield_w"].mean()
    rows.append(["P7 wrapper taste", "share of notes/DCI in buys, high minus low taste (CKA)", len(b7),
                 float(p7.get("high", np.nan) - p7.get("low", np.nan)), np.nan, np.nan, "taste-driven"])

    ev = pol[(pol["mode"] == "event") & (pol["arm"] == "delivered")].copy()
    ev["pushes_7d"] = ev["context"].map(lambda s: json.loads(s)["pushes_7d"]).clip(upper=3)
    p8 = ev.groupby("pushes_7d").agg(n=("rec_id", "size"), opt_out=("opt_out", "mean"), engaged=("engaged", "mean"))
    hi, lo = ev[ev["pushes_7d"] >= 2]["opt_out"].astype(float), ev[ev["pushes_7d"] == 0]["opt_out"].astype(float)
    d, ci = diff_ci(hi, lo)
    rows.append(["P8 fatigue", "opt-out per push, 3rd+ push in a week minus first", len(hi), d, ci, np.nan,
                 pe["P8_fatigue"]["opt_out_per_extra_push"]])

    ctx = pol["context"].map(json.loads)
    p9df = pol.assign(stance=ctx.map(lambda c: c["stance"]))
    p9df = p9df[(p9df["segment"] != "AD") & ((p9df["action"].isin(["idea", "reinvest", "execute", "explain"]))
                                             | (p9df["arm"] == "holdout"))]
    for sval, lab in ((1, "OW"), (-1, "UW")):
        g = p9df[p9df["stance"] == sval]
        r = strat_diff(g, ["need", "segment"])
        planted = pe["P9_house_view_tilt"]["overweight" if sval == 1 else "underweight"]
        rows.append(["P9 house-view tilt", f"idea-like on {lab} exposures (incl. base uplift)", *_fmt(r), planted])

    rmd = df[df["policy"] == "rm_discretion"]
    top = rmd["client_id"].nunique()
    # Randomised: every P0 rm_handoff vs the holdout rows where P0 would have handed off. Both arms
    # went through the same selection (greedy, explored, local), so only delivery differs.
    rm_p0 = pol[pol["action"] == "rm_handoff"]
    hold_rm = rm_p0[rm_p0["arm"] == "holdout"]
    naive = pd.concat([rm_p0[rm_p0["arm"] == "delivered"], rmd])
    naive_d = naive["exposure_hit"].mean() - hold_rm["exposure_hit"].mean()
    rand_r = strat_diff(rm_p0, ["need", "segment"])
    rows.append(["P10 confounded history", "naive RM effect (all RM contacts incl. RM discretion vs holdout)",
                 len(naive), naive_d, np.nan, naive["true_cate"].mean(), "biased up"])
    rows.append(["P10 confounded history", "randomised RM effect (P0 handoffs vs holdout handoffs)", *_fmt(rand_r),
                 "unbiased"])

    summary = pd.DataFrame(rows, columns=["effect", "measure", "n", "measured", "ci95", "truth", "planted"])
    secs.append("## Summary\n" + table(summary))
    secs.append("## Notes\n- " + p1_note
                + f"\n- P4: PR maturity holdout hit rate (organic reinvestment) {pct(hold_pr)}; planted "
                f"no-contact base {pe['P4_maturity_timing']['base_reinvest_no_contact']}.\n"
                "- P5 rows compare anxious with calm clients directly (the anxious state is truth); the "
                "rules gate in P2 uses an observable anxiety proxy instead.\n"
                f"- P10: RM-discretion contacts reach {top} distinct clients, all in the top wealth decile "
                "at the time of the call, and carry no logging propensity.")
    secs.append("## P4 by lead time (PR, reinvest or RM handoff; holdout pooled across leads)\n"
                + table(pd.DataFrame(p4, columns=["lead_days", "n", "measured", "ci95", "truth"])))
    secs.append("## P6 by true held-away share\n"
                + table(pd.DataFrame(p6, columns=["held_away", "n", "measured", "ci95", "truth"])))
    secs.append("## P7 share of yield wrappers in buys by yield taste (CKA clients)\n"
                + table(p7.rename("yield_wrapper_share").reset_index()))
    secs.append("## P8 by pushes already received that week\n" + table(p8, index=True))
    rmb = _rm_lag()
    secs.append("## P3 RM booking lag (days from decision to RM booking carrying the rec_id)\n" + rmb)
    return str(write_report("m2_truth.md", "M2: planted effects visible in the randomised arm", secs))


def _rm_lag() -> str:
    d = contracts.read("decisions")[["rec_id", "ts"]]
    tx = contracts.read("transactions")
    rm = tx[(tx["channel"] == "rm") & tx["rec_id"].notna() & (tx["side"] == "buy")].merge(
        d, on="rec_id", suffixes=("", "_d"))
    lag = (rm["ts"] - rm["ts_d"]).dt.days
    if lag.empty:
        return "No RM bookings with rec_id."
    q = lag.quantile([0.1, 0.5, 0.9])
    return (f"n = {len(lag)}; p10 {q[0.1]:.0f}, median {q[0.5]:.0f}, p90 {q[0.9]:.0f} days; "
            f"{pct((lag > 7).mean())} land after a 7-day event window.")


# ------------------------------------------------------------------------------ M3-M5
def model_report(cfg: Config) -> str:
    """Recovery of planted truth by every model (reports/truth_check.md)."""
    from sklearn.metrics import adjusted_rand_score, confusion_matrix, f1_score

    from wow_nba.config import INTENTS, STAGES
    from wow_nba.models import registry
    from wow_nba.models.sow import band
    from wow_nba.models.train import random_arm, wrapper_availability, wrapper_features
    from wow_nba.simulator.behaviour import wrapper_utility

    fdir = registry.features_dir()
    metrics = json.loads((registry.model_dir() / "metrics.json").read_text())
    tc = _truth("truth_clients")
    n_weeks = cfg.world.calendar.history_weeks
    start = pd.Timestamp(cfg.world.calendar.start)
    secs: list[str] = []
    recovery: list[list] = []

    # Segmentation.
    cw = pd.read_parquet(fdir / "client_week.parquet")
    last = cw[cw["week"] == n_weeks].merge(tc[["client_id", "segment"]], on="client_id")
    ari = adjusted_rand_score(last["segment"], last["segment_pred"])
    cm = pd.crosstab(last["segment"], last["segment_pred"]).reindex(index=SEGMENTS, columns=SEGMENTS, fill_value=0)
    acc = float((last["segment"] == last["segment_pred"]).mean())
    seg_model = registry.load("segmentation")
    secs.append(f"## Segmentation (Gaussian mixture, k=4)\nAdjusted Rand index vs true advice style: **{ari:.3f}**; "
                f"label accuracy after centroid naming {pct(acc)}; mean confidence {last['seg_conf'].mean():.2f}.\n\n"
                "Rows: true segment; columns: predicted.\n\n" + table(cm, "{:.0f}", index=True)
                + "\n\nCentroids (behaviour features):\n\n" + table(seg_model.centroids))

    # Intent and sentiment.
    up = pd.read_parquet(fdir / "utter_pred.parquet").merge(_truth("truth_utterances"), on=["session_id", "turn"])
    ia = float((up["intent_pred"] == up["intent"]).mean())
    sa = float((up["sent_pred"] == up["sentiment"]).mean())
    per = up.assign(ok=up["intent_pred"] == up["intent"]).groupby("intent")["ok"].mean()
    secs.append(f"## Intent and sentiment (TF-IDF + logistic regression)\nAccuracy vs truth on all {len(up):,} "
                f"utterances: intent **{ia:.3f}**, sentiment **{sa:.3f}** (labelled-holdout: "
                f"{metrics['intent_acc_labelled_holdout']:.3f} / {metrics['sentiment_acc_labelled_holdout']:.3f}).\n\n"
                + table(per.reindex(list(INTENTS)).rename("accuracy").reset_index()))

    # Moment detector.
    mp = pd.read_parquet(fdir / "session_moment.parquet")
    ts = _truth("truth_sessions").set_index("session_id")
    mm = mp.join(ts, how="inner")
    f1 = f1_score(mm["stage"], mm["moment_pred"], average="macro")
    cmm = pd.DataFrame(confusion_matrix(mm["stage"], mm["moment_pred"], labels=list(STAGES)),
                       index=list(STAGES), columns=list(STAGES))
    secs.append(f"## Moment detector (LightGBM, 5 stages)\nMacro-F1 vs true stage on all {len(mm):,} sessions: "
                f"**{f1:.3f}**.\n\nRows: true stage; columns: predicted.\n\n" + table(cmm, "{:.0f}", index=True))

    # Decision-level models.
    X = pd.read_parquet(fdir / "decision_X.parquet")
    meta = pd.read_parquet(fdir / "decision_meta.parquet")
    te = _truth("truth_effects").set_index("rec_id")
    meta = meta.join(te[["segment", "anxious", "p0", "p1", "true_cate", "stage"]], on="rec_id")
    test = meta["test"].to_numpy(bool)
    p0m = (meta["policy"] == "P0_wow_today_proxy").to_numpy()
    prop = registry.load("propensity")
    pp = prop.predict(X)
    r_p1 = float(np.corrcoef(pp[p0m & test], meta.loc[p0m & test, "p1"].where(meta.loc[p0m & test, "delivered"],
                                                                              meta.loc[p0m & test, "p0"]))[0, 1])
    cal = pd.DataFrame(metrics["propensity_calibration"])
    secs.append(f"## Exposure propensity (LightGBM)\nTest AUC **{metrics['propensity_auc']:.3f}**; correlation with "
                f"the true hit probability {r_p1:.3f}.\n\nCalibration (test deciles):\n\n" + table(cal, "{:.4f}"))

    choice = metrics["uplift_choice"]
    ups = {k: registry.load(f"uplift_{k}") for k in ("T", "X", "naive")}
    ra, arm = random_arm(meta.assign(policy=meta["policy"]))
    rows = []
    for kind in ("T", "X"):
        m = ups[kind]
        sel = ra & test & (arm != "control")
        est = m.predict(X[sel], meta.loc[sel, "action"].to_numpy())
        r = float(np.corrcoef(est, meta.loc[sel, "true_cate"])[0, 1]) if sel.sum() > 2 else np.nan
        selc = ra & test & (arm == "control")
        estc = m.predict(X[selc], meta.loc[selc, "action"].to_numpy())
        rc = float(np.corrcoef(estc, meta.loc[selc, "true_cate"])[0, 1]) if selc.sum() > 2 else np.nan
        rows.append([kind, np.mean(list(metrics["qini"][kind].values())), r, rc,
                     float(np.mean(est)), float(meta.loc[sel, "true_cate"].mean())])
    secs.append("## Uplift (randomised arm)\nCorrelation of predicted uplift with the planted CATE on test "
                "decisions (treated rows: the action they got; holdout rows: the action they would have got). "
                f"Policy P2 uses the **{choice}-learner** (higher mean Qini on test).\n\n"
                + table(pd.DataFrame(rows, columns=["learner", "mean_qini", "corr_true_cate_treated",
                                                    "corr_true_cate_holdout", "mean_pred", "mean_true"]))
                + "\n\nQini coefficient by action (test):\n\n"
                + table(pd.DataFrame(metrics["qini"]).rename_axis("action").reset_index()))

    best = ups[choice]
    sel = ra & (arm != "control")
    seg_tab = meta[sel].assign(pred=best.predict(X[sel], meta.loc[sel, "action"].to_numpy()))
    seg_tab = seg_tab.groupby(["segment", "action"]).agg(n=("rec_id", "size"), predicted=("pred", "mean"),
                                                         true=("true_cate", "mean"))
    seg_tab = seg_tab[seg_tab["n"] >= 30].reset_index()
    secs.append("## Uplift by true segment and action (randomised rows)\n" + table(seg_tab))

    # Planted-effect recovery from the chosen uplift model.
    def mean_pred(mask: np.ndarray, action: str, **over: float) -> float:
        Xm = X[mask].copy()
        for k, v in over.items():
            Xm[k] = v
        return float(best.predict(Xm, action).mean()) if mask.any() else np.nan

    seg = meta["segment"].to_numpy()
    p0rows = ra  # the rows the uplift models train on (logging-policy deliveries and global holdout)
    ad = p0rows & (seg == "AD")
    recovery.append(["P1", "AD idea uplift in events (high propensity, ~no uplift)",
                     f"{mean_pred(ad & (meta['mode'] == 'event').to_numpy(), 'idea'):+.3f}",
                     f"planted 0.00; AD propensity {pp[seg == 'AD'].mean():.3f} vs others {pp[seg != 'AD'].mean():.3f}"])
    hv = p0rows & (seg == "VA") & (meta["need"] == "house_view_change_on_holding").to_numpy()
    recovery.append(["P2", "VA, house-view change: explain vs idea",
                     f"{mean_pred(hv, 'explain'):+.3f} vs {mean_pred(hv, 'idea'):+.3f}",
                     "planted 0.12 vs 0.04"])
    bd = p0rows & (seg == "BD") & (meta["mode"] == "event").to_numpy()
    recovery.append(["P3", "BD: rm_handoff vs idea", f"{mean_pred(bd, 'rm_handoff'):+.3f} vs {mean_pred(bd, 'idea'):+.3f}",
                     "planted 0.15 vs 0.01"])
    prm = p0rows & (seg == "PR") & (meta["need"] == "maturity").to_numpy()
    recovery.append(["P4", "PR maturity reinvest at lead 30 vs 5 days",
                     f"{mean_pred(prm, 'reinvest', lead_days=30.0):+.3f} vs {mean_pred(prm, 'reinvest', lead_days=5.0):+.3f}",
                     "planted 0.20 vs 0.03"])
    anx = meta["anxious"].to_numpy(bool)
    ev = p0rows & (seg != "AD") & (meta["mode"] == "event").to_numpy()
    recovery.append(["P5", "idea uplift, truly anxious vs calm (non-AD events)",
                     f"{mean_pred(ev & anx, 'idea'):+.3f} vs {mean_pred(ev & ~anx, 'idea'):+.3f}",
                     "planted: ideas lose most of their effect under anxiety"])
    lk = p0rows & (meta["need"] == "held_away_gap").to_numpy()
    ha = tc.set_index("client_id").loc[meta["client_id"], "held_away_share"].to_numpy()
    recovery.append(["P6", "link_accounts uplift, true held-away >50% vs <25%",
                     f"{mean_pred(lk & (ha > 0.5), 'link_accounts'):+.3f} vs {mean_pred(lk & (ha < 0.25), 'link_accounts'):+.3f}",
                     "planted 0.2 x held-away share"])
    nonad = p0rows & (seg != "AD") & (meta["mode"] == "event").to_numpy()
    recovery.append(["P9", "idea uplift with stance OW vs UW (non-AD)",
                     f"{mean_pred(nonad, 'idea', ctx_stance=1.0):+.3f} vs {mean_pred(nonad, 'idea', ctx_stance=-1.0):+.3f}",
                     "planted +0.03 vs -0.03"])
    rm_all = (meta["action"] == "rm_handoff").to_numpy() & meta["delivered"].to_numpy()
    naive = float(ups["naive"].predict(X[rm_all], "rm_handoff").mean())
    rand = float(best.predict(X[rm_all], "rm_handoff").mean())
    recovery.append(["P10", "rm_handoff uplift: naive (all rows) vs randomised model vs truth",
                     f"{naive:+.3f} vs {rand:+.3f}", f"truth {meta.loc[rm_all, 'true_cate'].mean():+.3f}"])

    # Wrapper preference vs true taste.
    st = {t: contracts.read(t) for t in ("clients", "exposures", "products", "product_exposures")}
    tx = contracts.read("transactions")
    buys = tx[tx["side"] == "buy"].merge(st["products"][["product_id", "wrapper", "primary_exposure"]], on="product_id")
    buys = buys.reset_index(drop=True)
    wtest = pd.read_parquet(fdir / "wrapper_split.parquet")["test"].to_numpy(bool)
    bt = buys[wtest]
    wm = registry.load("wrapper")
    WX = wrapper_features(bt["client_id"].to_numpy(str), bt["primary_exposure"].to_numpy(str), bt["ts"], cw, st, start)
    avail = wrapper_availability(st, cfg)[bt["primary_exposure"].to_numpy()]
    cl = st["clients"].set_index("client_id").loc[bt["client_id"]]
    avail = avail * np.where(np.array([cfg.exposures.wrappers[w].requires_cka for w in wm.wrappers])[None, :]
                             & ~cl["cka_passed"].to_numpy(bool)[:, None], 0.0, 1.0)
    pw = wm.predict_proba(WX, avail)
    tcl = tc.set_index("client_id").loc[bt["client_id"]]
    u = wrapper_utility(cfg, tcl["yield_enhancement_taste"].to_numpy(), tcl["self_direction"].to_numpy(), wm.wrappers)
    pt = np.exp(u - u.max(1, keepdims=True)) * avail
    pt = pt / np.maximum(pt.sum(1, keepdims=True), 1e-12)
    yi = np.array([wm.wrappers.index(w) for w in bt["wrapper"]])
    ll_model = float(-np.log(np.clip(pw[np.arange(len(yi)), yi], 1e-6, 1)).mean())
    ll_true = float(-np.log(np.clip(pt[np.arange(len(yi)), yi], 1e-6, 1)).mean())
    yidx = [wm.wrappers.index(w) for w in cfg.world.planted_effects["P7_wrapper_taste"]["yield_wrappers"]]
    taste = pd.qcut(tcl["yield_enhancement_taste"].to_numpy(), 3, labels=["low", "mid", "high"])
    pyw = pd.DataFrame({"taste": taste, "model": pw[:, yidx].sum(1), "truth": pt[:, yidx].sum(1)}).groupby(
        "taste", observed=True).mean()
    secs.append(f"## Wrapper preference (LightGBM)\nTest log-loss: model **{ll_model:.3f}**, true taste "
                f"(oracle) {ll_true:.3f}, exposure-frequency baseline {metrics['wrapper_logloss_exposure_baseline']:.3f}.\n\n"
                "P(yield wrapper) by true yield-taste tercile:\n\n" + table(pyw, index=True))
    recovery.append(["P7", "P(note or DCI), high vs low true taste",
                     f"{pyw.loc['high', 'model']:.3f} vs {pyw.loc['low', 'model']:.3f}",
                     f"truth {pyw.loc['high', 'truth']:.3f} vs {pyw.loc['low', 'truth']:.3f}"])

    # Share-of-wallet.
    # Truth = held-away wealth / (held-away + current bank AUM) at the end of history, the same
    # definition as the label a client reveals by linking (balances grow, so not the static trait).
    sp = pd.read_parquet(fdir / "sow_pred.parquet").merge(
        tc[["client_id", "held_away_share", "total_wealth_sgd"]], on="client_id")
    aum_end = np.expm1(last.set_index("client_id").loc[sp["client_id"], "log_aum"].to_numpy())
    ha_amt = sp["held_away_share"].to_numpy() * sp["total_wealth_sgd"].to_numpy()
    tb = band(ha_amt / (ha_amt + np.maximum(aum_end, 1)))
    mae = float(np.abs(sp["sow_band"] - tb).mean())
    base_mae = float(np.abs(np.median(tb) - tb).mean())
    secs.append(f"## Share-of-wallet (LightGBM, ordinal)\nTrained on {metrics['sow_labels']} clients who linked "
                f"accounts (MAE on held-out linked clients {metrics.get('sow_mae_linked_holdout', float('nan')):.2f}). "
                f"MAE vs true held-away band (0-4) on all clients: **{mae:.2f}** (median-band baseline "
                f"{base_mae:.2f}); exact band {pct(float((sp['sow_band'] == tb).mean()))}. Clients who link are "
                "self-selected, so all-client error is the honest test.")

    secs.insert(0, "## Planted-effect recovery\nWhat the trained models say about each planted effect (uplift "
                f"from the {choice}-learner, scored on the randomised rows with counterfactual inputs where noted).\n\n"
                + table(pd.DataFrame(recovery, columns=["effect", "check", "model", "truth / note"])))
    hd = (f"Segmentation ARI {ari:.2f}; intent accuracy {ia:.2f}; moment macro-F1 {f1:.2f}; propensity AUC "
          f"{metrics['propensity_auc']:.2f}; uplift corr. with true CATE {rows[0 if choice == 'T' else 1][2]:.2f}; "
          f"wrapper log-loss {ll_model:.2f} (oracle {ll_true:.2f}); share-of-wallet MAE {mae:.2f} bands.")
    secs.insert(0, "**Headline:** " + hd)
    return str(write_report("truth_check.md", "Truth check: what the models recover", secs))


def forward_truth(cfg: Config, runs: dict[str, str]) -> str:
    """Why each policy lands where it does: the planted incremental effect of what it delivered.

    Sums the true CATE of delivered decisions per 1,000 treated clients, split by the planted
    effects that applied and by true segment. Observable results in `results.md` should line up
    with these.
    """
    from wow_nba.decision.engine import in_holdout

    clients = contracts.read("clients")
    ids = clients["client_id"].to_numpy(str)
    n_t = int((~in_holdout(ids, cfg.policies.holdouts.global_)).sum())
    tot, by_eff, by_seg = [], [], []
    for label, run in runs.items():
        d = contracts.read("decisions", run, columns=["rec_id", "delivered", "mode", "action"])
        te = _truth("truth_effects", run)
        m = d.merge(te, on="rec_id")
        m = m[m["delivered"] & (m["mode"] != "rm")]
        tot.append({"policy": label, "true incr. hits /1k clients": 1000 * m["true_cate"].sum() / n_t,
                    "mean true CATE per decision": m["true_cate"].mean(), "mean true p0 (sure-thing level)": m["p0"].mean(),
                    "share to AD (true)": (m["segment"] == "AD").mean()})
        eff = m.assign(effects=m["effects"].replace("", "none").str.split(",")).explode("effects")
        g = eff.groupby("effects")["true_cate"].sum() * 1000 / n_t
        by_eff.append(g.rename(label))
        by_seg.append((m.groupby("segment", observed=True)["true_cate"].sum() * 1000 / n_t).rename(label))
    e = pd.concat(by_eff, axis=1).fillna(0.0)
    e = e[e.abs().max(axis=1) > 0.05]
    names = {k.split("_")[0]: k.split("_", 1)[1].replace("_", " ") for k in cfg.world.planted_effects}
    names["moment"] = "moment (stage) uplift"
    e.index = [f"{i} {names[i]}" if i in names and i != "moment" else names.get(i, i) for i in e.index]
    e.index.name = "planted effect"
    sg = pd.concat(by_seg, axis=1).fillna(0.0).reindex(SEGMENTS)
    why = _why(pd.DataFrame(tot).set_index("policy"), e, sg)
    return ("## Planted truth behind the results\nTrue incremental hits of each policy's delivered "
            "decisions (sum of planted CATE), per 1,000 treated clients. The observable estimates above "
            "should fall within their CIs of these; they run somewhat lower because the planted CATE of "
            "a decision ignores spill-overs between decisions (a buy funded by switching out of another "
            "recommended exposure; sessions that a push opened, whose recommendations have no holdout "
            "counterpart). The more a policy contacts, the larger that gap.\n\n"
            + table(pd.DataFrame(tot), "{:.3f}") + ("\n\n" + why if why else "")
            + "\n\nBy planted effect that applied (a decision can carry several):\n\n"
            + table(e, "{:.1f}", index=True) + "\n\nBy true segment:\n\n" + table(sg, "{:.1f}", index=True))


def _why(tot: pd.DataFrame, eff: pd.DataFrame, seg: pd.DataFrame, base: str = "P0_wow_today_proxy") -> str:
    """One line per policy: where its true incremental hits differ most from WoW today."""
    if base not in tot.index:
        return ""
    lines = ["Why, against WoW today (P0): the planted effects and true segments with the largest "
             "differences in true incremental hits per 1,000 clients."]
    for pol in tot.index.drop(base):
        de = (eff[pol] - eff[base]).drop("none", errors="ignore").sort_values()
        de.index = [f"effect {k}" for k in de.index]
        ds = (seg[pol] - seg[base]).sort_values()
        parts = [f"{k} {v:+.0f}" for k, v in list(de.items())[-2:][::-1] if v > 1]
        parts += [f"{k} {v:+.0f}" for k, v in list(de.items())[:1] if v < -1]
        segs = [f"{k} {v:+.0f}" for k, v in list(ds.items())[-1:] if v > 1]
        segs += [f"{k} {v:+.0f}" for k, v in list(ds.items())[:1] if v < -1]
        diff = tot.loc[pol, "true incr. hits /1k clients"] - tot.loc[base, "true incr. hits /1k clients"]
        lines.append(f"- **{pol}** ({diff:+.0f} per 1k): {', '.join(parts) or 'similar effects'}; "
                     f"by true segment {', '.join(segs) or 'similar'}.")
    return "\n".join(lines)
