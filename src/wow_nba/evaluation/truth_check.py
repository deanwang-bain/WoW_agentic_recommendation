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
    rm_rand = pol[(pol["action"] == "rm_handoff") & (pol["explored"] | (pol["holdout_flag"] == "local"))]
    hold = pol[pol["arm"] == "holdout"]
    naive = pd.concat([pol[pol["action"] == "rm_handoff"], rmd])
    naive_d = naive["exposure_hit"].mean() - hold["exposure_hit"].mean()
    rand_r = strat_diff(pd.concat([rm_rand, hold[hold["need"].isin(rm_rand["need"].unique())]]), ["need", "segment"])
    rows.append(["P10 confounded history", "naive RM effect (all RM contacts vs holdout)", len(naive), naive_d,
                 np.nan, naive["true_cate"].mean(), "biased up"])
    rows.append(["P10 confounded history", "randomised RM effect (explored/local vs holdout)", *_fmt(rand_r), "unbiased"])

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
