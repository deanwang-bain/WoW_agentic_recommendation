"""Step 6 checks without labels: they run the same on a bank's decision log.

On customers held out from the uplift model (`action.holdout_share`), using the randomized logged pushes:
- push uplift: booked rate of pushes sent against the global holdout, overall, by quintile of the
  T-learner's predicted uplift, and for the pushes the model would send (uplift above zero);
- maturity reminder timing: the T-learner's uplift by lead band, beside the direct randomized estimate per
  band (sent against holdout reminders, all customers) with bootstrap intervals;
- anxiety: engagement, early redemption and uplift of product pushes by anxiety score band, the evidence
  behind the cooling-off rule;
- push fatigue: opt-outs per customer-week by pushes delivered that week, a hinge fit for the number of free
  pushes, and the randomized weekly cap arms; monthly opt-out at the cap WoW uses;
- stage gate: booked rate and uplift of product pushes by the AI-based stage at decision time;
- next best action: action and channel mix, checks, grounded share, compliance, simulated delays, and the
  checks run on seeded faulty messages.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.decision.next_action import Band
from wow_hp.decision.wording import CHECKS, FAULTS, Shelf, check_messages, faulty_copies
from wow_hp.features.decisions import design_matrix
from wow_hp.features.events import EventStore
from wow_hp.models.common import seed_for
from wow_hp.models.train_action import band_uplift, lead_curve, maturity_pushes
from wow_hp.models.uplift import Uplift, push_rows

ANXIETY_BANDS = (0.3,)  # calm below this; flagged above the cooling-off score; in between
BOOTSTRAP = 500
FAULT_SAMPLE = 200
FAULT_CHECK = {"unlisted_product": "check_only_listed_products", "no_risk_statement": "check_risk_statement",
               "return_promise": "check_no_return_promises", "quiet_hours_push": "check_quiet_hours_consent_limits",
               "ungrounded_number": "grounded"}


@dataclass
class ActionEval:
    """What the simulation-only checks reuse."""

    frame: pd.DataFrame  # logged decisions with decision-time inputs and outcomes
    test: np.ndarray  # bool per frame row: held-out customer
    store: EventStore
    anxiety: np.ndarray  # customers x (days + 1)
    uplift: Uplift
    band: Band
    model_bands: pd.DataFrame  # band, lo, hi, uplift on held-out customers


def _rate(x: np.ndarray) -> float:
    return float(x.mean()) if len(x) else float("nan")


def _diff_ci(y1: np.ndarray, y0: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Difference in means with a bootstrap 90% interval."""
    if not len(y1) or not len(y0):
        return float("nan"), float("nan"), float("nan")
    b1 = rng.choice(y1, (BOOTSTRAP, len(y1))).mean(axis=1)
    b0 = rng.choice(y0, (BOOTSTRAP, len(y0))).mean(axis=1)
    lo, hi = np.quantile(b1 - b0, [0.05, 0.95])
    return float(y1.mean() - y0.mean()), float(lo), float(hi)


def uplift_checks(cfg: Config, f: pd.DataFrame, test: np.ndarray, uplift: Uplift) -> dict:
    treated, control = push_rows(f)
    sel = test & (treated | control)
    x = design_matrix(cfg, f[sel])
    pred = uplift.uplift(x)
    y = f["booked"].to_numpy(dtype=float)[sel]
    t1 = treated[sel]
    q = pd.qcut(pd.Series(pred).rank(method="first"), 5, labels=False).to_numpy()
    quint = [{"quintile": int(k + 1), "predicted": float(pred[q == k].mean()),
              "realized": _rate(y[(q == k) & t1]) - _rate(y[(q == k) & ~t1]), "n": int((q == k).sum())}
             for k in range(5)]
    send = pred > 0
    realized_send = _rate(y[send & t1]) - _rate(y[send & ~t1])
    realized_skip = _rate(y[~send & t1]) - _rate(y[~send & ~t1])
    return {"pushes_test": int(sel.sum()), "sent_test": int(t1.sum()), "holdout_test": int((~t1).sum()),
            "logged_uplift": _rate(y[t1]) - _rate(y[~t1]), "predicted_uplift": float(pred.mean()),
            "booked_sent": _rate(y[t1]), "booked_holdout": _rate(y[~t1]),
            "quintiles": quint, "selected_share": float(send.mean()),
            "realized_selected": realized_send, "realized_not_selected": realized_skip,
            "push_uplift_pts": 100 * realized_send}


def lead_checks(cfg: Config, f: pd.DataFrame, test: np.ndarray, uplift: Uplift, band: Band) -> tuple[dict, pd.DataFrame]:
    curve = lead_curve(cfg, uplift, f, test)
    model = band_uplift(cfg, curve)
    treated, control = push_rows(f)
    every = np.ones(len(f), dtype=bool)
    m = maturity_pushes(f, every)
    lead = f["lead_days"].to_numpy(dtype=float)
    y = f["booked"].to_numpy(dtype=float)
    explored = f["explored"].to_numpy(dtype=bool)
    rng = np.random.default_rng(seed_for(cfg, "action.bootstrap"))
    direct = []
    for lo, hi in cfg.models.action.lead_bands:
        inb = m & (lead >= lo - 0.5) & (lead < hi + 0.5)
        est, a, b = _diff_ci(y[inb & treated], y[inb & control], rng)
        direct.append({"band": f"{lo}–{hi}", "uplift": est, "ci_low": a, "ci_high": b,
                       "sent": int((inb & treated).sum()), "holdout": int((inb & control).sum()),
                       "explored_share": _rate(explored[inb])})
    d = pd.DataFrame(direct)

    def top(df: pd.DataFrame) -> str | None:
        v = df["uplift"].to_numpy(dtype=float)
        return None if np.isnan(v).all() else str(df.iloc[int(np.nanargmax(v))]["band"])

    best_direct = top(d)
    out = {"best_band": f"{band.lo}–{band.hi}", "best_band_test": top(model),
           "best_band_direct": best_direct,
           "model_bands": model.to_dict(orient="records"), "direct_bands": direct,
           "curve_test": curve[["lead", "uplift"]].to_dict(orient="records"),
           "reminders": int(m.sum()), "reminders_explored": int((m & explored).sum()),
           "default_lead": cfg.policies.logged_policy.maturity_lead_days.default}
    return out, model


def anxiety_checks(cfg: Config, f: pd.DataFrame, store: EventStore, anxiety: np.ndarray) -> dict:
    thr = cfg.policies.pushes.cooling_off_anxiety
    treated, control = push_rows(f)
    idea = (f["action"] == "show_products").to_numpy()
    a = f["anxiety"].to_numpy(dtype=float)
    band = np.where(a > thr, "flagged", np.where(a < ANXIETY_BANDS[0], "calm", "between"))
    y = f["booked"].to_numpy(dtype=float)
    eng = f["engaged"].to_numpy(dtype=float)
    red = f["early_redemption"]
    rows = []
    for b in ("calm", "between", "flagged"):
        s1 = idea & treated & (band == b)
        s0 = idea & control & (band == b)
        has_red = s1 & red.notna().to_numpy()
        rows.append({"band": b, "sent": int(s1.sum()), "engaged": _rate(eng[s1]), "booked_sent": _rate(y[s1]),
                     "booked_holdout": _rate(y[s0]), "uplift": _rate(y[s1]) - _rate(y[s0]),
                     "early_redemption": _rate(red[has_red].to_numpy(dtype=float)), "bookings": int(has_red.sum())})
    by = {r["band"]: r for r in rows}
    days = pd.DatetimeIndex(list(store.days) + [store.days[-1] + pd.Timedelta(days=1)])
    month = days.to_period("M")
    flagged = (anxiety > thr).mean(axis=0)
    monthly = pd.Series(flagged, index=month).groupby(level=0).mean()
    return {"threshold": thr, "bands": rows,
            "engagement_drop": by["flagged"]["engaged"] - by["calm"]["engaged"],
            "early_redemption_rise": by["flagged"]["early_redemption"] - by["calm"]["early_redemption"],
            "flagged_share_decisions": float((band == "flagged").mean()),
            "flagged_share_monthly": {str(k): float(v) for k, v in monthly.items()}}


def fatigue_checks(cfg: Config, f: pd.DataFrame) -> dict:
    ac, po = cfg.models.action, cfg.policies
    push = ((f["channel"] == "push") & f["delivered"]).to_numpy()
    cw = pd.DataFrame({"customer_id": f["customer_id"], "week": f["week"], "push": push,
                       "opted_out": f["opted_out"].to_numpy(dtype=bool), "ts": f["ts"]})
    first_out = cw[cw["opted_out"]].groupby("customer_id")["week"].min()
    cw = cw[~(cw["week"] > cw["customer_id"].map(first_out))]  # weeks up to the opt-out
    wk = cw.groupby(["customer_id", "week"]).agg(pushes=("push", "sum"), out=("opted_out", "max"))
    wk = wk[wk["pushes"] > 0]
    tab = wk.groupby("pushes")["out"].agg(["mean", "size"]).reset_index()
    tab = tab[tab["size"] >= 30]
    n, p, w = tab["pushes"].to_numpy(float), tab["mean"].to_numpy(float), tab["size"].to_numpy(float)
    fits = []
    for k in ac.fatigue_knees:
        x = np.column_stack([np.ones_like(n), np.maximum(n - k, 0)])
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(x * sw[:, None], p * sw, rcond=None)
        sse = float((w * (p - x @ coef) ** 2).sum())
        fits.append({"knee": int(k), "base": float(coef[0]), "slope": float(coef[1]), "sse": sse})
    best = min(fits, key=lambda r: r["sse"])

    # cap arms, by customer-month
    cap = f["policy"].str.extract(r"cap(\d+)$")[0].astype(float).to_numpy()
    cm = pd.DataFrame({"customer_id": f["customer_id"], "cap": cap, "month": f["ts"].dt.to_period("M"),
                       "push": push, "opted_out": f["opted_out"].to_numpy(dtype=bool),
                       "booked": f["booked"].to_numpy(dtype=bool),
                       "holdout": f["holdout"].to_numpy(dtype=bool)})
    cm = cm[~cm["holdout"]]
    first_m = cm[cm["opted_out"]].groupby("customer_id")["month"].min()
    cm = cm[~(cm["month"] > cm["customer_id"].map(first_m))]
    months = cm.groupby(["customer_id", "month"]).agg(cap=("cap", "first"), pushes=("push", "sum"),
                                                       out=("opted_out", "max"), booked=("booked", "max"))
    arms = months.groupby("cap").agg(customer_months=("out", "size"), opt_out_monthly=("out", "mean"),
                                     pushes_per_month=("pushes", "mean"), booked_monthly=("booked", "mean"))
    arms = arms.reset_index().assign(cap=lambda d: d["cap"].astype(int))
    at_cap = arms[arms["cap"] == po.pushes.max_per_week]
    return {"weekly": tab.rename(columns={"mean": "opt_out", "size": "weeks"}).to_dict(orient="records"),
            "fits": fits, "knee": best["knee"], "slope": best["slope"], "base": best["base"],
            "arms": arms.to_dict(orient="records"),
            "opt_out_monthly": float(at_cap["opt_out_monthly"].iloc[0]) if len(at_cap) else float("nan")}


def gate_checks(cfg: Config, f: pd.DataFrame) -> dict:
    stages = cfg.taxonomy.stage_ids
    treated, control = push_rows(f)
    idea = (f["action"] == "show_products").to_numpy()
    p = f[[f"p_{s}" for s in stages]].to_numpy()
    ai = np.array(stages, dtype=object)[p.argmax(axis=1)]
    rule = f["rule_stage"].to_numpy(dtype=object)
    y = f["booked"].to_numpy(dtype=float)
    out = {}
    for name, st in (("ai", ai), ("rule", rule)):
        rows = []
        for s in stages:
            s1, s0 = idea & treated & (st == s), idea & control & (st == s)
            rows.append({"stage": s, "sent": int(s1.sum()), "booked_sent": _rate(y[s1]), "booked_holdout": _rate(y[s0]),
                         "uplift": _rate(y[s1]) - _rate(y[s0])})
        out[name] = rows
    shows = {s for s, g in cfg.policies.stage_gate.items() if g.show_products is True}

    def gap(rows: list[dict]) -> float:
        a = [r["booked_sent"] for r in rows if r["stage"] in shows]
        b = [r["booked_sent"] for r in rows if r["stage"] not in shows]
        return float(np.nanmean(a) - np.nanmean(b))

    out["shows_products"] = sorted(shows)
    out["booked_gap_ai"], out["booked_gap_rule"] = gap(out["ai"]), gap(out["rule"])
    return out


def nba_checks(cfg: Config, nba: pd.DataFrame, customers: pd.DataFrame, shelf: Shelf) -> dict:
    msg = nba[nba["action"] != "quiet"]
    consent = customers.set_index("customer_id")["consent_data_sharing"].reindex(nba["customer_id"]).to_numpy(bool)
    d = nba.assign(consent_data_sharing=consent)
    rng = np.random.default_rng(seed_for(cfg, "action.faults"))
    bad = faulty_copies(cfg, d, shelf, FAULT_SAMPLE, rng)
    caught = check_messages(cfg, bad, shelf)
    faults = []
    for fault in FAULTS:
        s = (bad["fault"] == fault).to_numpy()
        col = FAULT_CHECK[fault]
        faults.append({"fault": fault, "check": col, "n": int(s.sum()),
                       "caught": _rate(~caught[col].to_numpy()[s]),
                       "flagged_clean": _rate(~d[col].to_numpy(dtype=bool))})
    examples = []
    for a in nba["action"].drop_duplicates().sort_values():
        r = nba[(nba["action"] == a) & ~nba["holdout"]].head(1)
        if len(r):
            r = r.iloc[0]
            examples.append({"customer_id": r["customer_id"], "stage": r["stage"], "action": a, "channel": r["channel"],
                             "message": r["message"], "then": r["then"], "context": json.loads(r["context"]),
                             "reason": r["reason"]})
    t2m, rep = msg["trigger_to_message_min"].to_numpy(), msg["reply_s"].to_numpy()
    return {
        "customers": len(nba), "decided_at": str(pd.Timestamp(nba["decided_at"].iloc[0]).date()),
        "action_mix": nba["action"].value_counts(normalize=True).to_dict(),
        "channel_mix": nba["channel"].value_counts(normalize=True).to_dict(),
        "action_by_stage": pd.crosstab(nba["stage"], nba["action"], normalize="index").round(4).to_dict(orient="index"),
        "rule_agrees": float((nba["rule_action"] == nba["action"]).mean()),
        "disagreements": (nba[nba["rule_action"] != nba["action"]].groupby(["rule_stage", "stage"]).size()
                          .div(len(nba)).sort_values(ascending=False).head(3)
                          .rename("share").reset_index().to_dict(orient="records")),
        "trigger_mix": nba["trigger"].fillna("none").value_counts(normalize=True).to_dict(),
        "material_share": float(nba["material"].mean()), "cooled_off": int(nba["cooled_off"].sum()),
        "cooled_off_share": float(nba["cooled_off"].mean()),
        "push_candidates": int(nba["uplift"].notna().sum()),
        "pushed": int((nba["channel"] == "push").sum()),
        "positive_uplift_share": _rate((nba["uplift"].dropna() > 0).to_numpy()),
        "explored": int(nba["explored"].sum()), "holdout": int(nba["holdout"].sum()),
        "scheduled": int(((nba["channel"] == "push") & (nba["send_at"] > nba["decided_at"] + pd.Timedelta(days=1))).sum()),
        "checks": {c: float(nba[f"check_{c}"].mean()) for c in CHECKS},
        "grounded": float(nba["grounded"].mean()), "compliance": float(nba["compliant"].mean()),
        "faults": faults,
        "trigger_to_message_median_min": float(np.median(t2m)), "trigger_to_message_p95_min": float(np.quantile(t2m, 0.95)),
        "reply_median_s": float(np.median(rep)), "reply_p95_s": float(np.quantile(rep, 0.95)),
        "delays_simulated": True, "examples": examples,
    }


def action_checks(cfg: Config, frame: pd.DataFrame, split: pd.Series, art: dict, store: EventStore,
                  anxiety: np.ndarray, nba: pd.DataFrame, customers: pd.DataFrame, shelf: Shelf,
                  log: Callable[[str], None] = print) -> tuple[dict, ActionEval]:
    test = split.reindex(frame["customer_id"]).to_numpy() == "test"
    up = uplift_checks(cfg, frame, test, art["uplift"])
    lead, model_bands = lead_checks(cfg, frame, test, art["uplift"], art["best_band"])
    anx = anxiety_checks(cfg, frame, store, anxiety)
    fat = fatigue_checks(cfg, frame)
    gate = gate_checks(cfg, frame)
    now = nba_checks(cfg, nba, customers, shelf)
    out = {
        "model": "T-learner uplift (two LightGBM classifiers on randomized pushes) behind rule-based stage gate, "
                 "guardrails and push limits; templated wording in the customer's tone",
        "customers_test": int((split == "test").sum()), "decisions": len(frame),
        "uplift": up, "lead": lead, "anxiety": anx, "fatigue": fat, "gate": gate, "next_best_action": now,
        # headline numbers, as in the dashboard contract
        "trigger_to_message_median_min": now["trigger_to_message_median_min"],
        "trigger_to_message_p95_min": now["trigger_to_message_p95_min"],
        "reply_median_s": now["reply_median_s"], "reply_p95_s": now["reply_p95_s"],
        "grounded": now["grounded"], "compliance": now["compliance"],
        "push_uplift_pts": up["push_uplift_pts"], "opt_out_monthly": fat["opt_out_monthly"],
    }
    log(f"  held-out pushes: logged uplift {100 * up['logged_uplift']:+.2f} pts, predicted {100 * up['predicted_uplift']:+.2f}; "
        f"pushes the model would send {100 * up['realized_selected']:+.2f} pts ({up['selected_share']:.0%} of pushes)")
    log(f"  maturity reminders: best lead {lead['best_band']} days (held out {lead['best_band_test']}, direct "
        f"{lead['best_band_direct']}); fatigue knee {fat['knee']} pushes a week, slope {fat['slope']:+.4f}; "
        f"opt-out a month at a cap of {cfg.policies.pushes.max_per_week}: {fat['opt_out_monthly']:.2%}")
    log(f"  next best action: compliance {now['compliance']:.1%}, grounded {now['grounded']:.1%}; "
        f"delays (simulated) p95 {now['trigger_to_message_p95_min']:.1f} min, reply {now['reply_p95_s']:.2f} s")
    ev = ActionEval(frame=frame, test=test, store=store, anxiety=anxiety, uplift=art["uplift"],
                    band=art["best_band"], model_bands=model_bands)
    return out, ev
