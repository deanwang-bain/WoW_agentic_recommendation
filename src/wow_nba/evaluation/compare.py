"""Policy comparison (M7): hit ladder, holdout lift, attribution, off-policy evaluation, small-sample
reality check and the rules ablation. Writes `reports/results.md`.

Everything here uses observable tables only (decisions, outcomes, client events). The one section
that explains results through the planted truth is produced by `truth_check.forward_truth`, the
only module allowed to read truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_nba import contracts
from wow_nba.config import Config
from wow_nba.decision.engine import in_holdout
from wow_nba.evaluation.reporting import table, write_report

ABLATION = {"cooling_off", "fatigue"}


def runs(cfg: Config) -> dict[str, str]:
    out = {p: contracts.forward_run(p) for p in cfg.policies.policies_to_compare}
    out["P2 without cooling-off and fatigue"] = contracts.forward_run("P2_uplift_rules", ABLATION)
    return {k: v for k, v in out.items() if contracts.exists("decisions", v) and contracts.exists("outcomes", v)}


def load(run: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = contracts.read("decisions", run).merge(contracts.read("outcomes", run), on="rec_id")
    ce = contracts.read("client_events", run)
    return d, ce


CELLS = (["mode"], ["mode", "need"], ["mode", "need", "action"], ["mode", "need", "action", "segment_pred"])
SHRINK = 20.0  # pseudo-decisions pulling a sparse holdout cell towards its parent cell


def _cell_codes(t: pd.DataFrame, h: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray, int]]:
    out = []
    for cols in CELLS:
        codes = pd.concat([t[cols], h[cols]]).groupby(cols, dropna=False, observed=True).ngroup().to_numpy()
        out.append((codes[: len(t)], codes[len(t):], int(codes.max()) + 1 if len(codes) else 0))
    return out


def _baseline(levels: list, yh: np.ndarray, wh: np.ndarray) -> np.ndarray:
    """Holdout mean outcome in each treated decision's cell, shrunk level by level towards the
    parent cell, so a cell with few holdout decisions borrows from its mode x need x action."""
    mu = np.full(len(levels[0][0]), (wh * yh).sum() / max(wh.sum(), 1e-9))
    for tc, hc, n in levels:
        s, c = np.bincount(hc, wh * yh, n), np.bincount(hc, wh, n)
        mu = (s[tc] + SHRINK * mu) / (c[tc] + SHRINK)
    return mu


def programme_lift(d: pd.DataFrame, clients: pd.DataFrame, share: float, col: str = "exposure_hit",
                   boot: int = 400, seed: int = 5) -> tuple[float, float, float]:
    """Incremental `col` per 1,000 treated clients, with a client-cluster bootstrap 95% CI.

    Each delivered decision is compared with the same policy's would-have decisions for global-
    holdout clients in the same cell (mode x need x action x predicted segment). The push budget
    is applied before the holdout flag, so holdout decisions are drawn exactly like delivered
    ones and the comparison is unbiased; stratifying removes the noise of comparing whole client
    totals, whose decision counts vary a lot. It estimates the same quantity as the planted-truth
    table: the summed effect of the decisions the policy delivered.
    """
    ids = clients["client_id"].to_numpy(str)
    hold = in_holdout(ids, share)
    x = d[d["mode"] != "rm"]
    t, h = x[x["delivered"]], x[x["holdout_flag"] == "global"]
    yt, yh = t[col].to_numpy(float), h[col].to_numpy(float)
    levels = _cell_codes(t, h)
    cidx = {c: i for i, c in enumerate(ids)}
    ct = t["client_id"].map(cidx).to_numpy(int)
    ch = h["client_id"].map(cidx).to_numpy(int)

    def est(wc: np.ndarray) -> float:
        wt, wh = wc[ct], wc[ch]
        mu = _baseline(levels, yh, wh)
        return 1000 * float((wt * (yt - mu)).sum() / max(wc[~hold].sum(), 1e-9))

    point = est(np.ones(len(ids)))
    rng = np.random.default_rng(seed)
    bs = [est(rng.poisson(1.0, len(ids)).astype(float)) for _ in range(boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, float(lo), float(hi)


def policy_table(cfg: Config, rs: dict[str, str], clients: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    share = cfg.policies.holdouts.global_
    ids = clients["client_id"].to_numpy(str)
    n_treated = int((~in_holdout(ids, share)).sum())
    weeks = cfg.world.calendar.forward_weeks
    rows, raw = [], {}
    for label, run in rs.items():
        d, ce = load(run)
        raw[label] = (d, ce)
        dl = d[d["delivered"] & (d["mode"] != "rm")]
        ev, cv = dl[dl["mode"] == "event"], dl[dl["mode"] == "conversation"]
        hits = dl[dl["exposure_hit"]]
        inc, lo, hi = programme_lift(d, clients, share)
        val, vlo, vhi = programme_lift(d, clients, share, "hit_value")
        treated_ce = ce[~ce["client_id"].isin(set(ids[in_holdout(ids, share)]))]
        opt = (treated_ce["type"] == "opt_out").sum() / n_treated * 1000
        comp = (treated_ce["type"] == "complaint").sum() / n_treated * 1000
        rows.append({
            "policy": label,
            "pushes /1k clients/wk": len(ev) / n_treated * 1000 / weeks,
            "conv. recs /1k clients/wk": len(cv) / n_treated * 1000 / weeks,
            "raw hit rate": dl["exposure_hit"].mean(),
            "incr. hits /1k clients": inc, "95% CI": f"[{lo:.0f}, {hi:.0f}]",
            "incr. value S$ /1k clients": val, "value CI": f"[{vlo:,.0f}, {vhi:,.0f}]",
            "quality of hits": hits["quality_ok"].astype(float).mean(),
            "opt-outs /1k": opt, "complaints /1k": comp,
        })
    return pd.DataFrame(rows), raw


def ladder_table(raw: dict) -> pd.DataFrame:
    rows = []
    for label, (d, _) in raw.items():
        for mode in ("event", "conversation"):
            dl = d[d["delivered"] & (d["mode"] == mode)]
            ho = d[(d["holdout_flag"] == "global") & (d["mode"] == mode)]
            if dl.empty:
                continue
            rows.append({"policy": label, "mode": mode, "n delivered": len(dl), "engaged": dl["engaged"].mean(),
                         "interested": dl["interested"].mean(), "exposure hit": dl["exposure_hit"].mean(),
                         "holdout hit": ho["exposure_hit"].mean() if len(ho) else np.nan,
                         "quality ok (hits)": dl.loc[dl["exposure_hit"], "quality_ok"].astype(float).mean(),
                         "opt-out 7d": dl["opt_out"].mean()})
    return pd.DataFrame(rows)


def local_lift(d: pd.DataFrame, by: str = "need", min_n: int = 30) -> pd.DataFrame:
    """Greedy choice vs the next-best alternative (local holdout), within each stratum."""
    dl = d[d["delivered"] & (d["mode"] != "rm")]
    g = dl[(dl["holdout_flag"] == "none") & ~dl["explored"]]
    lo = dl[dl["holdout_flag"] == "local"]
    rows = []
    for k in sorted(set(lo[by])):
        a, b = g.loc[g[by] == k, "exposure_hit"].astype(float), lo.loc[lo[by] == k, "exposure_hit"].astype(float)
        if len(a) < min_n or len(b) < min_n:
            continue
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        rows.append({by: k, "n greedy": len(a), "n local": len(b), "greedy hit": a.mean(), "next-best hit": b.mean(),
                     "lift": diff, "+/-": 1.96 * se})
    return pd.DataFrame(rows)


def attribution_table(raw: dict, hist: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, d in [("P0 history", hist)] + [(k, v[0]) for k, v in raw.items()]:
        dl = d[d["delivered"] & (d["mode"] != "rm")]
        ho = d[d["holdout_flag"] == "global"]
        rm = dl[dl["action"] == "rm_handoff"]
        rm_h = ho[ho["action"] == "rm_handoff"]
        rows.append({
            "run": label, "hit rate (rec_id)": dl["exposure_hit"].mean(),
            "hit rate (app last touch)": dl["hit_app_last_touch"].mean(),
            "share of hits via RM": (dl["hit_channel"] == "rm").sum() / max(dl["exposure_hit"].sum(), 1),
            "rm_handoff lift (rec_id)": rm["exposure_hit"].mean() - rm_h["exposure_hit"].mean(),
            "rm_handoff lift (last touch)": rm["hit_app_last_touch"].mean() - rm_h["hit_app_last_touch"].mean(),
        })
    return pd.DataFrame(rows)


def small_sample(hist: pd.DataFrame, ns: tuple[int, ...] = (50, 20_000), boot: int = 2000,
                 seed: int = 9) -> tuple[pd.DataFrame, float]:
    """Incremental hit rate (delivered push vs global holdout) at beta vs full scale."""
    ev = hist[(hist["policy"] == "P0_wow_today_proxy") & (hist["mode"] == "event")]
    t = ev.loc[ev["delivered"], "exposure_hit"].to_numpy(float)
    c = ev.loc[ev["holdout_flag"] == "global", "exposure_hit"].to_numpy(float)
    rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        diffs = np.array([rng.choice(t, n).mean() - rng.choice(c, n).mean() for _ in range(boot)])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"n per arm": n, "mean lift": diffs.mean(), "95% interval": f"[{lo:+.3f}, {hi:+.3f}]",
                     "P(estimate <= 0)": float((diffs <= 0).mean())})
    return pd.DataFrame(rows), float(t.mean() - c.mean())


def ope_vs_forward(cfg: Config, raw: dict) -> pd.DataFrame:
    from wow_nba.evaluation.ope import ope_report

    o, _ = ope_report(cfg)
    rows = []
    for r in o.itertuples(index=False):
        name = r.policy.split(" ")[0]
        fwd = np.nan
        if name in raw:
            d = raw[name][0]
            ev = d[(d["mode"] == "event") & (d["need"] != "maturity")]
            fwd = ev.loc[ev["delivered"], "exposure_hit"].mean() - ev.loc[ev["holdout_flag"] == "global",
                                                                            "exposure_hit"].mean()
        rows.append({"policy": r.policy, "push share": r.push_share,
                     "IPS /1k opps": f"{r.ips:.1f} [{r.ips_lo:.1f}, {r.ips_hi:.1f}]",
                     "SNIPS /1k opps": f"{r.snips:.1f} [{r.snips_lo:.1f}, {r.snips_hi:.1f}]",
                     "DR /1k opps": f"{r.dr:.1f} [{r.dr_lo:.1f}, {r.dr_hi:.1f}]",
                     "OPE incr. per push (DR)": r.dr_per_push, "forward incr. per push": fwd})
    return pd.DataFrame(rows)


def _ablation_text(pt: pd.DataFrame, on: str, off: str) -> str:
    """Read the ablation off the numbers rather than asserting a conclusion."""
    a, b = (pt[pt["policy"] == k].iloc[0] for k in (on, off))

    def rel(x: float, y: float) -> str:
        return f"{100 * (x / y - 1):+.0f}%" if y else "n/a"

    lo_a, hi_a = (float(v) for v in a["95% CI"].strip("[]").split(","))
    lo_b, hi_b = (float(v) for v in b["95% CI"].strip("[]").split(","))
    overlap = lo_a <= b["incr. hits /1k clients"] <= hi_a or lo_b <= a["incr. hits /1k clients"] <= hi_b
    d = a["incr. hits /1k clients"] - b["incr. hits /1k clients"]
    return (f"With cooling-off and fatigue on, opt-outs change by {rel(a['opt-outs /1k'], b['opt-outs /1k'])} "
            f"and complaints by {rel(a['complaints /1k'], b['complaints /1k'])}; incremental hits change by "
            f"{d:+.0f} per 1,000 clients, which is {'within' if overlap else 'outside'} the noise of the two "
            "estimates. The rules guard the relationship (P5 anxiety, P8 fatigue); whether they cost "
            "incremental hits is a question the sample size has to answer.")


def results_report(cfg: Config, truth_section: str = "") -> str:
    """`truth_section` comes from `truth_check.forward_truth` (the CLI passes it in), so this
    module itself never touches truth."""
    clients = contracts.read("clients")
    rs = runs(cfg)
    hist = contracts.read("decisions").merge(contracts.read("outcomes"), on="rec_id")
    secs: list[str] = []
    if not rs:
        secs.append("No forward runs found. Run `wow simulate --policy ...` first.")
        return str(write_report("results.md", "Results: policy comparison", secs))
    pt, raw = policy_table(cfg, rs, clients)
    weeks = cfg.world.calendar.forward_weeks
    def pick(col: str, ci: str | None = None, low: bool = False, fmt: str = "{:.3f}") -> str:
        i = pt[col].idxmin() if low else pt[col].idxmax()
        txt = f"{pt.loc[i, 'policy']} ({fmt.format(pt.loc[i, col])}{' ' + pt.loc[i, ci] if ci else ''})"
        if ci:  # say so when the runner-up's interval overlaps the winner's
            lo = float(pt.loc[i, ci].strip("[]").replace(",", "").split()[0])
            others = pt.drop(index=i)
            close = others[others[col] >= lo]["policy"].tolist()
            if close:
                txt += f"; not separable at this sample size from {', '.join(close)}"
        return txt

    best = {
        "incremental hits": pick("incr. hits /1k clients", "95% CI", fmt="{:.0f}"),
        "incremental value": pick("incr. value S$ /1k clients", "value CI", fmt="S${:,.0f}"),
        "raw hit rate": pick("raw hit rate"),
        "quality": pick("quality of hits"),
        "fewest opt-outs": pick("opt-outs /1k", low=True, fmt="{:.2f} per 1k"),
    }
    secs.append(
        "## Answer\n"
        f"Forward simulation: {len(clients):,} clients, {weeks} weeks, same world state and same random draws "
        "for every policy (common random numbers), same daily push budget.\n\n"
        + "\n".join(f"- **{k}:** {v}" for k, v in best.items())
        + "\n\nIncremental = each delivered decision's outcome minus the outcome of the same policy's "
        "would-have decisions for the 10% global holdout in the same cell (mode x need x action x "
        "predicted segment), summed per 1,000 treated clients, with a client-cluster bootstrap CI. Raw "
        "hit rate counts sure things too; incremental does not. The planted-truth section below "
        "explains *why* each policy lands where it does.")
    secs.append("## Policy comparison (forward simulation)\n" + table(pt, "{:.3f}"))
    secs.append("## Hit ladder by mode\nDelivered decisions, windows from `configs/policies.yaml`. "
                "`holdout hit` is the same policy's would-have decisions for global-holdout clients.\n\n"
                + table(ladder_table(raw), "{:.3f}"))
    if truth_section:
        secs.append(truth_section)
    ll = local_lift(hist[hist["policy"] == "P0_wow_today_proxy"])
    secs.append("## Local holdouts: does each action beat the next best? (P0 history)\nGreedy choice vs the "
                "next-best action family, randomised per decision (10%).\n\n" + table(ll, "{:.3f}"))
    loc_rows = []
    for label, (d, _) in raw.items():
        t = local_lift(d.assign(all="all"), by="all")
        if len(t):
            loc_rows.append(t.assign(policy=label).drop(columns=["all"]))
    if loc_rows:
        secs.append("Forward runs, pooled over needs:\n\n" + table(pd.concat(loc_rows)[[
            "policy", "n greedy", "n local", "greedy hit", "next-best hit", "lift", "+/-"]], "{:.3f}"))
    secs.append("## Attribution with and without `rec_id`\nWith `rec_id`, an RM booking that follows a "
                "handoff counts for that recommendation (up to 14 days); app-last-touch only sees app "
                "trades. Without the `rec_id` the RM channel's contribution disappears and the "
                "handoff looks worthless.\n\n" + table(attribution_table(raw, hist), "{:.3f}"))
    try:
        ov = ope_vs_forward(cfg, raw)
        secs.append(
            "## Off-policy evaluation from the P0 log\nIPS, SNIPS and doubly robust estimates of each "
            "policy's incremental exposure hits per 1,000 event opportunities, from the history log "
            "alone, scored on the 20% test clients the models never trained on. The target picks an "
            "action family or `none` on each logged opportunity, with the exposure as logged; the "
            "holdout propensity is the realised holdout share of the log. Maturities are left out: "
            "they are a sequential decision (the need recurs daily and P0 defers its reinvest push to "
            "the chosen lead), which single-row importance weights cannot represent; the forward "
            "simulation evaluates them. The last column is the forward-simulated incremental hit rate "
            "per delivered non-maturity push in event mode, for comparison. "
            "The P0 row is the on-policy sanity check: IPS and SNIPS equal the plain delivered-minus-"
            "holdout difference exactly, and DR must agree within noise. OPE cannot see exposure "
            "re-ranking, budget re-allocation, the quality rules' effect on later decisions or online "
            "learning; the forward simulation can. Brackets are client-cluster bootstrap 95% CIs.\n\n"
            + table(ov, "{:.3f}"))
    except (FileNotFoundError, KeyError) as e:  # older logs without family propensities
        secs.append(f"## Off-policy evaluation\nSkipped: {e}")
    ss, full = small_sample(hist)
    secs.append(
        "## Small-sample reality check\nBootstrap of P0's push lift (delivered vs global holdout, event "
        f"mode; full-log estimate {full:+.3f}) with n decisions per arm.\n\n" + table(ss, "{:.3f}")
        + "\n\nAt n = 50 the interval spans zero and the sign is wrong a large share of the time. A "
        "50-client beta can show the experience works and collect qualitative feedback, but it "
        "cannot prove incrementality.")
    abl = [k for k in rs if k.startswith("P2")]
    if len(abl) == 2:
        secs.append("## Rules ablation (P2 with and without the quality rules)\n"
                    + table(pt[pt["policy"].isin(abl)][["policy", "incr. hits /1k clients", "raw hit rate",
                                                         "quality of hits", "opt-outs /1k", "complaints /1k",
                                                         "pushes /1k clients/wk"]], "{:.3f}")
                    + "\n\n" + _ablation_text(pt, *abl))
    return str(write_report("results.md", "Results: policy comparison", secs))
