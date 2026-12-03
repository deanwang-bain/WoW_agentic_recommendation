"""reports/m1_world.md: the world by true segment. Simulation only, so it lives with the simulator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wow_hp.config import DISCLAIMER, Config, repo_root
from wow_hp.simulator.history import intensity_at
from wow_hp.simulator.market import drawdown


def _fmt(v: object) -> str:
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "–"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.2f}" if abs(v) >= 10 else f"{v:.3f}".rstrip("0").rstrip(".") if v != 0 else "0"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return str(v)


def table(df: pd.DataFrame, index: bool = True, label: str = "") -> str:
    d = df.rename_axis(label or df.index.name or "").reset_index() if index else df
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def _rule_check(world, when: pd.Timestamp) -> pd.DataFrame:
    cfg, h = world.cfg, world.history
    d = h.concerns_rule[h.concerns_rule["as_of"] == when].set_index("customer_id")
    c = intensity_at(world.intensity, h.concern_changes, when + pd.Timedelta(days=1)).loc[d.index]
    out = {}
    for con in cfg.taxonomy.concerns:
        if not con.rule:
            continue
        fires = d.eval(con.rule).fillna(False).astype(bool).to_numpy()
        true = c[con.id].to_numpy() > 0
        if con.id == "maturity_coming":  # time-bound: present when it matters and a maturity is near
            true = true & (d["maturing_90d"].to_numpy() > 0)
        out[con.id] = {
            "rule fires": fires.mean(), "truly present": true.mean(),
            "precision": (fires & true).sum() / max(fires.sum(), 1), "recall": (fires & true).sum() / max(true.sum(), 1),
        }
    return pd.DataFrame(out).T


def world_report(world) -> Path:
    cfg, p, h, shelf = world.cfg, world.people, world.history, world.shelf
    w, tx = cfg.world, cfg.taxonomy
    segs = list(w.segment_mix)
    by = p.groupby("segment")
    first, last = h.concerns_rule["as_of"].min(), h.concerns_rule["as_of"].max()
    lines: list[str] = []
    add = lines.append

    add("# M1: world (customers, products, holdings)\n")
    add(f"*{DISCLAIMER}* Simulation only: this report reads the planted truth.\n")
    add("## Run")
    n_notes = int(shelf.l3["launch_date"].notna().sum())
    add(f"- Seed {w.seed}; {len(p):,} customers; history {w.calendar.start} to {last.date()} "
        f"({len(h.returns)} month ends).")
    add(f"- Shelf: {len(shelf.l1)} L1, {len(shelf.l2)} L2, {len(shelf.l3) - n_notes} standing L3 plus "
        f"{n_notes:,} launched notes ({w.shelf.structured_note_launches_per_week} a week).")
    add(f"- Tables: holdings {len(h.holdings):,} rows, transactions {len(h.transactions):,}, "
        f"concerns_rule {len(h.concerns_rule):,}.\n")

    add("## Segments (truth)")
    mix = pd.DataFrame({"planted": pd.Series(w.segment_mix), "realised": p["segment"].value_counts(normalize=True)})
    add(table(mix.loc[segs], label="segment") + "\n")
    traits = pd.DataFrame({t: by[t].mean() for t in w.segment_traits}).loc[segs]
    planted = pd.DataFrame({t: {s: v[0] for s, v in m.items()} for t, m in w.segment_traits.items()}).loc[segs]
    add("Trait means, realised (planted in brackets). Scores are clipped to [0, 1] and rates at 0, which moves "
        "a few means slightly.\n")
    both = traits.round(3).astype(str) + " (" + planted.astype(str) + ")"
    add(table(both) + "\n")

    add("## Observable profile by segment")
    prof = pd.DataFrame({
        "age": by["age"].mean(), "dependants": by["dependants"].mean(), "CKA passed": by["cka_passed"].mean(),
        "has RM": by["rm_id"].apply(lambda s: s.notna().mean()), "consent": by["consent_data_sharing"].mean(),
        "fact-find": by["fact_find_date"].apply(lambda s: s.notna().mean()),
        "risk profile": by["risk_profile"].mean(),
    }).loc[segs]
    add(table(prof) + "\n")
    tiers = pd.DataFrame({
        "share": p["tier"].value_counts(normalize=True), "planted": pd.Series(w.customers.tiers),
        "median AUM (SGD)": p.groupby("tier")["aum_start"].median(),
        "median income (SGD)": p.groupby("tier")["annual_income"].median(),
        "has RM": p.groupby("tier")["rm_id"].apply(lambda s: s.notna().mean()),
    }).loc[list(w.customers.tiers)]
    add(table(tiers, label="tier") + "\n")

    add("## True concerns by segment")
    add(f"Share of customers with the concern present (intensity above {w.concern_floor}). Planted mean intensities "
        "are in `world.yaml: concern_means`; unlisted concerns have mean 0, so noise alone gives a small base rate.\n")
    present = (world.intensity > 0).assign(segment=p.set_index("customer_id")["segment"]).groupby("segment").mean()
    add(table(present.loc[segs].T, label="concern") + "\n")

    add("## What the rules can measure")
    add("Each rule in `taxonomy.yaml` evaluated on `concerns_rule` as written, against the true concern. "
        "This is a check that the measurable inputs carry the planted signal, not the rule-based step itself (M3).\n")
    for when in (first, last):
        add(f"**{when.date()}**\n")
        add(table(_rule_check(world, when), label="concern") + "\n")
    add("- **Idle cash and income shortfall** need the plan and the income need from the fact-find, so they "
        "are visible only for the 40% with one, and only after its date (all fact-finds fall in the last "
        f"{w.population.fact_find_months} months). Hence no firing at the start.")
    add("- **Risk above profile, protection and legacy** are measured with noise; mild true concerns stay "
        "below the rule thresholds, so recall is lower than precision.")
    add("- **Maturity coming** is time-bound: it counts as present when the customer cares and a maturity "
        "falls within 90 days. The rule also fires for large maturities of customers who do not care.")
    add("- **Three concerns have no rule** (retirement_short, currency_mismatch, spread_across_banks); only the "
        "AI-based model can infer them, from the E5 signals, RM notes and held-away data (M2–M3).\n")

    add("## Goals (truth) and stated goals")
    g = world.goals.merge(p[["customer_id", "segment", "fact_find_date"]], on="customer_id")
    rate = g.pivot_table(index="goal", columns="segment", values="has_goal", aggfunc="mean")[segs]
    add("Share of customers holding each goal:\n")
    add(table(rate.loc[tx.goal_ids]) + "\n")
    implied = g[g["has_goal"]].groupby("goal")["implied_only"].mean().reindex(tx.goal_ids).fillna(0)
    stated = g[g["has_goal"] & g["fact_find_date"].notna()].groupby("goal").size().reindex(tx.goal_ids).fillna(0)
    add("Goals that only an E5 signal reveals (no concern behind them), and stated goals on file:\n")
    add(table(pd.DataFrame({"held by": g.groupby("goal")["has_goal"].mean().loc[tx.goal_ids],
                            "signal only": implied, "stated rows": stated.astype(int)})) + "\n")
    sig = pd.DataFrame({
        "new dependant": by["new_dependant"].mean(), "foreign tuition": by["foreign_tuition_payments"].mean(),
        f"family spend > {w.population.family_spend_goal_share}":
            by["family_spend_share"].apply(lambda s: (s > w.population.family_spend_goal_share).mean()),
        "over 50, no retirement plan": by["age_over_50_no_pension"].mean(),
    }).loc[segs]
    add("E5 signals by segment (observable; written to `profile_features` in M2):\n")
    add(table(sig) + "\n")

    add("## Holdings")
    l1_of = dict(zip(shelf.l2["l2"], shelf.l2["l1"], strict=True))
    seg_of = p.set_index("customer_id")["segment"]
    for when in (first, last):
        hh = h.holdings[h.holdings["as_of"] == when]
        cash = h.concerns_rule[h.concerns_rule["as_of"] == when].set_index("customer_id")
        cash = (cash["aum"] * cash["cash_share"]).groupby(seg_of).sum()
        mix = hh.assign(l1=hh["l2"].map(l1_of), segment=hh["customer_id"].map(seg_of)).pivot_table(
            index="segment", columns="l1", values="value_sgd", aggfunc="sum").fillna(0)
        mix["cash"] = cash
        add(f"Share of AUM by L1, {when.date()}:\n")
        add(table(mix.div(mix.sum(axis=1), axis=0).loc[segs]) + "\n")
    last_h = h.holdings[h.holdings["as_of"] == last]
    add("- **Cash builds up for customers who rarely invest themselves** (delegators, preservers, planners): "
        f"without a contact {1 - w.planted_effects.E7_maturity_timing.base_reinvest_no_contact:.0%} of maturities "
        "are paid to cash, and only self-directed customers or an RM at a contact put it back to work (E7, "
        "see reports/m2_truth.md).")
    add(f"- Products held at the end: median {last_h.groupby('customer_id').size().median():.0f} per customer.")
    ft = list(w.shelf.tenor_months)
    cr_last = h.concerns_rule[h.concerns_rule["as_of"] == last].set_index("customer_id")
    band = pd.cut(world.intensity.loc[cr_last.index, "maturity_coming"], [-0.01, 0, 0.4, 1.0],
                  labels=["0", "0–0.4", "above 0.4"])
    ft_share = last_h[last_h["l2"].isin(ft)].groupby("customer_id")["value_sgd"].sum().reindex(cr_last.index).fillna(0)
    ft_share = ft_share / cr_last["aum"]
    add("- Fixed-term share of AUM by true maturity intensity (end): "
        + "; ".join(f"{k}: {v:.2f}" for k, v in ft_share.groupby(band, observed=False).mean().items()) + ".")
    conc = pd.cut(world.intensity.loc[cr_last.index, "concentration"], [-0.01, 0, 0.4, 1.0],
                  labels=["0", "0–0.4", "above 0.4"])
    add("- Largest market position / AUM by true concentration intensity (end): "
        + "; ".join(f"{k}: {v:.2f}" for k, v in cr_last["max_exposure_share"].groupby(conc, observed=False)
                    .mean().items()) + ".\n")

    add("## Transactions")
    t = h.transactions
    add(table(t.groupby(["side", "channel"]).size().rename("rows").reset_index(), index=False) + "\n")
    trades = t[t["side"].isin(["buy", "sell"]) & (t["channel"] != "auto")]
    per = trades.groupby("customer_id").size().reindex(p["customer_id"]).fillna(0) / len(h.returns)
    app = trades.assign(app=trades["channel"] == "app").groupby("customer_id")["app"].mean()
    tr = pd.DataFrame({
        "trait trades/month": by["trades_per_month"].mean(),
        "observed trades/month": per.groupby(p.set_index("customer_id")["segment"]).mean(),
        "trait self-direction": by["self_direction"].mean(),
        "observed app share": app.groupby(seg_of).mean(),
    }).loc[segs]
    add(table(tr) + "\n")
    add("- Each switch is two trades (a sale and a purchase), and customers with fewer than two tradable "
        "positions do not trade. Customers without an RM trade in the app, which lifts the app share above "
        "the self-direction trait for RM-reliant segments.\n")

    add("## Market path")
    r = h.returns
    l2_market = shelf.l2[~shelf.l2["l2"].isin(list(w.shelf.tenor_months)) & (shelf.l2["type"] != "service")]
    used = [x for x in r.columns if x in set(l2_market["l1"])]  # fixed-term products accrue instead
    mk = pd.DataFrame({"cumulative return": (1 + r[used]).prod() - 1,
                       "worst drawdown": r[used].apply(lambda s: drawdown(s).max())})
    add(table(mk, label="L1") + "\n")
    eq = drawdown(r["equities"]) if "equities" in r else None
    if eq is not None:
        months = int((eq > w.market.drawdown_threshold).sum())
        add(f"- Months with equities more than {w.market.drawdown_threshold:.0%} below their peak: {months}. "
            "E8 uses these from M2. Fixed-term products accrue their yield and do not follow the path.\n")

    base = float(np.mean([(world.intensity[c] > 0).groupby(seg_of).mean().min() for c in tx.concern_ids]))
    _choices(lines, cfg, base)

    path = repo_root() / "reports" / "m1_world.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _choices(lines: list[str], cfg: Config, base_rate: float) -> None:
    w = cfg.world
    pf, ms = w.portfolio, w.measurement
    add = lines.append
    add("## Choices made in M1")
    add("These fill gaps the design leaves open. All values are in `configs/world.yaml`.\n")
    add("1. **Measurable inputs follow true intensity:** each is `a + b x intensity + noise` (`measurement`). "
        "Idle cash, concentration, risk above profile and maturities are built into the starting holdings, "
        "then move with the market and the customer's own trades.")
    add("2. **Concentration** (`max_exposure_share`) is the largest single market position or theme "
        f"(products sharing an `adds_to`) over total AUM including cash. Product types "
        f"{' and '.join(pf.concentration_excludes)} are excluded, as they carry no market exposure.")
    add(f"3. **Fixed-term products** ({', '.join(w.shelf.tenor_months)}) accrue their yield and do not follow "
        f"the market path. At maturity they roll into a fresh term (for notes, the latest launch) with the E7 "
        f"reinvest rate: {w.planted_effects.E7_maturity_timing.base_reinvest_no_contact:.0%} without a contact, more "
        "with an RM call or a WoW reminder at a good lead; the rest is paid to cash.")
    add(f"4. **Idle cash is put back to work** each month with probability {pf.redeploy_monthly[0]} + "
        f"{pf.redeploy_monthly[1]} x self-direction, or by the RM at a contact "
        f"({w.takeup_process.rm_redeploy_per_contact:.0%} of contacts), towards the customer's own target mix.")
    add("5. **Trades are switches** between two different tradable positions, value-weighted on both legs with "
        "a symmetric cap, so trading reshuffles a portfolio without pulling it towards equal weights.")
    add("6. **Fact-find visibility:** `planned_cash_share` and `stated_income_need` appear in `concerns_rule` "
        f"only from the fact-find date. Fact-finds fall in the last {w.population.fact_find_months} months.")
    add("7. **Maturity coming is time-bound in the truth:** the concern matters only when a maturity falls "
        "within 90 days. True intensities are otherwise fixed over the three years in M1.")
    add("8. **Goals:** a goal is held when a linked concern is present or an E5 signal implies it. Stated goals "
        "are the true goals of customers with a fact-find, in order of strength.")
    add(f"9. **Noise:** concern intensity has noise sd {w.concern_noise_sd} and counts as present above "
        f"{w.concern_floor}. Protection cover noise sd is {ms['protection_short'].noise_sd} years of income.\n")
    add("## Open items for M2")
    add("- **Write `profile_features`** with the E5 signals. They are held in memory in M1. M2 also writes take-up, "
        "app events, RM notes, decisions, outcomes and the stage and effect truth.")
    add("- **RM-led sales over the three years, with the logged policy in the last six months.** These act on "
        "the cash that builds up for RM-reliant customers (see Holdings).")
    add("- **E8 uses the equity drawdown months** shown above.")
    add(f"- **For review: concern prevalence.** Within a segment, a planted concern is present for nearly "
        f"everyone. Noise alone gives about {base_rate:.0%} of other customers each concern. This is "
        "realistic for mild concerns, but it caps precision for any model. A higher `concern_floor` would "
        "lower the base rate. Not changed without sign-off.")
