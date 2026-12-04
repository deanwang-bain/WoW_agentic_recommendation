"""Step 6 wording: a message in the customer's tone from a fixed context, and the checks every message passes.

Templates by default (`models.yaml: action.wording`). The tone comes from the AI-based segment (step 1):
an opener and a closer around the same facts. Every number and product name a message may use sits in its
context; the language-model path (`genai.enabled`) would get the same context and go through the same checks.

Checks (`action.checks`), on every message:
- only_listed_products: no product of the shelf is named unless it is in `products_to_mention` (products
  shown) or `holdings_to_mention` (the customer's own holdings, e.g. one about to mature);
- risk_statement: a message that names a product carries the risk statement;
- no_return_promises: none of `banned_phrases`;
- quiet_hours_consent_limits: a push is not sent in quiet hours, to an opted-out customer or over the weekly
  limit; consent-only products only with consent; nothing is delivered to the holdout.
Grounded: every number in the message appears among the context's facts or listed product names.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.rules.push_limits import in_quiet_hours

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
CHECKS = ("only_listed_products", "risk_statement", "no_return_promises", "quiet_hours_consent_limits")


def money(x: float) -> str:
    return f"SGD {x:,.0f}"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%" if abs(x) < 0.1 else f"{100 * x:.0f}%"


def day_text(ts: pd.Timestamp) -> str:
    return f"{ts.day} {ts:%b %Y}"


@dataclass
class Shelf:
    """Product names the checks scan for."""

    l3_name: dict[str, str]
    names: list[str]  # every L3 name on the shelf, longest first

    @classmethod
    def from_tables(cls, l3: pd.DataFrame) -> Shelf:
        names = sorted(set(l3["name"].astype(str)), key=len, reverse=True)
        return cls(l3_name=dict(zip(l3["l3"], l3["name"].astype(str), strict=True)), names=names)


def _list(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def what_is_happening(trigger: dict | None, concern: str | None) -> str:
    """One sentence from the trigger's facts, or the customer's top concern without one."""
    if not trigger:
        return f"What may matter to you now: {concern.lower()}." if concern else "Your portfolio is on track."
    f, what = trigger["facts"], trigger["what"]
    if what == "execution":
        return f"You opened an order ticket on {f['ticket_date']} and did not submit it."
    if what == "maturity":
        return (f"Your {f['maturing_product']} worth {f['maturity_amount']} matures on {f['maturity_date']}, "
                f"in {f['maturity_days']} days.")
    if what == "idle_cash":
        return (f"Cash is {f['cash_share']} of your portfolio against the {f['planned_cash_share']} you planned: "
                f"about {f['idle_amount']} is sitting idle.")
    if what == "consolidation":
        return f"About {f['held_away_share']} of the wealth you shared with us sits at other banks."
    if what == "new_dependant":
        return "A new dependant is on file: your plans and cover may need a look."
    if what == "fact_find":
        return f"Your last fact-find was on {f['fact_find_date']}: a good moment to check your goals."
    if what == "concentration":
        return f"Your largest exposure is {f['max_exposure_share']} of your portfolio."
    if what == "risk_above_profile":
        return f"Your portfolio's risk is {f['portfolio_risk']} against your risk profile of {f['risk_profile']}."
    if what == "income_shortfall":
        return f"Your portfolio yields {f['portfolio_yield']} against the {f['income_need']} income you need."
    if what == "maturity_coming":
        return f"About {f['maturing_90d']} of your holdings matures in the next 90 days."
    if what == "protection_short":
        return f"Your life cover is {f['sum_assured']}, under three times your annual income."
    if what == "legacy_unplanned":
        return "No nominee or trust is on file for your wealth."
    return f"{trigger['name']}."


def compose(cfg: Config, ctx: dict, action: str, risk: str) -> str:
    """The message for one decision, from its context only."""
    tone = cfg.models.action.tones[ctx["segment"]]
    names = [p["name"] for p in ctx["products_to_mention"]]
    trig = ctx["trigger"]
    concern = ctx["concerns"][0]["name"] if ctx["concerns"] else None
    happening = what_is_happening(trig, concern)
    risk_part = f" {risk}" if names else ""
    lead_in = f"{happening} " if trig else ""
    if action == "quiet":
        return "All is in order: nothing in your portfolio needs you today."  # a status line, never sent
    elif action == "portfolio_update":
        body = f"{happening} We keep an eye on it and will tell you if anything changes."
    elif action == "planning_help":
        goal = ctx["goal"]["name"].lower() if ctx["goal"] else "your goals"
        body = f"Planning for {goal}? The goal planner shows how you could get there under a few scenarios."
        if names:
            body += f" One option inside the plan: {names[0]}."
    elif action == "show_products":
        why = f", given {concern.lower()}" if concern else ""
        body = f"{lead_in}Ideas that fit you{why}: {_list(names)}. Each passed our checks for your risk profile."
    elif action == "nudge_to_execute":
        if trig and trig["what"] == "execution":
            body = f"Your order ticket from {trig['facts']['ticket_date']} is still open. Pick up where you left off."
        elif trig and trig["what"] == "maturity":
            body = f"{happening} Choose what happens next: roll it over, move it or keep it as cash."
            if names:
                body += f" One idea that fits you: {names[0]}."
        else:
            body = f"{lead_in}Ready when you are: {_list(names)} is one tap away."
    elif action == "rm_handoff":
        why = f" ({concern.lower()})" if concern else ""
        return (f"RM brief, tracking ID {ctx['facts']['tracking_id']}: {_list(names)} may fit this customer{why}. "
                f"It is a complex product and no CKA is on file, so please talk it through. Stage: "
                f"{ctx['stage_name']}. Tone: {tone.tone}. Share the risk statement:{risk_part}")
    else:
        raise ValueError(f"no template for action {action!r}")
    return f"{tone.opener}{body}{risk_part}{tone.closer}"


def then_text(action: str, channel: str, ctx: dict, holdout: bool, scheduled: str | None) -> str:
    """What happens next, in a line."""
    tid = ctx["facts"]["tracking_id"]
    if holdout:
        return "Holdout: logged, not sent, so the uplift against doing nothing can be measured."
    after = {
        "quiet": "Nothing is sent; WoW keeps watching and steps in when a trigger matters.",
        "portfolio_update": "Tapping opens the holdings it is about.",
        "planning_help": "Tapping opens the goal planner with the goal filled in.",
        "show_products": f"Tapping opens the product pages; a booking carries tracking ID {tid} to the RM and the order.",
        "nudge_to_execute": f"Tapping opens the order ticket; the booking carries tracking ID {tid}.",
        "rm_handoff": f"The RM gets the brief; a booking through the RM is credited to tracking ID {tid}.",
    }[action]
    if action == "quiet":
        return after
    how = {"push": "Sent as a push", "in_app": "Shown in the app at the next visit", "rm_brief": "Sent to the RM"}[channel]
    when = f" on {scheduled}" if scheduled else ""
    return f"{how}{when}. {after}"


# ---------------------------------------------------------------------------------------------------------- checks


def products_named(text: str, shelf: Shelf, listed: list[str]) -> list[str]:
    """Shelf names in the text that are not listed (listed names are taken out first, longest first)."""
    rest = text
    for n in sorted(listed, key=len, reverse=True):
        rest = rest.replace(n, " ")
    return [n for n in shelf.names if n in rest]


def numbers_grounded(text: str, ctx: dict) -> bool:
    allowed = set()
    for v in [*ctx["facts"].values(), *(p["name"] for p in ctx["products_to_mention"])]:
        allowed.update(NUMBER.findall(str(v)))
    return all(n in allowed for n in NUMBER.findall(text))


def check_messages(cfg: Config, d: pd.DataFrame, shelf: Shelf) -> pd.DataFrame:
    """One row per decision: each check and grounded. `d` needs message, context (JSON), channel, send_at,
    delivered, holdout, opted_out, pushes_this_week, consent_data_sharing."""
    ac, po = cfg.models.action, cfg.policies
    banned = re.compile(r"\b(" + "|".join(re.escape(b) for b in ac.banned_phrases) + r")\b", re.IGNORECASE)
    ctxs = [json.loads(c) for c in d["context"]]
    msgs = d["message"].astype(str).tolist()
    listed = [[p["name"] for p in c["products_to_mention"]] for c in ctxs]
    owned = [[p["name"] for p in c.get("holdings_to_mention", [])] for c in ctxs]
    only = np.array([not products_named(m, shelf, ls + ow) for m, ls, ow in zip(msgs, listed, owned, strict=True)])
    risk = np.array([(ac.risk_statement in m) or not ls for m, ls in zip(msgs, listed, strict=True)])
    promise = np.array([banned.search(m) is None for m in msgs])
    push = (d["channel"] == "push").to_numpy()
    needs = [any(p["l2"] in po.consent_needed for p in c["products_to_mention"]) for c in ctxs]
    limits = (~push | (~in_quiet_hours(cfg, d["send_at"]) & ~d["opted_out"].to_numpy(dtype=bool)
                       & (d["pushes_this_week"].to_numpy() < po.pushes.max_per_week)))
    limits &= ~(np.array(needs) & ~d["consent_data_sharing"].to_numpy(dtype=bool))
    limits &= ~(d["holdout"].to_numpy(dtype=bool) & d["delivered"].to_numpy(dtype=bool))
    grounded = np.array([numbers_grounded(m, c) for m, c in zip(msgs, ctxs, strict=True)])
    out = pd.DataFrame({"check_only_listed_products": only, "check_risk_statement": risk,
                        "check_no_return_promises": promise, "check_quiet_hours_consent_limits": limits,
                        "grounded": grounded}, index=d.index)
    out["compliant"] = out[[f"check_{c}" for c in CHECKS]].all(axis=1)
    return out


FAULTS = ("unlisted_product", "no_risk_statement", "return_promise", "quiet_hours_push", "ungrounded_number")


def faulty_copies(cfg: Config, d: pd.DataFrame, shelf: Shelf, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Seeded copies of `n` decisions with one known fault each, to check that the checks catch it."""
    rows = []
    with_products = d[d["context"].map(lambda c: bool(json.loads(c)["products_to_mention"]))]
    pushes = d[d["channel"] == "push"]
    for fault in FAULTS:
        pool = with_products if fault in ("unlisted_product", "no_risk_statement") else (
            pushes if fault == "quiet_hours_push" else d)
        if pool.empty:
            continue
        s = pool.iloc[rng.choice(len(pool), min(n, len(pool)), replace=False)].copy()
        if fault == "unlisted_product":
            def add_other(row: pd.Series) -> str:
                ctx = json.loads(row["context"])
                listed = {p["name"] for p in ctx["products_to_mention"] + ctx.get("holdings_to_mention", [])}
                other = next(x for x in shelf.names[::-1] if x not in listed and not any(x in y for y in listed))
                return row["message"] + f" You may also like {other}."
            s["message"] = s.apply(add_other, axis=1)
        elif fault == "no_risk_statement":
            s["message"] = s["message"].str.replace(cfg.models.action.risk_statement, "", regex=False)
        elif fault == "return_promise":
            phrase = cfg.models.action.banned_phrases[rng.integers(len(cfg.models.action.banned_phrases))]
            s["message"] = s["message"] + f" This is a {phrase} way to grow your money."
        elif fault == "quiet_hours_push":
            s["send_at"] = pd.to_datetime(s["send_at"]).dt.normalize() + pd.Timedelta(hours=23)
        elif fault == "ungrounded_number":
            s["message"] = s["message"] + " Customers like you earned 7.25% last year."
        rows.append(s.assign(fault=fault))
    return pd.concat(rows, ignore_index=True) if rows else d.iloc[:0].assign(fault=pd.Series(dtype=str))
