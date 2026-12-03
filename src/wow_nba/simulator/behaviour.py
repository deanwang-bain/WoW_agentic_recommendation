"""The planted response model: how a client truly responds to each action (truth only).

Every planted effect P1-P10 from `world.yaml` is implemented here and tagged, so the truth check
can say which effect produced each true CATE. Models never import this module.
"""

from __future__ import annotations

import numpy as np

from wow_nba.config import SEGMENTS, STAGES, Config

AD, VA, BD, PR = (SEGMENTS.index(s) for s in ("AD", "VA", "BD", "PR"))
PUSH_ACTIONS = {"explain", "show_impact", "idea", "reinvest", "link_accounts", "execute"}
RM_ACTIONS = {"rm_handoff", "hold_for_brief"}
IDEA_LIKE = {"idea", "execute", "reinvest"}


def p4_lead_uplift(lead: np.ndarray, eff: dict) -> np.ndarray:
    """P4: maturity reminder value by lead time; peak 25-35 days before, little under 7."""
    hi = float(eff["push_25_35d_uplift"])
    lo = float(eff["push_under_7d_uplift"])
    lead = np.nan_to_num(lead, nan=0.0)
    out = np.where(lead < 7, lo, 0.0)
    ramp = (lead >= 7) & (lead < 25)
    out = np.where(ramp, lo + (hi - lo) * (lead - 7) / 18.0, out)
    out = np.where((lead >= 25) & (lead <= 35), hi, out)
    out = np.where(lead > 35, hi * np.maximum(0.4, 1 - (lead - 35) / 20.0), out)
    return out


def true_tau(cfg: Config, ctx: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    """Target incremental exposure-hit probability for each (client, context, action).

    Returns (tau, fatigue_decay, tags). Positive tau is realised as extra induced trades,
    negative tau as suppressed organic trades, so the realised effect matches the truth table.
    """
    pe = cfg.world.planted_effects
    b = cfg.world.behaviour
    seg, action, need, mode = ctx["seg"], ctx["action"], ctx["need"], ctx["mode"]
    n = len(seg)
    tags: list[list[str]] = [[] for _ in range(n)]
    tau = np.array([b.generic_uplift[a] for a in action], dtype=float)

    def tag(mask: np.ndarray, name: str) -> None:
        for i in np.flatnonzero(mask):
            tags[i].append(name)

    is_conv = mode == "conversation"
    maturity = need == "maturity"
    hv_change = need == "house_view_change_on_holding"
    a = {k: action == k for k in ("idea", "explain", "show_impact", "reinvest", "rm_handoff",
                                   "hold_for_brief", "link_accounts", "execute")}

    # P1 sure things: Directors act regardless; contact adds nothing.
    p1 = (seg == AD) & ~a["link_accounts"]
    tau[p1] = float(pe["P1_sure_things"]["idea_uplift"])
    tag(p1, "P1")

    # P2 persuadable validators: explaining a house-view change (with the counter-view) works.
    e2 = pe["P2_persuadable_validators"]
    va = seg == VA
    m = va & hv_change & a["explain"]
    tau[m] = float(e2["uplift"])
    tag(m, "P2")
    m = va & a["idea"] & ~maturity
    tau[m] = float(e2["idea_without_explain_uplift"])
    tag(m, "P2")

    # P3 delegators act through the RM: app ideas do little, an RM handoff a lot.
    e3 = pe["P3_delegators_via_rm"]
    bd = seg == BD
    m = bd & (a["idea"] | a["explain"] | a["show_impact"] | a["execute"] | a["reinvest"])
    tau[m] = float(e3["idea_uplift"])
    tag(m, "P3")
    m = bd & a["rm_handoff"]
    tau[m] = float(e3["rm_handoff_uplift"])
    tag(m, "P3")
    m = bd & a["hold_for_brief"]
    tau[m] = 0.5 * float(e3["rm_handoff_uplift"])
    tag(m, "P3")

    # P4 maturity timing for preservers.
    e4 = pe["P4_maturity_timing"]
    lead_u = p4_lead_uplift(ctx["lead"], e4)
    pr_mat = (seg == PR) & maturity
    for act, scale in (("reinvest", 1.0), ("rm_handoff", 1.0), ("idea", 0.5), ("hold_for_brief", 0.3)):
        m = pr_mat & a[act]
        tau[m] = scale * lead_u[m]
        tag(m, "P4")
    m = maturity & ~(seg == PR) & ~(seg == AD) & a["reinvest"] & ~bd
    tau[m] = np.where(np.nan_to_num(ctx["lead"][m]) >= 7, b.generic_uplift["reinvest"], 0.02)

    # Conversation: value depends on the true moment (stage), not just the exposure.
    if is_conv.any():
        stage_u = np.array([b.conversation_uplift_by_stage.get(s, 0.0) if s else 0.0 for s in ctx["stage"]])
        seg_mult = np.array([0.0, 1.0, 0.3, 0.8])[seg]
        m = is_conv & (a["idea"] | a["execute"])
        tau[m] = stage_u[m] * seg_mult[m]
        m = is_conv & a["explain"]
        tau[m] = 0.5 * stage_u[m] * seg_mult[m] + np.where(seg[m] == VA, 0.02, 0.0)
        m = is_conv & a["rm_handoff"]
        late = np.isin(ctx["stage"], STAGES[3:])
        tau[m] = np.where(seg[m] == BD, np.where(late[m], 0.15, 0.05), 0.5 * stage_u[m] * seg_mult[m])
        tag(is_conv, "moment")

    # P9 house-view tilt (not for sure things).
    e9 = pe["P9_house_view_tilt"]
    m = (seg != AD) & (a["idea"] | a["reinvest"] | a["execute"] | a["explain"])
    tilt = np.where(ctx["stance"] > 0, float(e9["overweight"]), np.where(ctx["stance"] < 0, float(e9["underweight"]), 0.0))
    tau[m] += tilt[m]
    tag(m & (ctx["stance"] != 0), "P9")

    # P5 anxiety: ideas backfire; explanation or a human helps.
    e5 = pe["P5_anxiety_backfire"]
    anx = ctx["anxious"] & (seg != AD)
    m = anx & (a["idea"] | a["execute"] | a["reinvest"])
    tau[m] = np.minimum(tau[m], 0.0) * 1.0 + np.maximum(tau[m], 0.0) * 0.3
    tag(m, "P5")
    m = anx & (a["explain"] | a["rm_handoff"])
    tau[m] += float(e5["explain_or_rm_uplift"])
    tag(m, "P5")

    # P6 split wallet: account-linking invites work where wealth sits elsewhere and consent exists.
    e6 = pe["P6_split_wallet"]
    m = a["link_accounts"]
    tau[m] = float(e6["uplift_per_held_away_share"]) * ctx["held_away"][m] * ctx["consent"][m]
    tag(m, "P6")

    # P8 fatigue: beyond the free pushes per week, response decays.
    e8 = pe["P8_fatigue"]
    extra = np.maximum(0, ctx["pushes_week"] - int(e8["free_pushes_per_week"])) * ctx["is_push"]
    decay = (1.0 - float(e8["response_decay_per_extra_push"])) ** extra
    tau = np.where(tau > 0, tau * decay, tau)
    tag(extra > 0, "P8")
    return np.clip(tau, -0.5, 0.9), decay, tags


def engagement(cfg: Config, ctx: dict[str, np.ndarray], decay: np.ndarray) -> np.ndarray:
    """P(engaged): push opened / RM call taken / follow-up asked in conversation."""
    b = cfg.world.behaviour
    e5 = cfg.world.planted_effects["P5_anxiety_backfire"]
    p = b.push_open_base * (0.3 + ctx["digital"])
    idea_like = np.isin(ctx["action"], list(IDEA_LIKE))
    p = p + np.where(ctx["anxious"] & idea_like, float(e5["idea_engagement_uplift"]), 0.0)
    p = np.where(np.isin(ctx["action"], list(RM_ACTIONS)) | (ctx["mode"] == "rm"), 0.7, p)
    p = np.where(ctx["mode"] == "conversation", 0.6, p)
    p = p * np.where(ctx["is_push"], decay, 1.0)
    return np.clip(p, 0.02, 0.95)


def side_effects(cfg: Config, ctx: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(P(early redemption of an induced buy), P(complaint), P(opt-out)) per decision."""
    b = cfg.world.behaviour
    e5 = cfg.world.planted_effects["P5_anxiety_backfire"]
    e8 = cfg.world.planted_effects["P8_fatigue"]
    idea_like = np.isin(ctx["action"], list(IDEA_LIKE))
    anx_idea = ctx["anxious"] & idea_like
    early = b.early_redemption_base + np.where(anx_idea, float(e5["early_redemption_uplift"]), 0.0)
    complaint = b.complaint_base + np.where(anx_idea, float(e5["complaint_uplift"]), 0.0)
    extra = np.maximum(0, ctx["pushes_week"] - int(e8["free_pushes_per_week"])) * ctx["is_push"]
    opt = np.where(ctx["is_push"], b.opt_out_base + float(e8["opt_out_per_extra_push"]) * extra, 0.0)
    return early, complaint, opt


def wrapper_utility(cfg: Config, yield_taste: np.ndarray, self_direction: np.ndarray,
                    wrappers: list[str]) -> np.ndarray:
    """P7: latent wrapper taste. Yield-seekers like notes and DCIs; others funds, ETFs, bonds."""
    e7 = cfg.world.planted_effects["P7_wrapper_taste"]
    ys = set(e7["yield_wrappers"])
    base = {"deposit": 0.0, "bond": 0.3, "unit_trust": 0.5, "etf": 0.2, "listed_stock": 0.0,
            "structured_note": 0.0, "dci": 0.0, "metal_account": 0.0}
    u = np.zeros((len(yield_taste), len(wrappers)))
    for j, w in enumerate(wrappers):
        if w in ys:
            u[:, j] = 6.0 * (yield_taste - 0.4)
        else:
            u[:, j] = base.get(w, 0.0)
            if w in ("etf", "listed_stock"):
                u[:, j] += 1.5 * self_direction - 0.5
            if w == "unit_trust":
                u[:, j] += 0.8 * (1 - self_direction)
    return u
