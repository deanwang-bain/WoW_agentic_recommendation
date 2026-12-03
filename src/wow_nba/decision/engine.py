"""Decision engine shared by every policy: candidates, rules gate, selection with exploration and
local holdouts, budget, product mapping, message, and the frozen decision snapshot (`rec_id`).

Policies only differ in how they score candidates and time maturities; everything else is common,
so differences in results come from the scoring, not from plumbing.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from wow_nba.config import Config
from wow_nba.features.state import ObservableView
from wow_nba.genai.speak import Speaker
from wow_nba.mapping.products import ProductMapper
from wow_nba.needs.detect import NEED_PRIORITY, underweight_class
from wow_nba.rules import gate

# Eligible actions per need, in WoW-today preference order (first = P0 greedy, second = next best).
ELIGIBLE: dict[str, list[str]] = {
    "event_exposure": ["show_impact", "explain", "idea", "rm_handoff", "hold_for_brief"],
    "house_view_change_on_holding": ["idea", "explain", "show_impact", "rm_handoff", "hold_for_brief"],
    "maturity": ["reinvest", "idea", "rm_handoff", "hold_for_brief"],
    "idle_cash": ["idea", "rm_handoff", "hold_for_brief"],
    "allocation_drift": ["idea", "show_impact", "rm_handoff", "hold_for_brief"],
    "concentration": ["show_impact", "idea", "rm_handoff", "hold_for_brief"],
    "goal_gap": ["show_impact", "idea", "rm_handoff"],
    "held_away_gap": ["link_accounts", "rm_handoff", "hold_for_brief"],
    "conversation": ["idea", "execute", "explain", "rm_handoff"],
}
NEED_EXPOSURE_ACTIONS = {"reinvest", "show_impact", "explain"}
HOLD_ACTIONS = {"hold_for_brief"}


def in_holdout(client_ids: np.ndarray, share: float, salt: str = "global") -> np.ndarray:
    """Stable client-level holdout by hashing the id: identical across runs and policies."""
    out = np.empty(len(client_ids), dtype=bool)
    for i, cid in enumerate(client_ids):
        h = int(hashlib.sha256(f"{salt}:{cid}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        out[i] = h < share
    return out


def idea_scores(view: ObservableView) -> np.ndarray:
    """House-view universe score per client x exposure (deterministic candidate pre-filter):
    stance x conviction, a nudge for matching the risk profile, ineligible below -50."""
    rp = view.risk_profile[:, None]
    risk = view.exposure_risk[None, :]
    s = (view.stance * view.conviction)[None, :] + 0.3 * (risk == rp) + 0.1 * (risk == rp - 1)
    s = s + np.zeros((view.n, 1))
    s = np.where(risk > rp, -100.0, s)
    bad = np.isin(view.exposure_class, ["cash", "fx"])
    s[:, bad] = -100.0
    return s


def build_candidates(opps: pd.DataFrame, view: ObservableView, cfg: Config,
                     scores: np.ndarray | None = None) -> pd.DataFrame:
    """Long table of (opp, action, exposure) candidates for each opportunity (vectorised).

    Exposure candidates per opportunity: the need's own exposure first (event, maturity,
    conversation topic, house-view upgrade), then the top house-view-universe exposures, up to
    `ranker.candidates_per_client`.
    """
    if scores is None:
        scores = idea_scores(view)
    k = cfg.policies.ranker.candidates_per_client
    cash_j = view.exposure_ids.index("cash_sgd")
    n_o = len(opps)
    c = opps["client_idx"].to_numpy(int)
    need = opps["need"].to_numpy(str)
    ne = opps["need_exposure"].to_numpy(int)
    delta = opps["hv_delta"].to_numpy(int)
    S = scores[c].copy()
    rows = np.arange(n_o)
    has_ne = ne >= 0
    excl = has_ne & ((need == "concentration") | ((need == "house_view_change_on_holding") & (delta < 0)))
    S[rows[excl], ne[excl]] = -100.0
    drift_rows = np.flatnonzero(need == "allocation_drift")
    if len(drift_rows):
        under = underweight_class(view, cfg)
        ec = view.exposure_class
        for r in drift_rows:
            m = ec == under[c[r]]
            if (S[r, m] > -50).any():
                S[r, ~m] -= 50.0
    lead = has_ne & (np.isin(need, ["event_exposure", "maturity", "conversation"])
                     | ((need == "house_view_change_on_holding") & (delta > 0)))
    S[rows[lead], ne[lead]] = 1000.0
    order = np.argsort(-S, axis=1, kind="stable")[:, :k]
    valid = np.take_along_axis(S, order, axis=1) > -50
    parts_o, parts_a, parts_e, parts_r = [], [], [], []
    for nd, actions in ELIGIBLE.items():
        R = np.flatnonzero(need == nd)
        if len(R) == 0:
            continue
        for a in actions:
            if a == "link_accounts":
                o, e, r = R, np.full(len(R), cash_j), np.zeros(len(R), int)
            elif a in NEED_EXPOSURE_ACTIONS and nd in ("event_exposure", "house_view_change_on_holding",
                                                        "maturity", "concentration"):
                o, e, r = R, ne[R], np.zeros(len(R), int)
            elif a in NEED_EXPOSURE_ACTIONS and nd == "conversation":
                Rn = R[has_ne[R]]
                o, e, r = Rn, ne[Rn], np.zeros(len(Rn), int)
            elif a == "reinvest":
                continue
            else:
                v = valid[R]
                o = np.repeat(R, v.sum(axis=1))
                e = order[R][v]
                r = np.tile(np.arange(k), (len(R), 1))[v]
            parts_o.append(o)
            parts_a.append(np.full(len(o), a, dtype=object))
            parts_e.append(e)
            parts_r.append(r)
    if not parts_o:
        return pd.DataFrame(columns=["opp", "action", "exposure_idx", "exp_rank"])
    out = pd.DataFrame({"opp": np.concatenate(parts_o), "action": np.concatenate(parts_a),
                        "exposure_idx": np.concatenate(parts_e).astype(int),
                        "exp_rank": np.concatenate(parts_r).astype(int)})
    keep = out["exposure_idx"] >= 0
    return out[keep].sort_values(["opp"], kind="stable").reset_index(drop=True)


def select(
    cands: pd.DataFrame, score: np.ndarray, n_opps: int, eps: float, local: float,
    rng: np.random.Generator, preference: bool = False, propensity_draws: int = 0,
) -> pd.DataFrame:
    """Pick one candidate per opportunity: greedy, epsilon exploration, local holdout.

    Vectorised. Returns one row per opportunity with an allowed candidate and the exact logged
    propensity of the chosen candidate. With `preference`, the next best alternative is the best
    candidate of a different action family (P0 logic); otherwise the second-highest score.
    """
    score = np.asarray(score, dtype=float)
    ok = np.isfinite(score)
    if not ok.any():
        return pd.DataFrame()
    opp = cands["opp"].to_numpy(int)[ok]
    act = cands["action"].to_numpy(str)[ok]
    exp = cands["exposure_idx"].to_numpy(int)[ok]
    sc = score[ok]
    cand_idx = np.flatnonzero(ok)
    o = np.lexsort((-sc, opp))
    opp, act, exp, sc, cand_idx = opp[o], act[o], exp[o], sc[o], cand_idx[o]
    starts = np.flatnonzero(np.r_[True, opp[1:] != opp[:-1]])
    counts = np.diff(np.r_[starts, len(opp)])
    group = np.repeat(np.arange(len(starts)), counts)
    greedy = starts
    if preference:
        diff = act != act[greedy][group]
        pos = np.where(diff, np.arange(len(opp)), len(opp))
        first_diff = np.minimum.reduceat(pos, starts)
        alt = np.where(first_diff < len(opp), first_diff, np.where(counts > 1, starts + 1, starts))
    else:
        alt = np.where(counts > 1, starts + 1, starts)
    p = eps / counts[group]
    same = alt == greedy
    np.add.at(p, greedy, (1 - eps) * (1 - local) + np.where(same, (1 - eps) * local, 0.0))
    np.add.at(p, alt[~same], (1 - eps) * local)
    g = len(starts)
    u1 = rng.random(g)
    u_pick = rng.random(g)
    u2 = rng.random(g)
    explore = u1 < eps
    pick_explore = starts + np.minimum((u_pick * counts).astype(int), counts - 1)
    local_pick = ~explore & (u2 < local) & ~same
    pick = np.where(explore, pick_explore, np.where(local_pick, alt, greedy))
    out = pd.DataFrame({
        "opp": opp[pick], "cand": cand_idx[pick], "action": act[pick], "exposure_idx": exp[pick],
        "propensity": p[pick], "explored": explore,
        "holdout_flag": np.where(local_pick, "local", "none"), "best_score": sc[greedy],
        "_start": starts, "_count": counts,
    })
    out.attrs["sorted"] = (act, exp, sc)
    return out


def family_propensities(chosen: pd.DataFrame, sorted_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
                         eps: float, local: float, preference: bool) -> list[dict[str, float]]:
    """Probability that the epsilon-greedy selection lands on each action family, per decision.

    Logged so off-policy evaluation can work at the action-family level (with the exposure as
    logged), where the target policy's choice can be computed from the decision row alone.
    """
    act = sorted_arrays[0]
    out = []
    for s0, n in zip(chosen["_start"].to_numpy(int), chosen["_count"].to_numpy(int), strict=True):
        a = act[s0:s0 + n]
        fams, cnt = np.unique(a, return_counts=True)
        g = a[0]
        second = a[1] if n > 1 else g
        alt = next((x for x in a if x != g), g) if preference else second
        p = {str(f): eps * c / n for f, c in zip(fams, cnt, strict=True)}
        p[str(g)] += (1 - eps) * (1 - local)
        p[str(alt)] += (1 - eps) * local
        out.append({k: round(v, 6) for k, v in p.items()})
    return out


def scores_json(chosen: pd.DataFrame, sorted_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
                top: int = 5) -> list[str]:
    """Top candidates and their scores per chosen decision (for the frozen snapshot)."""
    act, exp, sc = sorted_arrays
    out = []
    for s0, n in zip(chosen["_start"].to_numpy(int), chosen["_count"].to_numpy(int), strict=True):
        sl = slice(s0, s0 + min(n, top))
        out.append(json.dumps({f"{a}|{int(e)}": round(float(v), 5)
                               for a, e, v in zip(act[sl], exp[sl], sc[sl], strict=True)}))
    return out


class RecordBuilder:
    """Freezes decision snapshots into rows of the `decisions` contract."""

    def __init__(self, cfg: Config, prefix: str, policy_name: str, wrappers: list[str]) -> None:
        self.cfg = cfg
        self.prefix = prefix
        self.policy = policy_name
        self.wrappers = wrappers
        self.seq = 0
        self.speaker = Speaker(cfg)
        from wow_nba.genai.understand import EXPOSURE_WORDS

        self.labels = {e: w[0] for e, w in EXPOSURE_WORDS.items()}

    def build(
        self, chosen: pd.DataFrame, view: ObservableView, mode: str, mapper: ProductMapper,
        rule_rows: pd.DataFrame, quality_rules: set[str], hour: float | np.ndarray = 9.0,
        segment_pred: np.ndarray | None = None, moment_pred: np.ndarray | None = None,
        wrapper_probs=None,  # noqa: ANN001
    ) -> pd.DataFrame:
        if chosen.empty:
            return pd.DataFrame()
        ids = view.exposure_ids
        cid = view.clients["client_id"].to_numpy(str)
        cash_share = np.divide(view.cash_sgd, view.aum, out=np.zeros(view.n), where=view.aum > 0)
        rows = []
        hours = np.broadcast_to(np.asarray(hour, dtype=float), len(chosen))
        for i, r in enumerate(chosen.itertuples(index=False)):
            c, j = int(r.client_idx), int(r.exposure_idx)
            self.seq += 1
            rec_id = f"{self.prefix}{view.day:03d}-{self.seq:07d}"
            wp = wrapper_probs(c, j) if wrapper_probs is not None else None
            wrapper, shown, route = (None, [], "")
            if r.action not in ("link_accounts", "show_impact", "explain"):
                wrapper, shown, route = mapper.map(c, j, wp)
            rules_json = gate.outcomes_json(rule_rows.loc[r.cand], quality_rules, route)
            seg = None if segment_pred is None else str(segment_pred[c])
            lead = float(r.lead_days) if np.isfinite(r.lead_days) else None
            msg = self.speaker.say(r.action, self.labels.get(ids[j], ids[j]), r.need,
                                   int(view.stance[j]), seg, lead,
                                   "push" if mode == "event" else "text", shown)
            ctx = {
                "need_magnitude": round(float(r.magnitude), 5), "need_exposure": int(r.need_exposure),
                "stance": int(view.stance[j]), "conviction": int(view.conviction[j]),
                "w_exposure": round(float(view.weights[c, j]), 5), "aum": round(float(view.aum[c]), 2),
                "cash_share": round(float(cash_share[c]), 5), "pushes_7d": int(view.pushes_7d[c]),
                "dd10": round(float(view.dd10[c]), 5), "hv_delta": int(r.hv_delta),
                "lead_prob": round(float(getattr(r, "lead_prob", 1.0)), 5),
            }
            fam = getattr(r, "fam_p", None)
            if isinstance(fam, dict):
                ctx["fam_p"] = fam
            ctx_json = json.dumps(ctx, sort_keys=True)
            ts = view.ts.normalize() + pd.Timedelta(hours=float(hours[i]))
            snap = hashlib.sha256(
                f"{rec_id}|{ctx_json}|{r.scores}|{rules_json}|{msg}".encode()
            ).hexdigest()[:16]
            rows.append({
                "rec_id": rec_id, "client_id": cid[c], "ts": ts, "mode": mode,
                "moment_pred": None if moment_pred is None else moment_pred[i],
                "need": r.need, "action": r.action, "exposure_id": ids[j], "wrapper": wrapper,
                "products_shown": ",".join(shown), "scores": r.scores,
                "logging_propensity": float(r.propensity), "policy": self.policy,
                "holdout_flag": r.holdout_flag, "rule_outcomes": rules_json, "message": msg,
                "snapshot_hash": snap, "delivered": bool(r.delivered), "explored": bool(r.explored),
                "segment_pred": seg, "session_id": getattr(r, "session_id", None), "lead_days": lead,
                "context": ctx_json,
            })
        return pd.DataFrame(rows)


def run_event_mode(
    policy, opps: pd.DataFrame, view: ObservableView, cfg: Config, rng: np.random.Generator,  # noqa: ANN001
    budget: int, builder: RecordBuilder, global_holdout: np.ndarray,
) -> pd.DataFrame:
    """Event trigger mode: from today's needs to logged decisions (delivered or held out)."""
    if opps.empty:
        return pd.DataFrame()
    opps = opps.reset_index(drop=True)
    act_now, lead_prob = policy.maturity_timing(opps, view, rng)
    opps = opps.assign(lead_prob=lead_prob)[act_now].reset_index(drop=True)
    if opps.empty:
        return pd.DataFrame()
    cands = build_candidates(opps, view, cfg)
    if cands.empty:
        return pd.DataFrame()
    cands["client_idx"] = opps["client_idx"].to_numpy()[cands["opp"].to_numpy()]
    rules = gate.evaluate(cands, view, cfg, policy.quality_rules, anxiety=policy.anxiety(view))
    score = policy.score(cands, opps, view)
    score = np.where(rules["allowed"].to_numpy(), score, -np.inf)
    chosen = select(cands, score, len(opps), policy.epsilon, cfg.policies.holdouts.local, rng,
                    preference=policy.preference)
    if chosen.empty:
        return pd.DataFrame()
    _policy_propensity(policy, cands, score, chosen, cfg)
    sorted_arrays = chosen.attrs["sorted"]
    o = opps.iloc[chosen["opp"].to_numpy()].reset_index(drop=True)
    chosen = pd.concat([chosen.reset_index(drop=True), o.drop(columns=["key"])], axis=1)
    chosen = chosen[chosen["best_score"] >= policy.min_score].reset_index(drop=True)
    pri = policy.priority(chosen)
    chosen = chosen.iloc[np.argsort(-pri, kind="stable")[:budget]].reset_index(drop=True)
    chosen["scores"] = scores_json(chosen, sorted_arrays)
    _family_column(policy, chosen, sorted_arrays, cfg)
    gh = global_holdout[chosen["client_idx"].to_numpy(int)]
    chosen["holdout_flag"] = np.where(gh, "global", chosen["holdout_flag"])
    chosen["delivered"] = ~gh
    chosen["session_id"] = None
    mapper = ProductMapper(view, builder.wrappers)
    policy.prepare(chosen)
    return builder.build(chosen, view, "event", mapper, rules, policy.quality_rules,
                         segment_pred=policy.segments(view), wrapper_probs=policy.wrapper_probs)


def _policy_propensity(policy, cands: pd.DataFrame, score: np.ndarray, chosen: pd.DataFrame,  # noqa: ANN001
                       cfg: Config) -> None:
    """Policies whose randomness is not epsilon-greedy (Thompson sampling) supply their own
    probability of the logged choice; it replaces the epsilon-greedy one in place."""
    fn = getattr(policy, "logged_propensity", None)
    if fn is None:
        return
    p = fn(cands, np.isfinite(score), chosen, cfg.policies.holdouts.local)
    if p is not None:
        chosen["propensity"] = p


def _family_column(policy, chosen: pd.DataFrame, sorted_arrays: tuple, cfg: Config) -> None:  # noqa: ANN001
    if getattr(policy, "logged_propensity", None) is not None or chosen.empty:
        return
    chosen["fam_p"] = family_propensities(chosen, sorted_arrays, policy.epsilon, cfg.policies.holdouts.local,
                                          policy.preference)


def p0_priority(chosen: pd.DataFrame) -> np.ndarray:
    return chosen["need"].map(NEED_PRIORITY).to_numpy(float) + np.minimum(chosen["magnitude"].to_numpy(float), 1.0)


def run_conversation_mode(
    policy, sess: pd.DataFrame, texts: list[list[str]], view: ObservableView, cfg: Config,  # noqa: ANN001
    rng: np.random.Generator, builder: RecordBuilder, global_holdout: np.ndarray,
) -> pd.DataFrame:
    """Conversation mode: per session, decide whether to recommend (moment), then what."""
    if sess.empty:
        return pd.DataFrame()
    recommend, explored_m, moment = policy.conversation(sess, texts, view, rng)
    keep = np.flatnonzero(recommend)
    if len(keep) == 0:
        return pd.DataFrame()
    s = sess.iloc[keep].reset_index(drop=True)
    opps = pd.DataFrame({
        "client_idx": s["client_idx"].to_numpy(int), "need": "conversation",
        "need_exposure": s["topic_exposure"].to_numpy(int), "magnitude": 0.0, "lead_days": np.nan,
        "key": "", "hv_delta": 0, "lead_prob": 1.0,
    })
    cands = build_candidates(opps, view, cfg)
    if cands.empty:
        return pd.DataFrame()
    cands["client_idx"] = opps["client_idx"].to_numpy()[cands["opp"].to_numpy()]
    rules = gate.evaluate(cands, view, cfg, policy.quality_rules, anxiety=policy.anxiety(view),
                          push_mode=False)
    score = policy.score(cands, opps, view)
    score = np.where(rules["allowed"].to_numpy(), score, -np.inf)
    chosen = select(cands, score, len(opps), policy.epsilon, cfg.policies.holdouts.local, rng,
                    preference=policy.preference)
    if chosen.empty:
        return pd.DataFrame()
    _policy_propensity(policy, cands, score, chosen, cfg)
    chosen["scores"] = scores_json(chosen, chosen.attrs["sorted"])
    _family_column(policy, chosen, chosen.attrs["sorted"], cfg)
    oi = chosen["opp"].to_numpy()
    o = opps.iloc[oi].reset_index(drop=True)
    chosen = pd.concat([chosen.reset_index(drop=True), o.drop(columns=["key"])], axis=1)
    chosen = chosen[chosen["best_score"] >= policy.min_score_conversation]
    oi = chosen["opp"].to_numpy()
    chosen = chosen.reset_index(drop=True)
    chosen["explored"] = chosen["explored"].to_numpy() | explored_m[keep][oi]
    gh = global_holdout[chosen["client_idx"].to_numpy(int)]
    chosen["holdout_flag"] = np.where(gh, "global", chosen["holdout_flag"])
    chosen["delivered"] = ~gh
    chosen["session_id"] = s["session_id"].to_numpy()[oi]
    hours = s["hour"].to_numpy(float)[oi]
    mom = None if moment is None else np.asarray(moment)[keep][oi]
    mapper = ProductMapper(view, builder.wrappers)
    policy.prepare(chosen)
    return builder.build(chosen, view, "conversation", mapper, rules, policy.quality_rules,
                         hour=hours, segment_pred=policy.segments(view), moment_pred=mom,
                         wrapper_probs=policy.wrapper_probs)
