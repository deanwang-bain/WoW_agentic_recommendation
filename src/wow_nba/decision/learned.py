"""Learned policies P1-P3. Each one scores candidates with trained models (no hand-set scores).

- P1 propensity: WoW-today action logic, but exposures and push targeting ranked by P(hit).
  This is the classic propensity NBA, and the planted P1 trap: it chases clients who would have
  bought anyway.
- P2 uplift + rules: expected incremental value = uplift x value x house-view fit, pushed only
  above the push cost. Quality rules on, segment materiality, moment-gated conversation, maturity
  timing chosen by uplift, held-away band from the share-of-wallet model.
- P3 bandit: P2's scaffolding, with the uplift coming from linear Thompson sampling that keeps
  learning from closed outcome windows during the forward run.

All three read only observable tables: the history log on disk plus the forward run's own buffers
(`view.recent`). The overnight batch (`refresh`) recomputes client features weekly.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from wow_nba import contracts
from wow_nba.config import STAGES, Config
from wow_nba.decision.engine import ELIGIBLE
from wow_nba.decision.policies import ACTION_ORDER, Policy
from wow_nba.evaluation.hit_ladder import complete_window, compute_outcomes
from wow_nba.features.client import client_features
from wow_nba.features.context import candidate_features
from wow_nba.features.session import session_features
from wow_nba.features.state import ObservableView
from wow_nba.genai.understand import Understander
from wow_nba.models import registry
from wow_nba.models.bandit import LinearTS, bandit_vector
from wow_nba.models.train import sow_features, wrapper_availability, wrapper_features
from wow_nba.needs.detect import heuristic_held_away_band
from wow_nba.rules import gate

ALL_ACTIONS = sorted({a for acts in ELIGIBLE.values() for a in acts})
QUALITY_RULES = {"concentration", "cooling_off", "fatigue"}


class LearnedPolicy(Policy):
    """Shared plumbing: weekly features, segments, share-of-wallet, anxiety, wrapper probabilities."""

    uses_segments = True

    def __init__(self, cfg: Config) -> None:
        super().__init__(cfg)
        self.start = pd.Timestamp(cfg.world.calendar.start)
        st = {t: contracts.read(t) for t in ("clients", "exposures", "products", "product_exposures")}
        self.st = st
        self.wrappers = list(cfg.exposures.wrappers)
        self.avail = wrapper_availability(st, cfg)
        live_margin = st["products"].groupby("wrapper")["margin_bps"].mean() / 1e4
        self.margin = live_margin.reindex(self.wrappers).fillna(live_margin.mean()).to_numpy(float)
        self.ticket = cfg.policies.value.expected_ticket_sgd
        self.metrics = json.loads((registry.model_dir() / "metrics.json").read_text())
        self.m_intent = registry.load("intent")
        # GenAI behind its interface: the classifier is the fallback, Claude only when enabled.
        self.understander = Understander(cfg, classifier=self.m_intent)
        self.m_seg = registry.load("segmentation")
        self.m_moment = registry.load("moment")
        self.m_prop = registry.load("propensity")
        self.m_wrap = registry.load("wrapper")
        self.m_sow = registry.load("sow")
        self.uplift = registry.load(f"uplift_{self.metrics.get('uplift_choice', 'T')}")
        h_end = contracts.read("transactions", columns=["ts"])["ts"].max()
        keep_from = h_end - pd.Timedelta(days=366)
        self.h = {
            "transactions": self._since(contracts.read("transactions"), "ts", keep_from),
            "sessions": self._since(contracts.read("sessions"), "start", keep_from),
            "decisions": self._since(contracts.read(
                "decisions", columns=["rec_id", "client_id", "ts", "delivered", "mode"]), "ts", keep_from),
        }
        last = contracts.read("holdings", columns=["date"])["date"].max()
        self.h["holdings"] = contracts.read("holdings", filters=[("date", "==", last)]).reset_index(drop=True)
        up = pd.read_parquet(registry.features_dir() / "utter_pred.parquet")
        self.utter_pred = [up[up["session_id"].isin(set(self.h["sessions"]["session_id"]))]]
        se = self.h["sessions"]
        last7 = se[se["start"] >= h_end - pd.Timedelta(days=7)]
        m = self.utter_pred[0].merge(last7[["session_id", "client_id", "start"]], on="session_id")
        self.neg_log = m.groupby("session_id").agg(client_id=("client_id", "first"), start=("start", "first"),
                                                   p_neg=("p_neg", "mean")).reset_index()
        self.client_now: pd.DataFrame | None = None
        self.seg_lab: np.ndarray | None = None
        self.sow_band: np.ndarray | None = None
        self.W: np.ndarray | None = None  # clients x exposures x wrappers
        self._anx_day = -1
        self._anx: np.ndarray | None = None
        self._conv_moment: np.ndarray | None = None

    @staticmethod
    def _since(df: pd.DataFrame, col: str, ts: pd.Timestamp) -> pd.DataFrame:
        return df[df[col] >= ts].reset_index(drop=True)

    # --- overnight batch ----------------------------------------------------------------
    def _table(self, view: ObservableView, name: str) -> pd.DataFrame:
        new = view.recent(name, 0)
        if name == "holdings":
            if len(new):
                return new[new["date"] == new["date"].max()]
            return self.h["holdings"]
        base = self.h[name]
        if len(new) == 0:
            return base
        new = new[[c for c in base.columns if c in new.columns]]
        return pd.concat([base, new], ignore_index=True)

    def refresh(self, view: ObservableView) -> None:
        tx, se = self._table(view, "transactions"), self._table(view, "sessions")
        dec = self._table(view, "decisions")
        hd = self._table(view, "holdings")
        up = pd.concat(self.utter_pred, ignore_index=True)
        f = client_features(self.st["clients"], view.ts, tx, se, dec, up, hd, self.st["products"],
                            self.st["exposures"], self.st["product_exposures"])
        lab, conf = self.m_seg.predict(f)
        f["segment_pred"], f["seg_conf"] = lab, conf
        self.client_now = f
        ids = view.clients["client_id"].to_numpy(str)
        self.seg_lab = f.loc[ids, "segment_pred"].to_numpy()
        self.sow_band = self.m_sow.predict(sow_features(f.loc[ids], self.st["clients"]))
        # Wrapper probabilities per client x exposure, filled lazily for the pairs that get scored.
        self.W = np.full((view.n, len(view.exposure_ids), len(self.wrappers)), np.nan)
        self._ids = ids
        self._eids = np.array(view.exposure_ids)

    def _ensure_W(self, c: np.ndarray, e: np.ndarray) -> None:
        if self.W is None:
            return
        miss = np.isnan(self.W[c, e, 0])
        if not miss.any():
            return
        pairs = np.unique(np.stack([c[miss], e[miss]], axis=1), axis=0)
        cid, eid = self._ids[pairs[:, 0]], self._eids[pairs[:, 1]]
        WX = wrapper_features(cid, eid, self.start, None, self.st, self.start,  # type: ignore[arg-type]
                              client_now=self.client_now)
        self.W[pairs[:, 0], pairs[:, 1]] = self.m_wrap.predict_proba(WX, self.avail[eid])

    # --- hooks -------------------------------------------------------------------------
    def segments(self, view: ObservableView) -> np.ndarray | None:
        return self.seg_lab

    def prepare(self, chosen: pd.DataFrame) -> None:
        if len(chosen):
            self._ensure_W(chosen["client_idx"].to_numpy(int), chosen["exposure_idx"].to_numpy(int))

    def wrapper_probs(self, client_idx: int, exposure_idx: int) -> np.ndarray | None:
        if self.W is None:
            return None
        self._ensure_W(np.array([client_idx]), np.array([exposure_idx]))
        return self.W[client_idx, exposure_idx]

    def anxiety(self, view: ObservableView) -> np.ndarray | None:
        if self._anx_day != view.day:
            nl = self.neg_log[self.neg_log["start"] >= view.ts - pd.Timedelta(days=7)]
            self.neg_log = nl
            neg = nl.groupby("client_id")["p_neg"].mean().reindex(view.clients["client_id"]).fillna(0.0)
            self._anx = gate.anxiety_score(view, neg.to_numpy())
            self._anx_day = view.day
        return self._anx

    def value(self, client_idx: np.ndarray, exposure_idx: np.ndarray, view: ObservableView) -> np.ndarray:
        """Expected value of a hit: expected ticket for the tier x margin of the likely wrapper."""
        tier = view.clients["tier"].to_numpy(str)[client_idx]
        ticket = np.array([self.ticket[t] for t in tier], dtype=float)
        if self.W is None:
            return ticket * float(self.margin.mean())
        self._ensure_W(client_idx, exposure_idx)
        return ticket * (self.W[client_idx, exposure_idx] @ self.margin)

    def features(self, cands: pd.DataFrame, opps: pd.DataFrame, view: ObservableView) -> pd.DataFrame:
        o = cands["opp"].to_numpy(int)
        need = opps["need"].to_numpy(str)[o]
        mom = np.full(len(cands), "none", dtype=object)
        if self._conv_moment is not None and (need == "conversation").any():
            mom = np.where(need == "conversation", self._conv_moment[o], "none")
        c = pd.DataFrame({
            "client_idx": cands["client_idx"].to_numpy(int), "exposure_idx": cands["exposure_idx"].to_numpy(int),
            "need": need, "mode": np.where(need == "conversation", "conversation", "event"),
            "need_magnitude": opps["magnitude"].to_numpy(float)[o], "hv_delta": opps["hv_delta"].to_numpy(float)[o],
            "lead_days": opps["lead_days"].to_numpy(float)[o], "moment_pred": mom,
        })
        return candidate_features(c, view, self.client_now)

    def lead_grid(self, opps: pd.DataFrame, view: ObservableView, options: list[int]
                  ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """Features of each maturing lot evaluated at every lead time still available.

        Returns (X, lot index per row, lead per row, valid mask); invalid rows are leads already
        passed, except that a lot with no option left keeps its current lead.
        """
        n, k = len(opps), len(options)
        lead_now = opps["lead_days"].to_numpy(float)
        grid = np.tile(np.array(options, dtype=float), n)
        lot = np.repeat(np.arange(n), k)
        valid = grid <= lead_now[lot]
        none_left = ~valid.reshape(n, k).any(axis=1)
        first = np.arange(n) * k
        grid[first[none_left]] = lead_now[none_left]
        valid[first[none_left]] = True
        c = pd.DataFrame({"client_idx": opps["client_idx"].to_numpy(int)[lot],
                          "exposure_idx": opps["need_exposure"].to_numpy(int)[lot], "need": "maturity",
                          "mode": "event", "need_magnitude": opps["magnitude"].to_numpy(float)[lot],
                          "hv_delta": 0.0, "lead_days": grid, "moment_pred": "none"})
        return candidate_features(c, view, self.client_now), lot, grid, valid

    def best_leads(self, opps: pd.DataFrame, view: ObservableView, options: list[int], fn) -> list[tuple[int, float]]:  # noqa: ANN001
        X, lot, grid, valid = self.lead_grid(opps, view, options)
        v = np.where(valid, fn(X), -np.inf).reshape(len(opps), len(options))
        best = v.argmax(axis=1)
        g = grid.reshape(len(opps), len(options))
        return [(int(g[i, b]), 1.0) for i, b in enumerate(best)]

    def conversation_moments(self, sess: pd.DataFrame, texts: list[list[str]]) -> np.ndarray:
        """Understand every turn, then detect the moment of each session (no truth involved)."""
        flat = [t for ts in texts for t in ts]
        sid = np.repeat(sess["session_id"].to_numpy(), [len(t) for t in texts])
        turn = np.concatenate([np.arange(1, len(t) + 1) for t in texts]) if flat else np.array([], int)
        ip, sp, pn = self.understander.classify(flat) if flat else (np.array([]), np.array([]), np.array([]))
        up = pd.DataFrame({"session_id": sid, "turn": turn, "intent_pred": ip, "sent_pred": sp, "p_neg": pn})
        self.utter_pred.append(up)
        meta = sess[["session_id", "client_id", "channel", "triggered_by", "start", "n_turns", "cta"]].copy()
        sf = session_features(meta, up)
        seg = pd.Series(self.seg_lab, index=self.st["clients"]["client_id"]) if self.seg_lab is not None else None
        sf["segment_pred"] = seg.reindex(sf["client_id"]).to_numpy() if seg is not None else None
        mom = self.m_moment.predict(sf.loc[meta["session_id"]])
        pm = up.groupby("session_id")["p_neg"].mean()
        self.neg_log = pd.concat([self.neg_log, pd.DataFrame({
            "session_id": meta["session_id"].to_numpy(), "client_id": meta["client_id"].to_numpy(),
            "start": meta["start"].to_numpy(), "p_neg": pm.reindex(meta["session_id"]).to_numpy()})],
            ignore_index=True)
        return np.asarray(mom, dtype=object)


class PropensityPolicy(LearnedPolicy):
    """P1: rank by P(hit). Same action families and push volume as WoW today; no quality rules."""

    name = "P1_propensity"
    preference = True

    def materiality(self, view: ObservableView) -> np.ndarray:
        return np.full(view.n, self.cfg.pushes.p0_materiality)

    def held_away_band(self, view: ObservableView) -> np.ndarray:
        return heuristic_held_away_band(view)

    def score(self, cands: pd.DataFrame, opps: pd.DataFrame, view: ObservableView) -> np.ndarray:
        X = self.features(cands, opps, view)
        p = self.m_prop.predict(X)
        needs = opps["need"].to_numpy(str)[cands["opp"].to_numpy(int)]
        key = pd.Series(needs, dtype=object) + "|" + cands["action"].astype(object).to_numpy()
        order = key.map(ACTION_ORDER).to_numpy(float)
        self._last_p = p
        return -10.0 * order + p

    def priority(self, chosen: pd.DataFrame) -> np.ndarray:
        # Push budget goes to the opportunities most likely to convert (the propensity trap).
        return np.mod(chosen["best_score"].to_numpy(float), 10.0)

    def choose_leads(self, opps: pd.DataFrame, view: ObservableView, rng: np.random.Generator,
                     options: list[int]) -> list[tuple[int, float]]:
        return self.best_leads(opps, view, options, self.m_prop.predict)

    def conversation(self, sess: pd.DataFrame, texts: list[list[str]], view: ObservableView,
                     rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        mom = self.conversation_moments(sess, texts)
        rec = np.ones(len(sess), dtype=bool)  # recommends whenever a client talks to it
        self._conv_moment = mom[rec]
        return rec, np.zeros(len(sess), dtype=bool), mom


class UpliftRulesPolicy(LearnedPolicy):
    """P2: expected incremental value, gated by rules; pushes only when worth the push cost."""

    name = "P2_uplift_rules"
    preference = False

    def __init__(self, cfg: Config, disabled_rules: set[str] | None = None) -> None:
        super().__init__(cfg)
        self.quality_rules = QUALITY_RULES - set(disabled_rules or ())
        if disabled_rules:
            self.name = f"{self.name}__no_{'_'.join(sorted(disabled_rules))}"
        self.min_score = cfg.policies.ranker.push_cost_sgd
        self.min_score_conversation = 0.0
        self.recommend_from = STAGES.index(cfg.policies.ranker.recommend_from_stage)

    def materiality(self, view: ObservableView) -> np.ndarray:
        if self.seg_lab is None:
            return np.full(view.n, self.cfg.pushes.p0_materiality)
        thr = self.cfg.pushes.materiality_threshold
        return np.array([thr[s] for s in self.seg_lab], dtype=float)

    def held_away_band(self, view: ObservableView) -> np.ndarray:
        return self.sow_band if self.sow_band is not None else heuristic_held_away_band(view)

    def uplift_scores(self, X: pd.DataFrame, actions: np.ndarray) -> np.ndarray:
        return self.uplift.predict(X, actions)

    def eiv(self, cands: pd.DataFrame, opps: pd.DataFrame, view: ObservableView, u: np.ndarray) -> np.ndarray:
        c = cands["client_idx"].to_numpy(int)
        e = cands["exposure_idx"].to_numpy(int)
        fit = 1.0 + self.cfg.policies.ranker.fit_weight * view.stance[e]
        return u * self.value(c, e, view) * fit

    def score(self, cands: pd.DataFrame, opps: pd.DataFrame, view: ObservableView) -> np.ndarray:
        X = self.features(cands, opps, view)
        u = self.uplift_scores(X, cands["action"].to_numpy(str))
        return self.eiv(cands, opps, view, u)

    def priority(self, chosen: pd.DataFrame) -> np.ndarray:
        return chosen["best_score"].to_numpy(float)

    def choose_leads(self, opps: pd.DataFrame, view: ObservableView, rng: np.random.Generator,
                     options: list[int]) -> list[tuple[int, float]]:
        return self.best_leads(opps, view, options, lambda X: self.uplift_scores(X, np.full(len(X), "reinvest")))

    def conversation(self, sess: pd.DataFrame, texts: list[list[str]], view: ObservableView,
                     rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        mom = self.conversation_moments(sess, texts)
        idx = np.array([STAGES.index(m) for m in mom], dtype=int)
        rec = idx >= self.recommend_from  # product-level ideas only from the Consider stage on
        self._conv_moment = mom[rec]
        return rec, np.zeros(len(sess), dtype=bool), mom


class BanditPolicy(UpliftRulesPolicy):
    """P3: P2's gating and value, with uplift from linear Thompson sampling, learning online."""

    name = "P3_bandit"
    ts_draws = 16

    def __init__(self, cfg: Config) -> None:
        super().__init__(cfg)
        self.ts: LinearTS = registry.load("bandit")
        self.ts_draws = cfg.policies.bandit.propensity_draws
        self.rng = np.random.default_rng([cfg.world.seed, 303])
        self._theta: dict[str, np.ndarray] = {}
        self._theta_day = -1
        self.seen: set[str] = set()
        self.updates = 0
        self.recommend_from = STAGES.index("Explore")  # the bandit learns where conversation pays

    def _draw(self, day: int) -> None:
        if self._theta_day != day:
            self._theta = {a: self.ts.sample(a, self.rng, 1 + self.ts_draws) for a in self.ts.arms}
            self._theta_day = day

    def uplift_draws(self, X: pd.DataFrame, actions: np.ndarray) -> np.ndarray:
        """(n, 1 + draws) sampled uplifts; column 0 is the draw that acts, the rest estimate propensity."""
        V = bandit_vector(X)
        out = np.zeros((len(X), 1 + self.ts_draws))
        base = V @ self._theta["control"].T
        for a in set(actions):
            m = actions == a
            if a in self._theta:
                out[m] = V[m] @ self._theta[a].T - base[m]
        return out

    def uplift_scores(self, X: pd.DataFrame, actions: np.ndarray) -> np.ndarray:
        if self._theta_day < 0:
            self._draw(0)
        return self.uplift_draws(X, actions)[:, 0]

    def score(self, cands: pd.DataFrame, opps: pd.DataFrame, view: ObservableView) -> np.ndarray:
        self._draw(view.day)
        X = self.features(cands, opps, view)
        U = self.uplift_draws(X, cands["action"].to_numpy(str))
        val = self.eiv(cands, opps, view, np.ones(len(cands)))
        S = U * val[:, None]
        self._draws = S[:, 1:]
        return S[:, 0]

    def logged_propensity(self, cands: pd.DataFrame, allowed: np.ndarray, chosen: pd.DataFrame,
                          local: float) -> np.ndarray | None:
        """Monte Carlo probability that Thompson sampling (plus the local holdout) picks the chosen
        candidate: the share of posterior draws in which it is the top (or, for the local holdout,
        the second) candidate of its opportunity."""
        S = np.where(allowed[:, None], self._draws, -np.inf)
        opp = cands["opp"].to_numpy(int)
        hits_top = np.zeros(len(cands))
        hits_alt = np.zeros(len(cands))
        for k in range(S.shape[1]):
            s = S[:, k]
            o = np.lexsort((-s, opp))
            o = o[np.isfinite(s[o])]
            if len(o) == 0:
                continue
            first = np.r_[True, opp[o][1:] != opp[o][:-1]]
            starts = np.flatnonzero(first)
            hits_top[o[starts]] += 1
            nxt = starts + 1
            has2 = (nxt < len(o)) & ~np.r_[first[1:], True][starts]
            hits_alt[o[nxt[has2]]] += 1
            hits_alt[o[starts[~has2]]] += 1  # single candidate: the "alternative" is itself
        p_top, p_alt = hits_top / S.shape[1], hits_alt / S.shape[1]
        ci = chosen["cand"].to_numpy(int)
        p = (1 - local) * p_top[ci] + local * p_alt[ci]
        return np.clip(p, 1.0 / (2 * S.shape[1]), 1.0)

    def choose_leads(self, opps: pd.DataFrame, view: ObservableView, rng: np.random.Generator,
                     options: list[int]) -> list[tuple[int, float]]:
        """Thompson sampling over lead times; the probability is the share of draws that agree."""
        self._draw(view.day)
        X, lot, grid, valid = self.lead_grid(opps, view, options)
        U = self.uplift_draws(X, np.full(len(X), "reinvest"))
        n, k = len(opps), len(options)
        U = np.where(valid[:, None], U, -np.inf).reshape(n, k, U.shape[1])
        best = U.argmax(axis=1)  # n x draws
        g = grid.reshape(n, k)
        floor = 1.0 / (2 * self.ts_draws)
        return [(int(g[i, best[i, 0]]), float(max((best[i, 1:] == best[i, 0]).mean(), floor)))
                for i in range(n)]

    def refresh(self, view: ObservableView) -> None:
        super().refresh(view)
        self._learn(view)

    def _learn(self, view: ObservableView) -> None:
        """Update arms with every decision of this run whose outcome window has closed."""
        dec = view.recent("decisions", 0)
        if len(dec) == 0:
            return
        dec = dec[~dec["rec_id"].isin(self.seen)].reset_index(drop=True)
        if len(dec) == 0:
            return
        tx, se, ce = view.recent("transactions", 0), view.recent("sessions", 0), view.recent("client_events", 0)
        out = compute_outcomes(self.cfg, dec, tx, se, ce, self.st["products"], self.st["product_exposures"],
                               view.exposure_ids, n_chunks=1)
        done = complete_window(dec, out, view.ts)
        dec, out = dec[done].reset_index(drop=True), out[done].reset_index(drop=True)
        if len(dec) == 0:
            return
        dec = dec[dec["mode"] != "rm"].reset_index(drop=True)
        out = out.set_index("rec_id").loc[dec["rec_id"]].reset_index()
        weeks = self._week_rows(dec)
        X = self._decision_X(dec, weeks)
        V = bandit_vector(X)
        y = out["exposure_hit"].to_numpy(float)
        arm = np.where(dec["holdout_flag"] == "global", "control", dec["action"].to_numpy(str))
        for a in set(arm):
            m = arm == a
            self.ts.update(a, V[m], y[m])
        self.seen |= set(dec["rec_id"])
        self.updates += len(dec)
        self._theta_day = -1

    def _week_rows(self, dec: pd.DataFrame) -> pd.DataFrame:
        cn = self.client_now.reset_index() if self.client_now is not None else pd.DataFrame()
        return cn.assign(week=0)

    def _decision_X(self, dec: pd.DataFrame, cw: pd.DataFrame) -> pd.DataFrame:
        from wow_nba.features.context import decision_features

        d = dec.assign(ts=self.start)  # every row maps to "week 0" = the current client features
        X = decision_features(d, cw, self.st["clients"], self.st["exposures"], self.start)
        X["moment_pred"] = pd.Categorical(dec["moment_pred"].fillna("none").astype(str),
                                          categories=X["moment_pred"].cat.categories)
        return X


POLICIES = {
    "P1_propensity": PropensityPolicy,
    "P2_uplift_rules": UpliftRulesPolicy,
    "P3_bandit": BanditPolicy,
}


def make_policy(name: str, cfg: Config, disabled_rules: set[str] | None = None) -> Policy:
    from wow_nba.decision.policies import WowTodayPolicy

    if name == "P0_wow_today_proxy":
        return WowTodayPolicy(cfg)
    if name not in POLICIES:
        raise ValueError(f"unknown policy {name!r}; choose from P0_wow_today_proxy, {', '.join(POLICIES)}")
    if disabled_rules:
        if name != "P2_uplift_rules":
            raise ValueError("rule ablation is defined for P2_uplift_rules only")
        return UpliftRulesPolicy(cfg, disabled_rules)
    return POLICIES[name](cfg)
