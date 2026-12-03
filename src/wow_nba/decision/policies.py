"""Policies. P0 mimics WoW today (risk profile + house view) and is the logging policy for history;
P1-P3 (propensity, uplift + rules, bandit) are defined in `decision/learned.py` and use trained
models. All share the engine in `decision/engine.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_nba.config import Config
from wow_nba.decision.engine import ELIGIBLE, idea_scores, p0_priority
from wow_nba.features.state import ObservableView
from wow_nba.genai.understand import asks_for_ideas
from wow_nba.needs.detect import heuristic_held_away_band

ACTION_ORDER = {f"{n}|{a}": i for n, acts in ELIGIBLE.items() for i, a in enumerate(acts)}


class Policy:
    """Base policy: WoW-today behaviour. Subclasses override scoring, timing and gating."""

    name = "base"
    quality_rules: set[str] = set()
    preference = False
    min_score = -np.inf
    min_score_conversation = -np.inf

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.epsilon = 0.0
        self.lead_choice: dict[str, tuple[int, float]] = {}

    # --- hooks -------------------------------------------------------------------------
    def refresh(self, view: ObservableView) -> None:
        """Weekly overnight batch: recompute features, segments, shortlists."""

    def observe(self, decisions: pd.DataFrame, outcomes: pd.DataFrame) -> None:
        """Feedback once outcome windows close (used by the bandit)."""

    def segments(self, view: ObservableView) -> np.ndarray | None:
        return None

    def prepare(self, chosen: pd.DataFrame) -> None:
        """Called once per batch before snapshots are built (e.g. to batch model lookups)."""

    def wrapper_probs(self, client_idx: int, exposure_idx: int) -> np.ndarray | None:
        return None

    def anxiety(self, view: ObservableView) -> np.ndarray | None:
        return None

    def materiality(self, view: ObservableView) -> np.ndarray:
        return np.full(view.n, self.cfg.pushes.p0_materiality)

    def held_away_band(self, view: ObservableView) -> np.ndarray:
        return heuristic_held_away_band(view)

    def priority(self, chosen: pd.DataFrame) -> np.ndarray:
        return p0_priority(chosen)

    def maturity_timing(self, opps: pd.DataFrame, view: ObservableView,
                        rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Decide, per maturing lot, the lead time to act at; act today when it is reached."""
        lp = self.cfg.policies.logging_policy
        act = np.ones(len(opps), dtype=bool)
        prob = np.ones(len(opps))
        options = lp.explore_maturity_lead_days
        keys = opps["key"].to_numpy(str)
        mat = np.flatnonzero(opps["need"].to_numpy(str) == "maturity")
        seen: set[str] = set()
        new = []
        for i in mat:
            if keys[i] not in self.lead_choice and keys[i] not in seen:
                seen.add(keys[i])
                new.append(i)
        if new:
            for i, choice in zip(new, self.choose_leads(opps.iloc[new], view, rng, options), strict=True):
                self.lead_choice[keys[i]] = choice
        for i, (need, key, lead) in enumerate(opps[["need", "key", "lead_days"]].itertuples(index=False)):
            if need != "maturity":
                continue
            target, p = self.lead_choice[key]
            act[i] = lead <= target and not self.lead_choice.get(key + "#done")
            prob[i] = p
            if act[i]:
                self.lead_choice[key + "#done"] = (1, 1.0)
        return act, prob

    def choose_leads(self, opps: pd.DataFrame, view: ObservableView, rng: np.random.Generator,
                     options: list[int]) -> list[tuple[int, float]]:
        """Lead time (and its probability) for each newly seen maturing lot. Learned policies
        override this with a batched model evaluation."""
        return [self.choose_lead(opps.iloc[i], view, rng, options) for i in range(len(opps))]

    def choose_lead(self, opp: pd.Series, view: ObservableView, rng: np.random.Generator,
                    options: list[int]) -> tuple[int, float]:
        lp = self.cfg.policies.logging_policy
        g = lp.greedy_maturity_lead_days
        lead = int(rng.choice(options)) if rng.random() < self.epsilon else g
        p = (1 - self.epsilon) * (lead == g) + self.epsilon / len(options) * (lead in options)
        return lead, float(p)

    def score(self, cands: pd.DataFrame, opps: pd.DataFrame, view: ObservableView) -> np.ndarray:
        raise NotImplementedError

    def conversation(self, sess: pd.DataFrame, texts: list[list[str]], view: ObservableView,
                     rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Whether to recommend in each session. Returns (recommend, explored, moment_pred)."""
        raise NotImplementedError


class WowTodayPolicy(Policy):
    """P0: rank ideas by risk profile and house view; push on every material trigger; explore with
    epsilon over eligible actions; maturity reminder a week before. No segments, no moments."""

    name = "P0_wow_today_proxy"
    preference = True

    def __init__(self, cfg: Config, epsilon: float | None = None) -> None:
        super().__init__(cfg)
        self.epsilon = cfg.policies.logging_policy.epsilon if epsilon is None else epsilon

    def score(self, cands: pd.DataFrame, opps: pd.DataFrame, view: ObservableView) -> np.ndarray:
        s = idea_scores(view)
        c = cands["client_idx"].to_numpy(int)
        e = cands["exposure_idx"].to_numpy(int)
        needs = opps["need"].to_numpy(str)[cands["opp"].to_numpy(int)]
        key = pd.Series(needs, dtype=object) + "|" + cands["action"].astype(object).to_numpy()
        order = key.map(ACTION_ORDER).to_numpy(float)
        exp_s = np.where(s[c, e] > -50, s[c, e], 0.0) - 0.01 * cands["exp_rank"].to_numpy()
        # Action family dominates (WoW-today preference order), then house-view idea score.
        return -10.0 * order + np.clip(exp_s, -5, 5)

    def conversation(self, sess: pd.DataFrame, texts: list[list[str]], view: ObservableView,
                     rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        rate = self.cfg.policies.logging_policy.conversation_recommend_rate
        asks = np.array([asks_for_ideas(t) for t in texts], dtype=bool)
        u = rng.random(len(texts))
        greedy = asks & (u < rate)
        explore = ~asks & (u < self.epsilon * 0.5)
        return greedy | explore, explore, None
