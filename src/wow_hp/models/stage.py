"""Step 5, When to engage: a hidden Markov model of journey stages, fitted without labels.

One step per customer and day. Each state emits the day's in-session events (categorical, one draw per
event) and the day's session count (Poisson around the customer's own sessions per day times the state's
multiplier, so heavy app users do not all look like Transact). Baum–Welch (hmmlearn) fits the states on
unlabelled event streams. Anchor events never enter training as labels; they only:
- seed: the rule-based stage (the latest anchor within `logged_policy.anchor_days`) gives the starting event
  mix and session level of the anchored states; the other states start from the overall event mix, jittered
  with a fixed seed;
- name: after fitting, each anchor names the state that holds the most posterior, relative to its usual
  share, on the days the anchor happened (Hungarian assignment). Stages without an anchor are named from the
  stage cycle (plan → understand → optimize → transact) by the fitted transitions from the stage before and
  into the stage after.
The named model is stored in taxonomy stage order. `filter_customers` runs it forward in time, as WoW would.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.base import BaseHMM
from scipy.optimize import linear_sum_assignment
from scipy.special import gammaln

from wow_hp.config import Config
from wow_hp.features.events import EventStore, anchor_codes, rule_stage_days
from wow_hp.models.common import seed_for

BLOCK = 2000  # customers per block when filtering


class DayStageHMM(BaseHMM):
    """X columns: counts of each in-session event that day, the day's session count, the customer's own rate."""

    def __init__(self, n_components=1, n_events=1, emission_pseudo=1.0, startprob_prior=1.0, transmat_prior=1.0,
                 algorithm="viterbi", random_state=None, n_iter=10, tol=1e-2, verbose=False, params="ste",
                 init_params="", implementation="log"):
        super().__init__(n_components, startprob_prior=startprob_prior, transmat_prior=transmat_prior,
                         algorithm=algorithm, random_state=random_state, n_iter=n_iter, tol=tol, verbose=verbose,
                         params=params, init_params=init_params, implementation=implementation)
        self.n_events = n_events
        self.emission_pseudo = emission_pseudo

    def _split(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        e = self.n_events
        return X[:, :e], X[:, e], X[:, e + 1]

    def _check_and_set_n_features(self, X: np.ndarray) -> None:
        if X.shape[1] != self.n_events + 2:
            raise ValueError(f"expected {self.n_events + 2} columns, got {X.shape[1]}")
        self.n_features = X.shape[1]

    def _get_n_fit_scalars_per_param(self) -> dict[str, int]:
        nc, ne = self.n_components, self.n_events
        return {"s": nc - 1, "t": nc * (nc - 1), "e": nc * (ne - 1) + nc}

    def _check(self) -> None:
        nc, ne = self.n_components, self.n_events
        self.startprob_ = np.asarray(self.startprob_, dtype=float)
        self.transmat_ = np.asarray(self.transmat_, dtype=float)
        self.emissionprob_ = np.asarray(self.emissionprob_, dtype=float)
        self.rate_ = np.asarray(self.rate_, dtype=float)
        if (self.startprob_.shape, self.transmat_.shape) != ((nc,), (nc, nc)):
            raise ValueError("startprob_ and transmat_ must match n_components")
        if self.emissionprob_.shape != (nc, ne) or self.rate_.shape != (nc,):
            raise ValueError("emissionprob_ and rate_ must match n_components and n_events")
        for name in ("startprob_", "transmat_", "emissionprob_"):
            self._check_sum_1(name)
        if (self.rate_ <= 0).any():
            raise ValueError("rate_ must be positive")

    def _compute_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        counts, n, b = self._split(X)
        return counts @ np.log(self.emissionprob_).T + _poisson(n, b, self.rate_)

    def _initialize_sufficient_statistics(self) -> dict:
        stats = super()._initialize_sufficient_statistics()
        stats["obs"] = np.zeros((self.n_components, self.n_events))
        stats["sessions"] = np.zeros(self.n_components)
        stats["exposure"] = np.zeros(self.n_components)
        return stats

    def _accumulate_sufficient_statistics(self, stats, X, lattice, posteriors, fwdlattice, bwdlattice) -> None:
        super()._accumulate_sufficient_statistics(stats=stats, X=X, lattice=lattice, posteriors=posteriors,
                                                  fwdlattice=fwdlattice, bwdlattice=bwdlattice)
        if "e" in self.params:
            counts, n, b = self._split(X)
            stats["obs"] += posteriors.T @ counts
            stats["sessions"] += posteriors.T @ n
            stats["exposure"] += posteriors.T @ b

    def _do_mstep(self, stats: dict) -> None:
        super()._do_mstep(stats)
        if "e" in self.params:
            obs = stats["obs"] + self.emission_pseudo
            self.emissionprob_ = obs / obs.sum(axis=1, keepdims=True)
            self.rate_ = stats["sessions"] / np.maximum(stats["exposure"], 1e-12)


def _poisson(n: np.ndarray, base: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """log P(n sessions | each state): Poisson with mean base x rate."""
    lam = base[..., None] * rate
    with np.errstate(divide="ignore", invalid="ignore"):
        log_lam = np.where(n[..., None] > 0, n[..., None] * np.log(lam), 0.0)
    return log_lam - lam - gammaln(n + 1)[..., None]


@dataclass
class StageModel:
    stages: list[str]  # taxonomy order: state i is stages[i]
    events: list[str]  # the in-session events the states emit
    hmm: DayStageHMM  # named and reordered
    seeded_as: list[str]  # per state, the stage its seed came from
    naming: pd.DataFrame  # per state: how it was named and the anchor lifts
    history: list[float]  # training log-likelihood per iteration
    converged: bool
    no_stage: np.ndarray  # the one-state model's event mix (its session rate is the customer's own)

    @property
    def transmat(self) -> np.ndarray:
        return self.hmm.transmat_

    @property
    def emission(self) -> np.ndarray:
        return self.hmm.emissionprob_

    @property
    def rate(self) -> np.ndarray:
        return self.hmm.rate_

    @property
    def stationary(self) -> np.ndarray:
        return np.asarray(self.hmm.get_stationary_distribution(), dtype=float)


def day_matrix(store: EventStore, rows: np.ndarray) -> np.ndarray:
    """hmmlearn input for the customers at `rows`: one row per customer-day, customers one after another."""
    n, d = len(rows), len(store.days)
    counts = store.counts(rows).reshape(n * d, -1).astype(float)
    return np.column_stack([counts, store.sessions[rows].ravel().astype(float), np.repeat(store.base[rows], d)])


def seed(cfg: Config, store: EventStore, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Starting startprob, transmat, event mix and session multiplier, in taxonomy stage order."""
    wc = cfg.models.when
    stages = cfg.taxonomy.stage_ids
    k = len(stages)
    counts = store.counts(rows).astype(float)  # n x d x e
    rule = rule_stage_days(cfg, store, rows)
    sessions, base = store.sessions[rows].astype(float), store.base[rows]
    overall = counts.sum(axis=(0, 1)) + 1.0
    overall /= overall.sum()
    anchored = {int(a) for a in anchor_codes(cfg, store) if a >= 0}
    rng = np.random.default_rng(seed_for(cfg, "when.seed"))
    emission = np.empty((k, len(overall)))
    rate = np.ones(k)
    for s in range(k):
        on = rule == s
        if s in anchored and on.any():
            mix = counts[on].sum(axis=0) + 1.0
            emission[s] = mix / mix.sum()
            exposure = (base[:, None] * on).sum()
            rate[s] = sessions[on].sum() / exposure if exposure > 0 else 1.0
        else:
            mix = overall * np.exp(rng.normal(0, wc.init_noise, len(overall)))
            emission[s] = mix / mix.sum()
    trans = np.full((k, k), (1 - wc.init_stay) / (k - 1))
    np.fill_diagonal(trans, wc.init_stay)
    return np.full(k, 1 / k), trans, emission, np.maximum(rate, 1e-3)


def fit_stage_model(cfg: Config, store: EventStore, rows: np.ndarray,
                    log: Callable[[str], None] = print) -> StageModel:
    wc = cfg.models.when
    stages = cfg.taxonomy.stage_ids
    x = day_matrix(store, rows)
    lengths = np.full(len(rows), len(store.days))
    hmm = DayStageHMM(n_components=len(stages), n_events=len(store.session_events),
                      emission_pseudo=wc.emission_pseudo, n_iter=wc.n_iter, tol=wc.tol_per_day * len(x),
                      random_state=seed_for(cfg, "when.hmm"))
    hmm.startprob_, hmm.transmat_, hmm.emissionprob_, hmm.rate_ = seed(cfg, store, rows)
    hmm.fit(x, lengths)
    history = [float(v) for v in hmm.monitor_.history]
    log(f"  Baum–Welch: {hmm.monitor_.iter} iterations, converged {hmm.monitor_.converged}; "
        f"log-likelihood per customer-day {history[-1] / len(x):.4f}")

    post = hmm.predict_proba(x, lengths).reshape(len(rows), len(store.days), -1)
    perm, naming = name_states(cfg, store, rows, post, hmm.transmat_)
    named = _reorder(hmm, perm)
    overall = x[:, : hmm.n_events].sum(axis=0) + wc.emission_pseudo
    return StageModel(stages=stages, events=store.session_events, hmm=named, seeded_as=[stages[p] for p in perm],
                      naming=naming, history=history, converged=bool(hmm.monitor_.converged),
                      no_stage=overall / overall.sum())


def name_states(cfg: Config, store: EventStore, rows: np.ndarray, post: np.ndarray,
                trans: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """perm[i] = the fitted state named stages[i]; and how each was named.

    Anchors first: lift = mean posterior of the state on days with the anchor / its mean posterior on all
    days; Hungarian assignment of the anchored stages to states. Then the stage cycle names the rest: score
    of state j for stage s = log P(stage before s -> j) + log P(j -> stage after s), over the neighbours
    already named."""
    tx = cfg.taxonomy
    stages = tx.stage_ids
    k = len(stages)
    anchors = [(e.id, e.anchor) for e in tx.events if e.anchor]
    mean_post = post.reshape(-1, k).mean(axis=0)
    lifts = {}
    pos = store.select(rows)
    local = np.full(len(store.ids), -1)
    local[rows] = np.arange(len(rows))
    for event, _ in anchors:
        hit = pos[store.code[pos] == store.events.index(event)]
        on = np.zeros((len(rows), len(store.days)), dtype=bool)
        on[local[store.cust[hit]], store.day[hit]] = True
        lifts[event] = post[on].mean(axis=0) / mean_post if on.any() else np.ones(k)
    anchored = [stages.index(a) for _, a in anchors]
    score = np.log(np.maximum(np.column_stack([lifts[e] for e, _ in anchors]), 1e-12))  # states x anchors
    state_idx, anchor_idx = linear_sum_assignment(-score)
    perm = np.full(k, -1)
    how = [""] * k
    for j, a in zip(state_idx, anchor_idx, strict=True):
        perm[anchored[a]] = j
        how[anchored[a]] = f"anchor {anchors[a][0]}"

    cycle = [stages.index(s) for s in tx.stage_cycle]
    left = [s for s in range(k) if perm[s] < 0]
    free = [j for j in range(k) if j not in set(perm)]
    if left:
        log_t = np.log(np.maximum(trans, 1e-12))
        sc = np.zeros((len(free), len(left)))
        for c, s in enumerate(left):
            if s not in cycle:
                continue
            i = cycle.index(s)
            before = perm[cycle[i - 1]] if i > 0 else -1
            after = perm[cycle[i + 1]] if i + 1 < len(cycle) else -1
            for r, j in enumerate(free):
                sc[r, c] = (log_t[before, j] if before >= 0 else 0.0) + (log_t[j, after] if after >= 0 else 0.0)
        rr, cc = linear_sum_assignment(-sc)
        for r, c in zip(rr, cc, strict=True):
            perm[left[c]] = free[r]
            how[left[c]] = "stage cycle"
    naming = pd.DataFrame({"stage": stages, "named_by": how},
                          index=pd.Index(range(k), name="state"))
    for e, _ in anchors:
        naming[f"lift_{e}"] = lifts[e][perm]
    return perm, naming


def _reorder(hmm: DayStageHMM, perm: np.ndarray) -> DayStageHMM:
    out = DayStageHMM(n_components=hmm.n_components, n_events=hmm.n_events, emission_pseudo=hmm.emission_pseudo,
                      n_iter=hmm.n_iter, tol=hmm.tol, random_state=hmm.random_state)
    out.startprob_ = hmm.startprob_[perm]
    out.transmat_ = hmm.transmat_[np.ix_(perm, perm)]
    out.emissionprob_ = hmm.emissionprob_[perm]
    out.rate_ = hmm.rate_[perm]
    out.n_features = hmm.n_features
    out._check()
    return out


# ------------------------------------------------------------------ forward filtering, as WoW runs it


@dataclass
class Filtered:
    """The model run forward in time for the customers at `rows`."""

    rows: np.ndarray
    prior: np.ndarray  # customers x days x states: before the day, from everything earlier
    alpha: np.ndarray  # customers x days x states: at the end of the day
    loglik: np.ndarray  # customers: log-likelihood of their days
    pos: np.ndarray  # event positions in the store, (customer, time) order
    before: np.ndarray  # events x states: just before the event (earlier days and the day's earlier events)
    after: np.ndarray  # events x states: just after it


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - x.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def forward(start: np.ndarray, trans: np.ndarray, emission: np.ndarray, rate: np.ndarray, counts: np.ndarray,
            sessions: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(prior, alpha, loglik) for a block: counts customers x days x events, sessions customers x days."""
    n, d, _ = counts.shape
    k = len(start)
    ll_day = counts.astype(float) @ np.log(emission).T + _poisson(sessions.astype(float), base[:, None], rate)
    prior = np.empty((n, d, k), dtype=np.float32)
    alpha = np.empty((n, d, k), dtype=np.float32)
    loglik = np.zeros(n)
    p = np.broadcast_to(start, (n, k))
    for t in range(d):
        prior[:, t] = p
        m = ll_day[:, t].max(axis=1, keepdims=True)
        a = p * np.exp(ll_day[:, t] - m)
        z = a.sum(axis=1)
        loglik += np.log(z) + m[:, 0]
        a = a / z[:, None]
        alpha[:, t] = a
        p = a @ trans
    return prior, alpha, loglik


def filter_customers(model: StageModel, store: EventStore, rows: np.ndarray) -> Filtered:
    """Forward filtering per customer, in blocks: daily and per-event stage probabilities."""
    h = model.hmm
    parts = []
    for lo in range(0, len(rows), BLOCK):
        r = rows[lo: lo + BLOCK]
        prior, alpha, loglik = forward(h.startprob_, h.transmat_, h.emissionprob_, h.rate_, store.counts(r),
                                       store.sessions[r], store.base[r])
        pos = store.select(r)
        before, after = _event_posteriors(model, store, r, pos, prior)
        parts.append((prior, alpha, loglik, pos, before, after))
    cat = [np.concatenate([p[i] for p in parts]) for i in range(6)]
    return Filtered(rows=rows, prior=cat[0], alpha=cat[1], loglik=cat[2], pos=cat[3], before=cat[4], after=cat[5])


def _event_posteriors(model: StageModel, store: EventStore, rows: np.ndarray, pos: np.ndarray,
                      prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    local = np.full(len(store.ids), -1)
    local[rows] = np.arange(len(rows))
    c, d = local[store.cust[pos]], store.day[pos]
    code_map = np.cumsum(store.seen) - 1
    log_b = np.vstack([np.log(model.emission).T, np.zeros((1, model.emission.shape[0]))])  # last row: unseen
    col = np.where(store.seen[store.code[pos]], code_map[store.code[pos]], log_b.shape[0] - 1)
    e = log_b[col]
    incl = np.cumsum(e, axis=0)
    key = c.astype(np.int64) * len(store.days) + d
    start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    first = np.repeat(start, np.diff(np.r_[start, len(key)]))
    offset = np.where(first[:, None] > 0, incl[np.maximum(first - 1, 0)], 0.0)
    incl = incl - offset
    excl = incl - e
    log_prior = np.log(np.maximum(prior[c, d].astype(float), 1e-300))
    return (_softmax(log_prior + excl).astype(np.float32), _softmax(log_prior + incl).astype(np.float32))


def no_stage_loglik(model: StageModel, store: EventStore, rows: np.ndarray) -> np.ndarray:
    """Log-likelihood per customer under one state: the overall event mix and the customer's own rate."""
    counts = store.counts(rows).astype(float)
    ev = counts @ np.log(model.no_stage)
    pois = _poisson(store.sessions[rows].astype(float), store.base[rows][:, None], np.ones(1))[..., 0]
    return (ev + pois).sum(axis=1)
