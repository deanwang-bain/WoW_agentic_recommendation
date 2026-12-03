"""Off-policy evaluation of P1-P3 from the P0 log (IPS, SNIPS, doubly robust), before any live test.

What is evaluated. On every event-mode opportunity P0 logged, a target policy picks an action
family (show impact, explain, idea, RM handoff, hold, reinvest, link) or `none` (do not push).
The exposure is as logged. P0's probability of each family is in the decision context
(`fam_p`), and `none` is the 10% global holdout, randomised by client. The reward is the
exposure hit.

What is not evaluated: exposure re-ranking within a family, budget re-allocation across
opportunities P0 never logged, and online learning (P3 is evaluated at its warm-start posterior).
The forward simulation covers those, so the comparison shows where OPE can and cannot stand in
for a live test.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from wow_nba import contracts
from wow_nba.config import Config
from wow_nba.decision.engine import ELIGIBLE
from wow_nba.models import registry
from wow_nba.models.bandit import bandit_vector
from wow_nba.models.train import wrapper_availability, wrapper_features

P0 = "P0_wow_today_proxy"


def load_log(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """P0 event decisions with complete windows: metadata (with fam_p) and their feature rows."""
    fdir = registry.features_dir()
    meta = pd.read_parquet(fdir / "decision_meta.parquet")
    X = pd.read_parquet(fdir / "decision_X.parquet")
    dec = contracts.read("decisions", columns=["rec_id", "ts", "context"]).set_index("rec_id")
    m = ((meta["policy"] == P0) & (meta["mode"] == "event")).to_numpy()
    meta, X = meta[m].reset_index(drop=True), X[m].reset_index(drop=True)
    ctx = dec.loc[meta["rec_id"], "context"].map(json.loads)
    meta["fam_p"] = ctx.map(lambda c: c.get("fam_p")).to_numpy()
    meta["ts"] = dec.loc[meta["rec_id"], "ts"].to_numpy()
    ok = meta["fam_p"].map(lambda f: isinstance(f, dict)).to_numpy()
    return meta[ok].reset_index(drop=True), X[ok].reset_index(drop=True)


class LogScorer:
    """Target-policy scores on logged rows, with the action substituted (exposure as logged)."""

    def __init__(self, cfg: Config, meta: pd.DataFrame, X: pd.DataFrame) -> None:
        self.cfg, self.meta, self.X = cfg, meta, X
        metrics = json.loads((registry.model_dir() / "metrics.json").read_text())
        self.uplift = registry.load(f"uplift_{metrics.get('uplift_choice', 'T')}")
        self.prop = registry.load("propensity")
        self.bandit = registry.load("bandit")
        st = {t: contracts.read(t) for t in ("clients", "exposures", "products", "product_exposures")}
        wrappers = list(cfg.exposures.wrappers)
        margin = st["products"].groupby("wrapper")["margin_bps"].mean() / 1e4
        margin = margin.reindex(wrappers).fillna(margin.mean()).to_numpy(float)
        cw = pd.read_parquet(registry.features_dir() / "client_week.parquet")
        start = pd.Timestamp(cfg.world.calendar.start)
        WX = wrapper_features(meta["client_id"].to_numpy(str), meta["exposure_id"].to_numpy(str),
                              meta["ts"], cw, st, start)
        avail = wrapper_availability(st, cfg)[meta["exposure_id"].to_numpy(str)]
        W = registry.load("wrapper").predict_proba(WX, avail)
        tier = st["clients"].set_index("client_id").loc[meta["client_id"], "tier"].to_numpy(str)
        ticket = np.array([cfg.policies.value.expected_ticket_sgd[t] for t in tier])
        stance = X["ctx_stance"].to_numpy(float)
        self.value = ticket * (W @ margin) * (1 + cfg.policies.ranker.fit_weight * stance)
        self.V = bandit_vector(X)

    def uplift_of(self, action: str, kind: str) -> np.ndarray:
        if kind == "bandit":
            th = self.bandit.mean(action) if action in self.bandit.arms else np.zeros(self.V.shape[1])
            return self.V @ (th - self.bandit.mean("control"))
        return self.uplift.predict(self.X, action)

    def q(self, action: str) -> np.ndarray:
        """Outcome model for DR: P(hit | x, action), or P(hit | x, no push) for `none`."""
        base = self.uplift.predict_control(self.X)
        if action == "none":
            return base
        return np.clip(base + self.uplift.predict(self.X, action), 0, 1)


def target_choices(sc: LogScorer, cfg: Config) -> dict[str, np.ndarray]:
    """Each target policy's family (or `none`) on every logged opportunity."""
    meta = sc.meta
    fams = meta["fam_p"].map(list).to_numpy()
    n = len(meta)
    need = meta["need"].to_numpy(str)
    out: dict[str, np.ndarray] = {}
    # P0 greedy and P1: WoW-today family order (P1 keeps it and always pushes).
    first = np.array([next((a for a in ELIGIBLE[nd] if a in f), f[0]) for nd, f in zip(need, fams, strict=True)],
                     dtype=object)
    out["P1_propensity"] = first
    cost = cfg.policies.ranker.push_cost_sgd
    for name, kind in (("P2_uplift_rules", "model"), ("P3_bandit", "bandit")):
        acts = sorted({a for f in fams for a in f})
        E = np.full((n, len(acts)), -np.inf)
        for k, a in enumerate(acts):
            avail = np.array([a in f for f in fams])
            E[avail, k] = sc.uplift_of(a, kind)[avail] * sc.value[avail]
        best = E.argmax(axis=1)
        choice = np.array(acts, dtype=object)[best]
        out[name] = np.where(E[np.arange(n), best] >= cost, choice, "none")
    return out


def estimates(meta: pd.DataFrame, sc: LogScorer, choice: np.ndarray | None, global_share: float,
              reward: str = "exposure_hit", boot: int = 200, seed: int = 11) -> dict[str, float]:
    """IPS, SNIPS and DR of V(pi) - V(none), per 1,000 opportunities, with bootstrap 95% CIs.

    `choice=None` evaluates the logging policy itself (importance weight 1 on every row), which
    is the sanity check: all three estimators must agree with the plain on-policy average.
    """
    held = (meta["holdout_flag"] == "global").to_numpy()
    a_log = np.where(held, "none", meta["action"].to_numpy(str))
    fam_p = meta["fam_p"].to_numpy()
    mu = np.where(held, global_share,
                  (1 - global_share) * np.array([f.get(a, np.nan) for f, a in zip(fam_p, a_log, strict=True)]))
    r = meta[reward].to_numpy(float)
    on_policy = choice is None
    if on_policy:
        choice = a_log
    q_log = np.empty(len(meta))
    q_pi = np.empty(len(meta))
    q_none = sc.q("none")
    for a in set(a_log) | set(choice):
        qa = sc.q(a)
        q_log[a_log == a] = qa[a_log == a]
        q_pi[choice == a] = qa[choice == a]
    if reward == "hit_value":  # outcome model is a probability; scale by the average value of a hit
        scale = r[r > 0].mean() if (r > 0).any() else 0.0
        q_log, q_pi, q_none = q_log * scale, q_pi * scale, q_none * scale

    def contrib(target: np.ndarray, qt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = (a_log == target) / mu
        return w * r, w, qt + w * (r - q_log)

    if on_policy:
        ipi, wpi, dpi = r, np.ones(len(r)), r.copy()
    else:
        ipi, wpi, dpi = contrib(choice, q_pi)
    ino, wno, dno = contrib(np.full(len(meta), "none", dtype=object), q_none)

    def est(idx: np.ndarray) -> tuple[float, float, float]:
        ips = ipi[idx].mean() - ino[idx].mean()
        snips = ipi[idx].sum() / max(wpi[idx].sum(), 1e-9) - ino[idx].sum() / max(wno[idx].sum(), 1e-9)
        dr = dpi[idx].mean() - dno[idx].mean()
        return 1000 * ips, 1000 * snips, 1000 * dr

    allx = np.arange(len(meta))
    point = est(allx)
    rng = np.random.default_rng(seed)
    bs = np.array([est(rng.integers(0, len(meta), len(meta))) for _ in range(boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    share = float((choice != "none").mean())
    out = {"push_share": share, "n": len(meta)}
    for k, name in enumerate(("ips", "snips", "dr")):
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = point[k], lo[k], hi[k]
        out[f"{name}_per_push"] = point[k] / max(share, 1e-9) / 1000
    return out


def ope_report(cfg: Config) -> tuple[pd.DataFrame, int]:
    meta, X = load_log(cfg)
    sc = LogScorer(cfg, meta, X)
    rows = []
    gshare = cfg.policies.holdouts.global_
    on = estimates(meta, sc, None, gshare)  # behaviour policy itself, sanity check
    rows.append({"policy": P0 + " (as logged)", **on})
    for name, ch in target_choices(sc, cfg).items():
        rows.append({"policy": name, **estimates(meta, sc, ch, gshare)})
    return pd.DataFrame(rows), len(meta)
