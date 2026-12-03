"""Off-policy evaluation of P1-P3 from the P0 log (IPS, SNIPS, doubly robust), before any live test.

What is evaluated. On every event-mode opportunity P0 logged, a target policy picks an action
family (show impact, explain, idea, RM handoff, hold, reinvest, link) or `none` (do not push).
The exposure is as logged. P0's probability of each family is in the decision context
(`fam_p`), and `none` is the global holdout, randomised by client. The reward is the exposure
hit. Only test clients are scored (see `ope_report`).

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
        self.bandit = registry.load("bandit_ope" if registry.exists("bandit_ope") else "bandit")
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


def estimates(meta: pd.DataFrame, sc: LogScorer, choice: np.ndarray | None, reward: str = "exposure_hit",
              boot: int = 200, seed: int = 11) -> dict[str, float]:
    """IPS, SNIPS and DR of V(pi) - V(none), per 1,000 opportunities, with client-cluster bootstrap CIs.

    The logged arm is (family a, delivered d). The global holdout is randomised by client,
    independently of the opportunity, so P(d = 0) is its realised share in the log (not the
    nominal 10%, which hashing only approximates), and P(a | x) is the logged family propensity
    `fam_p`, the same in both arms. Where pi pushes family f, its incremental value is
    E[Y(f)] - E[Y(none)]: Y(f) is read off delivered rows with a = f, weight 1 / ((1 - mu0) fam_p[f]);
    Y(none) off every holdout row, weight 1 / mu0, because without a push the family does not
    matter. SNIPS self-normalises each side; DR adds the outcome model's prediction and corrects it
    with the weighted residuals.

    `choice=None` evaluates the logging policy itself, the sanity check: IPS and SNIPS then equal
    (1 - mu0) x (delivered hit rate - holdout hit rate) exactly, and DR must agree within noise.
    """
    held = (meta["holdout_flag"] == "global").to_numpy()
    dlv = ~held
    mu0 = float(held.mean())
    a_log = meta["action"].to_numpy(str)
    fam_p = meta["fam_p"].to_numpy()
    r = meta[reward].to_numpy(float)
    n = len(meta)
    acts = sorted({a for f in fam_p for a in f} | set(a_log))
    Q = {a: sc.q(a) for a in acts}
    q0 = sc.q("none")
    if reward == "hit_value":  # outcome model is a probability; scale by the average value of a hit
        scale = r[r > 0].mean() if (r > 0).any() else 0.0
        Q, q0 = {a: v * scale for a, v in Q.items()}, q0 * scale
    w0 = held / mu0
    on_policy = choice is None
    if on_policy:
        g = np.full(n, 1 - mu0)  # the logging policy pushes with probability 1 - mu0
        w1 = dlv / (1 - mu0)  # with g: pi(arm) / mu(arm) = 1 on every delivered row
        q_pi = sum(np.array([f.get(a, 0.0) for f in fam_p]) * Q[a] for a in acts)  # E_pi[q(f)] among pushes
        q_log = np.select([a_log == a for a in acts], [Q[a] for a in acts])
        choice = np.where(held, "none", a_log)
    else:
        g = (choice != "none").astype(float)
        p_f = np.array([f.get(c, 0.0) for f, c in zip(fam_p, choice, strict=True)])
        match = dlv & (a_log == choice) & (p_f > 0)
        w1 = np.where(match, 1.0 / ((1 - mu0) * np.maximum(p_f, 1e-12)), 0.0)
        q_pi = np.select([choice == a for a in acts], [Q[a] for a in acts], default=0.0)
        q_log = q_pi
    t1, t0 = g * w1 * r, g * w0 * r
    dr_row = g * ((q_pi - q0) + w1 * (r - q_log) - w0 * (r - q0))
    cid = pd.factorize(meta["client_id"])[0] if "client_id" in meta else np.arange(n)

    def est(wt: np.ndarray) -> tuple[float, float, float]:
        tot = max(wt.sum(), 1e-9)
        ips = ((t1 - t0) * wt).sum() / tot
        share = (g * wt).sum() / tot
        s1 = (t1 * wt).sum() / max((g * w1 * wt).sum(), 1e-9)
        s0 = (t0 * wt).sum() / max((g * w0 * wt).sum(), 1e-9)
        dr = (dr_row * wt).sum() / tot
        return 1000 * ips, 1000 * share * (s1 - s0), 1000 * dr

    point = est(np.ones(n))
    rng = np.random.default_rng(seed)
    n_cl = int(cid.max()) + 1 if n else 0
    bs = np.array([est(rng.poisson(1.0, n_cl).astype(float)[cid]) for _ in range(boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    share = float((choice != "none").mean())
    out = {"push_share": share, "n": n, "holdout_share": mu0}
    for k, name in enumerate(("ips", "snips", "dr")):
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = point[k], lo[k], hi[k]
        out[f"{name}_per_push"] = point[k] / max(share, 1e-9) / 1000
    return out


def ope_report(cfg: Config) -> tuple[pd.DataFrame, int]:
    """Evaluate non-maturity opportunities of the test clients.

    Test clients only: the uplift models (and the OPE copy of the bandit warm start) never saw
    them. Scoring training rows would let each target policy pick, in sample, the actions whose
    logged outcomes happened to be good, and overstate its value.

    No maturities: a maturity is a sequential decision. The need is re-detected every day before
    maturity, and when P0's greedy choice is `reinvest` the decision is deferred to the chosen lead
    and logged once, while explored alternatives are logged on the day they are drawn. Among
    logged maturity rows the family shares therefore drift far from `fam_p` (reinvest 0.41 logged
    vs 0.73 stated where P2 would pick it), and single-row importance weights break (IPS for P2
    turns negative). Maturity timing is evaluated by the forward simulation instead.
    """
    meta, X = load_log(cfg)
    keep = (meta["test"] & (meta["need"] != "maturity")).to_numpy(bool)
    meta, X = meta[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
    sc = LogScorer(cfg, meta, X)
    rows = [{"policy": P0 + " (as logged)", **estimates(meta, sc, None)}]  # sanity check
    for name, ch in target_choices(sc, cfg).items():
        rows.append({"policy": name, **estimates(meta, sc, ch)})
    return pd.DataFrame(rows), len(meta)
