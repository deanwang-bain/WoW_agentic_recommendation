"""Linear Thompson sampling over (action, context), implemented in-repo.

One Bayesian linear regression per arm (each action, plus `control` = the global holdout) on a
shared context vector. The score of an action is the sampled difference between its arm and the
control arm, i.e. a sampled *uplift*. The bandit therefore explores on incremental effect rather
than raw hit rate, and learns from the holdout clients that keep being logged during forward runs.

Warm start: posteriors are fitted on the P0 log, then down-weighted (`warm_weight`) so the
bandit stays open to new evidence. Online updates come from closed outcome windows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_nba.config import SEGMENTS, STAGES
from wow_nba.contracts.schemas import NEEDS, TIERS

SEG_INTERACT = ["ctx_stance", "lead", "neg_share", "ha_heuristic", "late_moment", "ctx_hv_delta"]


def bandit_vector(X: pd.DataFrame) -> np.ndarray:
    """Context vector from a decision/candidate feature frame (features/context.py columns).

    Small and hand-picked on purpose: linear arms need the interactions spelled out (segment x
    lead time, segment x stance, segment x anxiety, segment x held-away), because the planted
    effects live in those interactions.
    """
    n = len(X)
    f = lambda c: pd.to_numeric(X[c], errors="coerce").fillna(0.0).to_numpy(float)  # noqa: E731
    lead_raw = pd.to_numeric(X["lead_days"], errors="coerce").to_numpy(float)
    num = {
        "mag": np.clip(f("ctx_need_magnitude"), 0, 1), "ctx_stance": f("ctx_stance"),
        "conv": f("ctx_conviction") / 3, "w": np.clip(f("ctx_w_exposure"), 0, 1),
        "cash": f("ctx_cash_share"), "push": np.clip(f("ctx_pushes_7d"), 0, 5) / 5,
        "dd": np.clip(-f("ctx_dd10") / 0.08, 0, 1), "ctx_hv_delta": f("ctx_hv_delta"),
        "lead": np.nan_to_num(lead_raw, nan=0.0) / 45, "has_lead": np.isfinite(lead_raw).astype(float),
        "risk_gap": np.clip(f("risk_gap"), -4, 4) / 4, "neg_share": f("neg_share"),
        "ha_heuristic": f("ha_heuristic"), "log_aum": (f("log_aum") - 12.5) / 2,
        "app": f("app_trade_share"), "seg_conf": f("seg_conf"),
    }
    seg = X["segment_pred"].astype(str).to_numpy()
    mom = X["moment_pred"].astype(str).to_numpy()
    num["late_moment"] = np.isin(mom, STAGES[3:]).astype(float)
    cols = [np.ones(n)] + list(num.values())
    cols += [(seg == s).astype(float) for s in SEGMENTS]
    need = X["need"].astype(str).to_numpy()
    cols += [(need == nd).astype(float) for nd in NEEDS]
    cols += [(mom == st).astype(float) for st in STAGES]
    tier = X["tier"].astype(str).to_numpy()
    cols += [(tier == t).astype(float) for t in TIERS]
    for s in SEGMENTS:
        m = (seg == s).astype(float)
        cols += [m * num[c] for c in SEG_INTERACT]
    return np.column_stack(cols)


class LinearTS:
    def __init__(self, arms: list[str], d: int, lam: float = 1.0, noise_var: float = 0.1,
                 scale: float = 1.0) -> None:
        self.arms = list(arms)
        self.d = d
        self.noise_var = noise_var
        self.scale = scale
        self.A = {a: lam * np.eye(d) for a in self.arms}
        self.b = {a: np.zeros(d) for a in self.arms}
        self.n = {a: 0 for a in self.arms}
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def update(self, arm: str, X: np.ndarray, y: np.ndarray, weight: float = 1.0) -> None:
        if arm not in self.A or len(X) == 0:
            return
        self.A[arm] += weight * X.T @ X / self.noise_var
        self.b[arm] += weight * X.T @ y / self.noise_var
        self.n[arm] += len(X)
        self._cache.pop(arm, None)

    def scale_evidence(self, factor: float, lam: float = 1.0) -> None:
        """Shrink accumulated evidence (warm start down-weighting), keeping the prior."""
        for a in self.arms:
            self.A[a] = lam * np.eye(self.d) + factor * (self.A[a] - lam * np.eye(self.d))
            self.b[a] = factor * self.b[a]
        self._cache.clear()

    def _post(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        if arm not in self._cache:
            cov = np.linalg.inv(self.A[arm])
            cov = (cov + cov.T) / 2
            mean = cov @ self.b[arm]
            chol = np.linalg.cholesky(cov + 1e-12 * np.eye(self.d))
            self._cache[arm] = (mean, chol)
        return self._cache[arm]

    def mean(self, arm: str) -> np.ndarray:
        return self._post(arm)[0]

    def sample(self, arm: str, rng: np.random.Generator, k: int = 1) -> np.ndarray:
        """k posterior draws of the arm's weights, shape (k, d)."""
        mean, chol = self._post(arm)
        z = rng.standard_normal((k, self.d))
        return mean[None, :] + self.scale * z @ chol.T


def fit_warm_start(X: pd.DataFrame, arm: np.ndarray, y: np.ndarray, arms: list[str],
                   warm_weight: float = 0.2) -> LinearTS:
    """Posterior per arm from the logged data, down-weighted so online evidence can move it."""
    V = bandit_vector(X)
    ts = LinearTS(arms, V.shape[1])
    for a in arms:
        m = arm == a
        ts.update(a, V[m], y[m].astype(float))
    ts.scale_evidence(warm_weight)
    return ts
