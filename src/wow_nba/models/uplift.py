"""Uplift: incremental exposure-hit probability per action, learned on the randomised arm.

T-learner: one outcome model per action (explored or local-holdout decisions that delivered the
action) and one control model (global-holdout decisions); uplift = difference.
X-learner: imputes individual effects from the other arm's model, fits effect models, and blends
them by the treatment propensity. Both use LightGBM bases and are implemented here (small,
readable, testable) rather than pulled from a library.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from wow_nba.models.registry import LGB_PARAMS

BASE = {**LGB_PARAMS, "n_estimators": 200, "min_child_samples": 100}
EFFECT = {**LGB_PARAMS, "n_estimators": 150, "min_child_samples": 200, "learning_rate": 0.04}
MIN_ROWS = 150


class UpliftModel:
    def __init__(self, kind: str = "T") -> None:
        assert kind in ("T", "X")
        self.kind = kind
        self.mu0: lgb.LGBMClassifier | None = None
        self.mu: dict[str, lgb.LGBMClassifier] = {}
        self.tau0: dict[str, lgb.LGBMRegressor] = {}
        self.tau1: dict[str, lgb.LGBMRegressor] = {}
        self.prop: dict[str, lgb.LGBMClassifier] = {}
        self.needs_for: dict[str, set[str]] = {}

    def fit(self, X: pd.DataFrame, arm: np.ndarray, y: np.ndarray) -> UpliftModel:
        """`arm` is 'control' for global-holdout rows, else the delivered action."""
        y = y.astype(int)
        ctl = arm == "control"
        self.mu0 = lgb.LGBMClassifier(objective="binary", **BASE).fit(X[ctl], y[ctl])
        for a in sorted(set(arm) - {"control"}):
            tr = arm == a
            if tr.sum() < MIN_ROWS or y[tr].sum() < 5:
                continue
            self.mu[a] = lgb.LGBMClassifier(objective="binary", **BASE).fit(X[tr], y[tr])
            needs = set(X.loc[tr, "need"].astype(str))
            self.needs_for[a] = needs
            if self.kind == "X":
                c = ctl & X["need"].astype(str).isin(needs).to_numpy()
                if c.sum() < MIN_ROWS:
                    continue
                d1 = y[tr] - self.mu0.predict_proba(X[tr])[:, 1]
                d0 = self.mu[a].predict_proba(X[c])[:, 1] - y[c]
                self.tau1[a] = lgb.LGBMRegressor(objective="regression", **EFFECT).fit(X[tr], d1)
                self.tau0[a] = lgb.LGBMRegressor(objective="regression", **EFFECT).fit(X[c], d0)
                Xp = pd.concat([X[tr], X[c]])
                tp = np.r_[np.ones(tr.sum()), np.zeros(c.sum())]
                self.prop[a] = lgb.LGBMClassifier(objective="binary", **BASE).fit(Xp, tp)
        return self

    @property
    def actions(self) -> list[str]:
        return sorted(self.mu)

    def predict(self, X: pd.DataFrame, action: str | np.ndarray) -> np.ndarray:
        """Uplift of `action` (scalar or per-row array) for each row; 0 where no model exists."""
        n = len(X)
        acts = np.broadcast_to(np.asarray(action, dtype=object), n)
        out = np.zeros(n)
        if self.mu0 is None or n == 0:
            return out
        base = None
        for a in set(acts):
            m = acts == a
            if a not in self.mu:
                continue
            Xa = X[m]
            if self.kind == "X" and a in self.tau1:
                e = self.prop[a].predict_proba(Xa)[:, 1]
                out[m] = e * self.tau0[a].predict(Xa) + (1 - e) * self.tau1[a].predict(Xa)
            else:
                if base is None:
                    base = self.mu0.predict_proba(X)[:, 1]
                out[m] = self.mu[a].predict_proba(Xa)[:, 1] - base[m]
        return out

    def predict_control(self, X: pd.DataFrame) -> np.ndarray:
        return self.mu0.predict_proba(X)[:, 1] if self.mu0 is not None else np.zeros(len(X))


def qini_curve(y: np.ndarray, treated: np.ndarray, score: np.ndarray) -> np.ndarray:
    o = np.argsort(-score, kind="stable")
    y, t = y[o].astype(float), treated[o].astype(float)
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    return np.r_[0.0, yt - yc * np.divide(nt, nc, out=np.zeros_like(nt), where=nc > 0)]


def qini_coefficient(y: np.ndarray, treated: np.ndarray, score: np.ndarray) -> float:
    """Area between the Qini curve and the random line, per treated client (0 = random)."""
    q = qini_curve(y, treated, score)
    x = np.linspace(0, 1, len(q))
    gain = np.trapezoid(q, x) - np.trapezoid(x * q[-1], x)
    return float(gain / max(treated.sum(), 1))
