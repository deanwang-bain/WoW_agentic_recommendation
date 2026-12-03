"""Decision engine, bandit and off-policy evaluation: small problems with a known answer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_nba.decision.engine import family_propensities, in_holdout, select
from wow_nba.evaluation.ope import estimates
from wow_nba.models.bandit import LinearTS


def _cands() -> tuple[pd.DataFrame, np.ndarray]:
    cands = pd.DataFrame({"opp": [0, 0, 0, 1, 1], "action": ["idea", "idea", "explain", "idea", "rm_handoff"],
                          "exposure_idx": [3, 4, 3, 5, 5]})
    return cands, np.array([0.9, 0.5, 0.7, 0.2, 0.8])


def test_logged_propensity_matches_selection_frequency() -> None:
    cands, score = _cands()
    eps, local = 0.2, 0.1
    picks: dict[tuple[int, int], int] = {}
    logged: dict[tuple[int, int], float] = {}
    n = 4000
    rng = np.random.default_rng(0)
    for _ in range(n):
        ch = select(cands, score, 2, eps, local, rng)
        for r in ch.itertuples(index=False):
            picks[(r.opp, r.cand)] = picks.get((r.opp, r.cand), 0) + 1
            logged[(r.opp, r.cand)] = r.propensity
    for key, count in picks.items():
        assert abs(count / n - logged[key]) < 0.025, key
    for o in (0, 1):  # propensities of an opportunity's candidates sum to one
        assert abs(sum(p for (oo, _), p in logged.items() if oo == o) - 1) < 1e-9


def test_family_propensities_sum_to_one() -> None:
    cands, score = _cands()
    ch = select(cands, score, 2, 0.2, 0.1, np.random.default_rng(1), preference=True)
    fams = family_propensities(ch, ch.attrs["sorted"], 0.2, 0.1, preference=True)
    for f in fams:
        assert abs(sum(f.values()) - 1) < 1e-6
    # opportunity 0: greedy family idea (0.9), alternative family explain
    assert fams[0]["idea"] > fams[0]["explain"] > 0


def test_global_holdout_is_stable_and_sized() -> None:
    ids = np.array([f"C{i:06d}" for i in range(20_000)])
    h = in_holdout(ids, 0.10)
    assert abs(h.mean() - 0.10) < 0.01
    assert np.array_equal(h, in_holdout(ids, 0.10))


def test_linear_ts_learns_and_concentrates() -> None:
    rng = np.random.default_rng(2)
    X = np.c_[np.ones(3000), rng.normal(size=(3000, 2))]
    y = X @ np.array([0.1, 0.3, -0.2]) + rng.normal(0, 0.1, 3000)
    ts = LinearTS(["a"], 3, noise_var=0.01)
    before = ts.sample("a", np.random.default_rng(3), 200).std(axis=0)
    ts.update("a", X, y)
    assert np.allclose(ts.mean("a"), [0.1, 0.3, -0.2], atol=0.02)
    after = ts.sample("a", np.random.default_rng(3), 200).std(axis=0)
    assert (after < before / 10).all()
    ts.scale_evidence(0.1)  # warm-start down-weighting widens the posterior again
    assert (ts.sample("a", np.random.default_rng(3), 200).std(axis=0) > after).all()


class _StubScorer:
    """Outcome model for DR: deliberately biased, so DR must lean on the importance weights."""

    def q(self, action: str) -> np.ndarray:
        return np.full(self.n, {"none": 0.05, "idea": 0.25, "explain": 0.25}[action])


def test_ope_recovers_known_policy_value() -> None:
    rng = np.random.default_rng(4)
    n = 60_000
    held = rng.random(n) < 0.11  # realised share differs from the nominal 10%; OPE must use it
    act = np.where(rng.random(n) < 0.7, "idea", "explain")
    truth = {"none": 0.10, "idea": 0.15, "explain": 0.30}
    a_log = np.where(held, "none", act)
    hit = rng.random(n) < np.vectorize(truth.get)(a_log)
    meta = pd.DataFrame({"holdout_flag": np.where(held, "global", "none"), "action": act,
                         "exposure_hit": hit, "fam_p": [{"idea": 0.7, "explain": 0.3}] * n,
                         "client_id": [f"C{i // 3:06d}" for i in range(n)]})
    sc = _StubScorer()
    sc.n = n
    out = estimates(meta, sc, np.full(n, "explain", dtype=object), boot=20)  # type: ignore[arg-type]
    target = 1000 * (truth["explain"] - truth["none"])  # 200 incremental hits per 1,000 opportunities
    for k in ("ips", "snips", "dr"):
        assert abs(out[k] - target) < 25, (k, out[k])
    half = np.where(np.arange(n) % 2 == 0, "explain", "none").astype(object)
    out = estimates(meta, sc, half, boot=20)  # type: ignore[arg-type]
    for k in ("ips", "snips", "dr"):
        assert abs(out[k] - target / 2) < 20, (k, out[k])
    on = estimates(meta, sc, None, boot=20)  # type: ignore[arg-type]
    r = hit.astype(float)
    exact = 1000 * (1 - held.mean()) * (r[~held].mean() - r[held].mean())
    assert abs(on["ips"] - exact) < 1e-6 and abs(on["snips"] - exact) < 1e-6
    assert abs(on["dr"] - exact) < 15

