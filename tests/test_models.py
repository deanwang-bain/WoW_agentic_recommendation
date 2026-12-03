"""Model unit tests on small synthetic problems with a known answer (no world simulation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from wow_nba.features.client import SEG_FEATURES
from wow_nba.models.intent import IntentClassifier
from wow_nba.models.segmentation import Segmenter
from wow_nba.models.sow import band
from wow_nba.models.uplift import UpliftModel, qini_coefficient


def _uplift_data(n: int = 6000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Control hit rate 0.2; action 'idea' adds +0.25 only when x1 > 0 (true CATE known)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                      "need": pd.Categorical(rng.choice(["idle_cash", "maturity"], n))})
    arm = np.where(rng.random(n) < 0.5, "control", "idea")
    cate = np.where(X["x1"] > 0, 0.25, 0.0)
    p = 0.2 + cate * (arm == "idea")
    y = rng.random(n) < p
    return X, arm, y, cate


def test_qini_orders_good_random_and_reversed_scores() -> None:
    X, arm, y, cate = _uplift_data()
    t = arm == "idea"
    good = qini_coefficient(y, t, cate + 1e-6 * X["x2"].to_numpy())
    rand = qini_coefficient(y, t, np.random.default_rng(1).random(len(y)))
    bad = qini_coefficient(y, t, -cate - 1e-6 * X["x2"].to_numpy())
    assert good > 0.02 > 0.01 > abs(rand) and bad < -0.02


def test_t_and_x_learner_recover_heterogeneous_effect() -> None:
    X, arm, y, cate = _uplift_data()
    for kind in ("T", "X"):
        m = UpliftModel(kind).fit(X, arm, y)
        assert m.actions == ["idea"]
        u = m.predict(X, "idea")
        assert np.corrcoef(u, cate)[0, 1] > 0.5, kind
        assert u[cate > 0].mean() - u[cate == 0].mean() > 0.12, kind
        assert np.all(m.predict(X, "rm_handoff") == 0)  # no model -> no uplift claimed


def test_segmenter_separates_and_names_clusters() -> None:
    rng = np.random.default_rng(3)
    profiles = {  # app_trade, trades, sessions, neg, why_hv, rm, risk, cash
        "AD": [0.9, 1.5, 1.2, 0.10, 0.15, 0.05, 3.8, 0.05],
        "VA": [0.7, 0.6, 0.6, 0.12, 0.40, 0.08, 3.3, 0.30],
        "BD": [0.2, 0.3, 0.2, 0.18, 0.25, 0.40, 3.2, 0.45],
        "PR": [0.5, 0.3, 0.3, 0.16, 0.35, 0.10, 2.3, 0.65],
    }
    rows, truth = [], []
    for name, mu in profiles.items():
        sd = np.abs(np.array(mu)) * 0.06 + 0.01
        rows.append(rng.normal(mu, sd, size=(300, len(SEG_FEATURES))))
        truth += [name] * 300
    X = pd.DataFrame(np.vstack(rows), columns=SEG_FEATURES)
    seg = Segmenter().fit(X)
    lab, conf = seg.predict(X)
    assert adjusted_rand_score(truth, lab) > 0.95
    assert (lab == np.array(truth)).mean() > 0.95  # centroid naming rules get the names right
    assert conf.min() > 0 and conf.max() <= 1


def test_intent_classifier_learns_simple_language() -> None:
    texts = ["how is my portfolio doing", "show my holdings", "why did the market fall", "why the drop today",
             "I want to buy now", "place the order please"] * 20
    intents = np.array(["check_portfolio", "check_portfolio", "why_move", "why_move", "place_trade",
                        "place_trade"] * 20)
    sents = np.array(["neutral", "neutral", "negative", "negative", "positive", "positive"] * 20)
    clf = IntentClassifier().fit(texts, intents, sents)
    ip, sp, p_neg = clf.predict(["what are my holdings", "why did it fall", "buy it now"])
    assert list(ip) == ["check_portfolio", "why_move", "place_trade"]
    assert sp[1] == "negative" and p_neg[1] > p_neg[0]


def test_sow_band_edges() -> None:
    assert band(np.array([0.0, 0.19, 0.2, 0.5, 0.95, 1.0])).tolist() == [0, 0, 1, 2, 4, 4]
