"""Step 3 (What may interest you): match L2 products to a concern profile.

Rule-based: the expert model (`products.yaml: l2.expert`), a product scores the customer's strongest concern it
is linked to. Baseline: the most popular products.

AI-based, learned from what customers with similar concerns took up (`features/interactions.py`):
- people like you: the k nearest profiles among training customers, and the share of them who took the
  product up in the window, pulled toward the product's base rate (`neighbour_prior`);
- affinity: a logistic regression per product on the concern profile (main effects);
- combination: the same regression's concern-pair terms, which lift a product when two concerns come together.
The score is a weight x neighbours + the rest x the regression, so it reads as the chance of a take-up in
the window. k and the weight are chosen on validation customers inside the training set (`interest.tuning`). Trained twice: on raw sales (any take-up) and weighted by outcome (only take-ups that
resolved a concern and were held 90 days). The outcome-weighted model is the one WoW uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from wow_hp.config import Config

PARTS = ("affinity", "people_like_you", "combination")


def pair_index(n: int) -> list[tuple[int, int]]:
    return list(combinations(range(n), 2))


def design(p: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    return np.hstack([p, np.column_stack([p[:, a] * p[:, b] for a, b in pairs])])


@dataclass
class ConcernRegression:
    """Per L2: intercept, concern weights and pair weights, on the logit scale."""

    pairs: list[tuple[int, int]]
    intercept: np.ndarray  # L2
    main: np.ndarray  # L2 x concerns
    pair: np.ndarray  # L2 x pairs

    @classmethod
    def fit(cls, cfg: Config, p: np.ndarray, y: np.ndarray) -> ConcernRegression:
        pairs = pair_index(p.shape[1])
        x = design(p, pairs)
        n_l = y.shape[1]
        b0, w, v = np.zeros(n_l), np.zeros((n_l, p.shape[1])), np.zeros((n_l, len(pairs)))
        for j in range(n_l):
            yj = y[:, j]
            if yj.min() == yj.max():  # never (or always) taken up: the base rate only
                b0[j] = -30.0 if yj.max() == 0 else 30.0
                continue
            lr = LogisticRegression(C=cfg.models.interest.regularization_c, max_iter=1000).fit(x, yj)
            b0[j], w[j], v[j] = lr.intercept_[0], lr.coef_[0, :p.shape[1]], lr.coef_[0, p.shape[1]:]
        return cls(pairs=pairs, intercept=b0, main=w, pair=v)

    def logits(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(main, pairs): the two parts of the logit, customers x L2."""
        main = self.intercept[None, :] + p @ self.main.T
        pp = np.column_stack([p[:, a] * p[:, b] for a, b in self.pairs])
        return main, pp @ self.pair.T


@dataclass
class Neighbours:
    profiles: np.ndarray
    labels: np.ndarray  # training examples x L2
    base: np.ndarray  # L2 base rate
    k: int
    prior: float
    n_jobs: int = 1

    def __post_init__(self) -> None:
        self.index = NearestNeighbors(n_neighbors=min(self.k, len(self.profiles)), n_jobs=self.n_jobs).fit(
            self.profiles)

    def neighbours(self, p: np.ndarray) -> np.ndarray:
        """Indices of the k nearest training profiles, rows x k."""
        return self.index.kneighbors(p, return_distance=False)

    def rates(self, p: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        """Share of the k neighbours who took each product up, pulled toward its base rate."""
        idx = self.neighbours(p) if idx is None else idx
        n, k = idx.shape
        hood = sparse.csr_matrix((np.ones(n * k, dtype=np.float32), (np.repeat(np.arange(n), k), idx.ravel())),
                                 shape=(n, len(self.profiles)))
        hits = np.asarray(hood @ self.labels.astype(np.float32))
        return (hits + self.prior * self.base[None, :]) / (k + self.prior)


@dataclass
class MatchingModel:
    kind: str  # "raw" or "good"
    l2: list[str]
    concerns: list[str]
    regression: ConcernRegression
    neighbours: Neighbours
    weight: float

    def parts(self, p: np.ndarray, idx: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Score and its three parts, customers x L2. `idx`: neighbour indices, if already looked up."""
        main, pairs = self.regression.logits(p)
        full = expit(main + pairs)
        affinity = expit(main)
        knn = self.neighbours.rates(p, idx)
        w = self.weight
        out = {"affinity": (1 - w) * affinity, "combination": (1 - w) * (full - affinity),
               "people_like_you": w * knn}
        out["score"] = out["affinity"] + out["combination"] + out["people_like_you"]
        return out

    def score(self, p: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        return self.parts(p, idx)["score"]


def fit_matching(cfg: Config, p: np.ndarray, y: np.ndarray, kind: str, l2: list[str], k: int,
                 weight: float) -> MatchingModel:
    return MatchingModel(kind=kind, l2=l2, concerns=list(cfg.taxonomy.concern_ids),
                         regression=ConcernRegression.fit(cfg, p, y),
                         neighbours=Neighbours(p, y, y.mean(axis=0), k, cfg.models.interest.neighbour_prior,
                                               cfg.models.interest.n_jobs),
                         weight=weight)


def hit_at(scores: np.ndarray, y: np.ndarray, popularity: np.ndarray, n: int) -> float:
    """Share of rows with at least one positive whose top n contains one."""
    has = y.sum(axis=1) > 0
    top = top_n(scores[has], popularity, n)
    return float(np.take_along_axis(y[has], top, 1).max(axis=1).mean()) if has.any() else float("nan")


def tune(cfg: Config, p: np.ndarray, y: np.ndarray, customers: np.ndarray, popularity: np.ndarray,
         seed: int) -> tuple[int, float, list[dict]]:
    """Pick k and the neighbour weight on validation customers (hit rate in the top n)."""
    ic = cfg.models.interest
    rng = np.random.default_rng(seed)
    uniq = np.unique(customers)
    val = np.isin(customers, uniq[rng.random(len(uniq)) < ic.tuning.validation_share])
    reg = ConcernRegression.fit(cfg, p[~val], y[~val])
    main, pairs = reg.logits(p[val])
    full = expit(main + pairs)
    grid = []
    hood = Neighbours(p[~val], y[~val], y[~val].mean(axis=0), max(ic.tuning.k_neighbours), ic.neighbour_prior,
                      ic.n_jobs)
    idx = hood.neighbours(p[val])  # nearest first, so the first k columns are the k nearest
    for k in ic.tuning.k_neighbours:
        knn = hood.rates(p[val], idx[:, :k])
        for w in ic.tuning.people_like_you_weight:
            grid.append({"k": k, "weight": w, "hit": hit_at(w * knn + (1 - w) * full, y[val], popularity, ic.top_n)})
    best = max(grid, key=lambda g: g["hit"])  # first best in grid order: fewer neighbours, lower weight
    return best["k"], best["weight"], grid


def expert_matrix(cfg: Config, l2: list[str]) -> np.ndarray:
    """Concerns x L2: 1 where the expert model links the concern to the product."""
    concerns = cfg.taxonomy.concern_ids
    links = {x.id: set(x.expert) for x in cfg.products.l2}
    return np.array([[1.0 if c in links[j] else 0.0 for j in l2] for c in concerns])


def expert_scores(cfg: Config, p: np.ndarray, l2: list[str]) -> np.ndarray:
    """Rule-based: a product scores the customer's strongest concern it is linked to (0 with no link)."""
    e = expert_matrix(cfg, l2)
    return (p[:, :, None] * e[None, :, :]).max(axis=1)


def top_n(scores: np.ndarray, popularity: np.ndarray, n: int) -> np.ndarray:
    """Indices of the n best products per row; ties go to the more popular product."""
    order = np.lexsort((-popularity[None, :].repeat(len(scores), 0), -scores), axis=-1)
    return order[:, :n]
