"""Step 1 (Who you are), AI-based: behavioural segments from a Gaussian mixture, k-means as the baseline.

Inputs (`features/segment.py`) are transformed before fitting: counts and tenure enter as log(1 + x),
the product mix (L1 shares) as its first `who.mix_components` principal components, and every input is
standardized. No labels are used anywhere. Segments are named afterwards, label-free: each segment's
average profile is compared with the business description in `who.names`, and names are matched one to
one (Hungarian assignment).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from wow_hp.config import Config
from wow_hp.features.segment import MIX_PREFIX
from wow_hp.models.common import seed_for


def is_share(col: str) -> bool:
    return col.endswith("_share") or col.startswith(MIX_PREFIX)


@dataclass
class Transform:
    """Raw step 1 features -> the standardized matrix the models fit."""

    columns: list[str]
    logged: list[str]
    mix: list[str]
    mix_scaler: StandardScaler | None = None
    mix_pca: PCA | None = None
    scaler: StandardScaler = field(default_factory=StandardScaler)

    @classmethod
    def fit(cls, cfg: Config, x: pd.DataFrame) -> Transform:
        mix = [c for c in x.columns if c.startswith(MIX_PREFIX)]
        tr = cls(columns=list(x.columns), logged=[c for c in x.columns if not is_share(c)], mix=mix)
        if mix:
            tr.mix_scaler = StandardScaler().fit(x[mix])
            n = min(cfg.models.who.mix_components, len(mix))
            tr.mix_pca = PCA(n, random_state=seed_for(cfg, "who.mix_pca")).fit(tr.mix_scaler.transform(x[mix]))
        tr.scaler.fit(tr._raw(x))
        return tr

    def _raw(self, x: pd.DataFrame) -> np.ndarray:
        x = x[self.columns]
        plain = [c for c in self.columns if c not in self.mix]
        parts = [np.where(np.isin(plain, self.logged), np.log1p(x[plain].to_numpy(dtype=float)),
                          x[plain].to_numpy(dtype=float))]
        if self.mix:
            parts.append(self.mix_pca.transform(self.mix_scaler.transform(x[self.mix])))
        return np.hstack(parts)

    def __call__(self, x: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self._raw(x))

    def profile(self, x: pd.DataFrame) -> pd.DataFrame:
        """Values for naming: counts on the same log scale the model sees, shares and age as they are."""
        out = x.copy()
        for c in self.logged:
            if c in out.columns:
                out[c] = np.log1p(out[c].astype(float))
        return out


@dataclass
class SegmentModel:
    kind: str  # "gaussian_mixture" or "kmeans"
    transform: Transform
    model: GaussianMixture | KMeans
    names: list[str]  # cluster index -> taxonomy segment id

    def clusters(self, x: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.transform(x))

    def membership(self, x: pd.DataFrame) -> np.ndarray:
        """Customers x clusters. k-means has no probabilities: its membership is one-hot."""
        z = self.transform(x)
        if isinstance(self.model, GaussianMixture):
            return self.model.predict_proba(z)
        return np.eye(self.model.n_clusters)[self.model.predict(z)]

    def segments(self, x: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.names, dtype=object)[self.clusters(x)]


def make_model(cfg: Config, kind: str, covariance_type: str | None = None) -> GaussianMixture | KMeans:
    who = cfg.models.who
    if kind == "kmeans":
        return KMeans(who.k, n_init=10, random_state=seed_for(cfg, "who.kmeans"))
    return GaussianMixture(who.k, covariance_type=covariance_type or who.covariance_type, reg_covar=who.reg_covar,
                           n_init=who.n_init, random_state=seed_for(cfg, "who.gmm"))


def name_clusters(cfg: Config, profile: pd.DataFrame, clusters: np.ndarray) -> list[str]:
    """Match clusters to taxonomy segments by profile, one to one, with no labels.

    Each cluster's mean of every naming column is z-scored across clusters; a segment's score for a cluster
    is the sum of its directions (`who.names`) times those z-scores."""
    names = cfg.models.who.names
    cols = sorted({c for sig in names.values() for c in sig})
    missing = [c for c in cols if c not in profile.columns]
    if missing:
        raise KeyError(f"models.yaml who.names: no profile column for {missing}")
    k = cfg.models.who.k
    means = profile[cols].groupby(clusters).mean().reindex(range(k))
    z = ((means - means.mean()) / means.std(ddof=0).replace(0, 1)).fillna(0.0)
    segs = list(names)
    score = np.array([[sum(w * z.loc[i, c] for c, w in names[s].items()) for s in segs] for i in range(k)])
    rows, cols_ = linear_sum_assignment(-score)
    out = [""] * k
    for i, j in zip(rows, cols_, strict=True):
        out[i] = segs[j]
    return out


def fit_segments(cfg: Config, x: pd.DataFrame, profile: pd.DataFrame, kind: str = "gaussian_mixture",
                 covariance_type: str | None = None, transform: Transform | None = None) -> SegmentModel:
    """Fit one segmentation on the step 1 features `x`; `profile` adds the naming-only columns (age)."""
    if cfg.models.who.k != len(cfg.models.who.names):
        raise ValueError("who.k must equal the number of named segments for one-to-one naming")
    tr = transform or Transform.fit(cfg, x)
    model = make_model(cfg, kind, covariance_type).fit(tr(x))
    clusters = model.predict(tr(x))
    names = name_clusters(cfg, tr.profile(profile), clusters)
    return SegmentModel(kind=kind, transform=tr, model=model, names=names)
