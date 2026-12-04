"""Step 1 checks that need no labels: silhouette, month-on-month stability, smallest segment, separation.

- silhouette: on the standardized model inputs, on a seeded sample of `who.silhouette_sample` customers;
- stability: the segmentation is refitted at each of the last `who.stability_months` + 1 month ends;
  consecutive fits are matched one to one by overlap (Hungarian), and the share of customers who keep
  their segment is averaged over the pairs;
- smallest segment share: of customers, by assigned segment;
- separation: the smallest distance between two segment centres, in pooled within-segment standard
  deviations (Mahalanobis). Above 2, even the closest two segments are two spreads apart.
The same checks run for the k-means baseline and for every covariance type in `who.covariance_compared`.
Two diagnostics explain the numbers: each segment's average profile (what the dashboard shows next to a
customer), and the segmentation refitted on other input sets, to see which inputs blur the segments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_score

from wow_hp.config import Config
from wow_hp.contracts import DERIVED_FEATURES
from wow_hp.features import tables as T
from wow_hp.features.segment import naming_profile, segment_features
from wow_hp.models.common import seed_for
from wow_hp.models.segmentation import SegmentModel, fit_segments, make_model


def silhouette(cfg: Config, z: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    n = min(cfg.models.who.silhouette_sample, len(z))
    return float(silhouette_score(z, labels, sample_size=n, random_state=seed_for(cfg, "who.silhouette")))


def separation(z: np.ndarray, labels: np.ndarray) -> float:
    ks = np.unique(labels)
    centres = np.array([z[labels == k].mean(axis=0) for k in ks])
    resid = z - centres[np.searchsorted(ks, labels)]
    within = resid.T @ resid / max(len(z) - len(ks), 1)
    inv = np.linalg.pinv(within)
    d = [np.sqrt((centres[a] - centres[b]) @ inv @ (centres[a] - centres[b]))
         for a in range(len(ks)) for b in range(a + 1, len(ks))]
    return float(min(d)) if d else float("nan")


def matched_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Share of customers in the same segment under the best one-to-one matching of two labellings."""
    ka, kb = int(a.max()) + 1, int(b.max()) + 1
    m = np.zeros((ka, kb))
    np.add.at(m, (a, b), 1)
    r, c = linear_sum_assignment(-m)
    return float(m[r, c].sum() / len(a))


def _fit_at(cfg: Config, t: T.Tables, when: pd.Timestamp, kind: str, cov: str | None = None) -> pd.Series:
    x = segment_features(cfg, t, when)
    m = fit_segments(cfg, x, naming_profile(cfg, t, when, x), kind=kind, covariance_type=cov)
    return pd.Series(m.clusters(x), index=x.index)


def stability(cfg: Config, t: T.Tables, kind: str, cov: str | None = None) -> tuple[float, list[dict]]:
    ends = T.month_ends(t)[-(cfg.models.who.stability_months + 1):]
    fits = [_fit_at(cfg, t, e, kind, cov) for e in ends]
    pairs = []
    for (e0, f0), (e1, f1) in zip(zip(ends, fits, strict=True), zip(ends[1:], fits[1:], strict=True), strict=False):
        both = f0.index.intersection(f1.index)
        pairs.append({"from": str(e0.date()), "to": str(e1.date()),
                      "kept": matched_agreement(f0[both].to_numpy(), f1[both].to_numpy())})
    return float(np.mean([p["kept"] for p in pairs])), pairs


def _metrics(cfg: Config, model: SegmentModel, x: pd.DataFrame) -> dict:
    z = model.transform(x)
    lab = model.clusters(x)
    shares = np.bincount(lab, minlength=cfg.models.who.k) / len(lab)
    seg_share = pd.Series(shares, index=model.names).reindex(cfg.taxonomy.segment_ids).fillna(0.0)
    return {"silhouette": silhouette(cfg, z, lab), "separation": separation(z, lab),
            "smallest_share": float(shares.min()), "segment_share": seg_share.round(4).to_dict()}


def variant_features(cfg: Config) -> dict[str, list[str]]:
    """Input sets for the ablation: each derived input (`DERIVED_FEATURES`) taken out if used, added if not,
    and behaviour alone (`profile_features` columns only)."""
    base = list(cfg.models.who.features)
    out: dict[str, list[str]] = {}
    for f in DERIVED_FEATURES:
        label = f.replace("_", " ")
        out[f"without {label}" if f in base else f"with {label}"] = (
            [x for x in base if x != f] if f in base else [*base, f])
    behaviour = [x for x in base if x not in DERIVED_FEATURES]
    if behaviour != base and behaviour not in out.values():
        out["behaviour only"] = behaviour
    return out


def variants(cfg: Config, t: T.Tables) -> tuple[list[dict], dict[str, pd.Series]]:
    """Refit on other input sets; silhouette is measured in each variant's own input space."""
    as_of = T.latest_as_of(t)
    rows, labels = [], {}
    for name, feats in variant_features(cfg).items():
        xv = segment_features(cfg, t, as_of, feats)
        m = fit_segments(cfg, xv, naming_profile(cfg, t, as_of, xv))
        lab = m.clusters(xv)
        z = m.transform(xv)
        rows.append({"variant": name, "inputs": feats, "silhouette": silhouette(cfg, z, lab),
                     "smallest_share": float(np.bincount(lab, minlength=cfg.models.who.k).min() / len(lab))})
        labels[name] = pd.Series(lab, index=xv.index)
    return rows, labels


def segment_profiles(cfg: Config, t: T.Tables, model: SegmentModel, x: pd.DataFrame) -> dict:
    """Average of each input per AI-based segment, plus age and RM coverage (observable, not inputs)."""
    as_of = T.latest_as_of(t)
    cu = t["customers"].set_index("customer_id").reindex(x.index)
    prof = naming_profile(cfg, t, as_of, x).assign(has_rm=cu["rm_id"].notna().astype(float).to_numpy())
    seg = model.segments(x)
    means = prof.groupby(seg).mean().reindex(cfg.taxonomy.segment_ids)
    return {"segments": cfg.taxonomy.segment_ids, "columns": list(means.columns),
            "values": means.round(4).to_numpy().tolist(), "overall": prof.mean().round(4).to_list()}


def who_checks(cfg: Config, t: T.Tables, gmm: SegmentModel, km: SegmentModel,
               log=print) -> tuple[dict, dict[str, pd.Series]]:
    as_of = T.latest_as_of(t)
    x = segment_features(cfg, t, as_of)
    who = cfg.models.who
    out = {"model": f"Gaussian mixture ({who.covariance_type} covariance, k = {who.k})", "as_of": str(as_of.date()),
           "customers": len(x), "features": list(x.columns), **_metrics(cfg, gmm, x)}
    log("  step 1: stability (refits at each of the last month ends)")
    out["stability"], out["stability_pairs"] = stability(cfg, t, "gaussian_mixture")
    base = _metrics(cfg, km, x)
    base["stability"], _ = stability(cfg, t, "kmeans")
    out["baseline"] = {"model": f"k-means (k = {who.k})", **base}
    out["membership_conf_mean"] = float(gmm.membership(x).max(axis=1).mean())

    compared = []
    z = gmm.transform(x)
    for cov in who.covariance_compared:
        m = make_model(cfg, "gaussian_mixture", cov).fit(z)
        lab = m.predict(z)
        compared.append({"covariance": cov, "silhouette": silhouette(cfg, z, lab), "bic": float(m.bic(z)),
                         "smallest_share": float(np.bincount(lab, minlength=who.k).min() / len(lab)),
                         "chosen": cov == who.covariance_type})
    out["covariance_compared"] = compared
    out["profiles"] = segment_profiles(cfg, t, gmm, x)
    log("  step 1: refits without some inputs (ablation)")
    out["variants"], labels = variants(cfg, t)
    return out, labels
