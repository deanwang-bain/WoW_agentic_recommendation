"""`wow train`, step 4: the type-preference model, then the rules and up to three L3 products per customer.

1. Take-ups outside WoW, each with the inputs at the month end before it (`features/preference.py`);
2. the same customer split as step 3 (`interest.holdout_share` held out); the preference model is fitted on
   the training customers' take-ups;
3. as of the last month end: every customer's type preference, then `rules/suitability.py` on the step 3
   matches: rule results, ordering, outcome, picks and L3 products, written to `fit` and `type_preference`.
The fitted model, the examples and the split go to `preference.joblib` for the checks.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import joblib
import pandas as pd

from wow_hp import contracts
from wow_hp.config import PRODUCT_TYPES, Config
from wow_hp.contracts.outputs import RUN
from wow_hp.features import tables as T
from wow_hp.features.preference import inputs_for, preference_inputs, takeup_examples
from wow_hp.models.common import models_dir
from wow_hp.models.preference import PreferenceModel, fit_preference
from wow_hp.models.train_matching import customer_split
from wow_hp.rules.suitability import RuleInputs, Shelf, fit_products

PREFERENCE = "preference.joblib"
STEP4 = ("customers", "profile_features", "concerns_rule", "holdings", "products_l2", "products_l3", "takeup")


def step3_matrices(matching: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Customers x L2: the step 3 score and rank."""
    return (matching.pivot(index="customer_id", columns="l2", values="score"),
            matching.pivot(index="customer_id", columns="l2", values="rank"))


def run_step_4(cfg: Config, t: T.Tables, as_of: pd.Timestamp, score: pd.DataFrame, rank: pd.DataFrame,
               model: PreferenceModel, ids: pd.Index | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(fit table, preference) for the customers in `ids` (default: everyone) at one month end."""
    inp = RuleInputs.at(t["customers"], t["concerns_rule"], as_of, ids)
    pref = model.predict(preference_inputs(cfg, t, as_of, inp.ids))
    shelf = Shelf.at(cfg, t["products_l2"], t["products_l3"], as_of)
    fit = fit_products(cfg, shelf, inp, score, rank, pref, model.base, as_of=as_of)
    return fit, pref


def train_step_4(cfg: Config, log: Callable[[str], None] = print) -> dict[str, Path]:
    t = T.load(cfg, list(STEP4))
    as_of = T.latest_as_of(t)
    log("Step 4, Which product fits: product-type preference")
    ex = takeup_examples(t)
    x = inputs_for(cfg, t, ex)
    split = customer_split(cfg, T.customer_ids(t))
    train = (split.reindex(ex["customer_id"]) == "train").to_numpy()
    model = fit_preference(cfg, x[train], ex.loc[train, "type"])
    log(f"  {len(ex):,} take-ups outside WoW, {train.sum():,} from training customers; most common type "
        f"{model.base.idxmax()} ({model.base.max():.0%})")

    log(f"  rules and picks as of {as_of.date()}")
    score, rank = step3_matrices(contracts.read("matching", run=RUN, cfg=cfg))
    fit, pref = run_step_4(cfg, t, as_of, score, rank, model)
    shares = pref.rename_axis("customer_id").reset_index().melt(id_vars="customer_id", var_name="type",
                                                                value_name="share")
    shares["type"] = pd.Categorical(shares["type"], categories=list(PRODUCT_TYPES))
    shares = shares.sort_values(["customer_id", "type"]).assign(as_of=as_of, type=lambda d: d["type"].astype(str))
    out = {"type_preference": contracts.write("type_preference", shares[["customer_id", "as_of", "type", "share"]],
                                              run=RUN, cfg=cfg),
           "fit": contracts.write("fit", fit, run=RUN, cfg=cfg)}
    picks = fit["pick"].notna()
    log(f"  {picks.groupby(fit['customer_id']).sum().mean():.2f} picks per customer; "
        + ", ".join(f"{k} {v:.0%}" for k, v in fit["outcome"].value_counts(normalize=True).items()))
    joblib.dump({"model": model, "examples": ex, "split": split, "as_of": as_of}, models_dir() / PREFERENCE)
    for name, path in out.items():
        log(f"  {name}: {path}")
    return out
