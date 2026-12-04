"""`wow train`, step 6: the push uplift model, the best maturity lead and every customer's next best action.

1. Decision-time inputs for every logged decision (`features/decisions.py`), using the step 5 stage model;
2. customers split (`action.holdout_share` held out for the checks); the T-learner (`models/uplift.py`)
   fitted on the training customers' randomized pushes;
3. the lead curve: the T-learner's mean uplift for the training customers' maturity reminders with the lead
   set to each day in `lead_bands`; the best band is where WoW times maturity reminders;
4. the next best action per customer at the start of the day after the last month end
   (`decision/next_action.py`), written to `next_actions`.
The model, the split, the lead curve and the best band go to `action.joblib` for the checks.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from wow_hp import contracts
from wow_hp.config import Config
from wow_hp.contracts.outputs import RUN
from wow_hp.decision.next_action import MODEL_OUTPUTS, TABLES, Band, next_actions
from wow_hp.features import tables as T
from wow_hp.features.decisions import anxiety_scores, decision_frame, design_matrix
from wow_hp.models.common import models_dir, seed_for
from wow_hp.models.train_stage import STAGE, load_store
from wow_hp.models.uplift import Uplift, fit_uplift, push_rows

ACTION = "action.joblib"
STEP6 = (*TABLES, "transactions")


def action_split(cfg: Config, ids: pd.Index) -> pd.Series:
    rng = np.random.default_rng(seed_for(cfg, "action.split"))
    test = rng.random(len(ids)) < cfg.models.action.holdout_share
    return pd.Series(np.where(test, "test", "train"), index=ids, name="split")


def maturity_pushes(frame: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """Maturity reminders sent as pushes (treated or holdout) with a matched maturity, at `rows`."""
    treated, control = push_rows(frame)
    return rows & (treated | control) & frame["maturity_reminder"].to_numpy() & frame["lead_days"].notna().to_numpy()


def lead_curve(cfg: Config, uplift: Uplift, frame: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    """Mean predicted uplift of the maturity reminders at `rows`, with the lead set to each day in the bands."""
    bands = cfg.models.action.lead_bands
    sel = maturity_pushes(frame, rows)
    x = design_matrix(cfg, frame[sel])
    out = []
    for lead in range(bands[0][0], bands[-1][1] + 1):
        x["lead_days"] = float(lead)
        out.append({"lead": lead, "uplift": float(uplift.uplift(x).mean()) if len(x) else float("nan")})
    curve = pd.DataFrame(out)
    curve["band"] = pd.cut(curve["lead"], [b[0] - 0.5 for b in bands] + [bands[-1][1] + 0.5],
                           labels=[f"{lo}–{hi}" for lo, hi in bands]).astype(str)
    return curve


def band_uplift(cfg: Config, curve: pd.DataFrame) -> pd.DataFrame:
    labels = [f"{lo}–{hi}" for lo, hi in cfg.models.action.lead_bands]
    g = curve.groupby("band")["uplift"].mean().reindex(labels)
    return pd.DataFrame({"band": labels, "lo": [b[0] for b in cfg.models.action.lead_bands],
                         "hi": [b[1] for b in cfg.models.action.lead_bands], "uplift": g.to_numpy()})


def best_band(cfg: Config, curve: pd.DataFrame) -> Band:
    b = band_uplift(cfg, curve)
    if b["uplift"].isna().all():
        raise ValueError("no maturity reminders to fit the lead curve on")
    top = b.iloc[int(np.nanargmax(b["uplift"].to_numpy()))]
    return Band(lo=int(top["lo"]), hi=int(top["hi"]))


def train_step_6(cfg: Config, log: Callable[[str], None] = print) -> dict[str, Path]:
    t = T.load(cfg, list(STEP6))
    out = {n: contracts.read(n, run=RUN, cfg=cfg) for n in MODEL_OUTPUTS}
    store, as_of = load_store(cfg, t)
    art5 = joblib.load(models_dir() / STAGE)
    if pd.Timestamp(art5["as_of"]) != as_of:
        raise ValueError("the stage model is from another run; run steps 1–5 first")
    log("Step 6, Next best action: T-learner uplift on randomized pushes, rules and templated wording")
    anxiety = anxiety_scores(cfg, store)
    frame = decision_frame(cfg, t, store, art5["model"], anxiety)
    split = action_split(cfg, store.ids)
    train = split.reindex(frame["customer_id"]).to_numpy() == "train"
    treated, control = push_rows(frame)
    log(f"  {len(frame):,} logged decisions; pushes on training customers: {int((train & treated).sum()):,} sent, "
        f"{int((train & control).sum()):,} held out; {int((split == 'test').sum()):,} customers held out for checks")
    uplift = fit_uplift(cfg, frame, train)
    curve = lead_curve(cfg, uplift, frame, train)
    band = best_band(cfg, curve)
    bands = band_uplift(cfg, curve)
    log("  maturity reminder uplift by lead: " + ", ".join(
        f"{r.band} days {100 * r.uplift:+.1f} pts" for r in bands.itertuples()) + f"; best {band.lo}–{band.hi}")
    nba = next_actions(cfg, t, out, anxiety[:, -1], uplift, band, as_of)
    path = contracts.write("next_actions", nba, run=RUN, cfg=cfg)
    log("  next best action: " + ", ".join(f"{k} {v:.0%}" for k, v in nba["action"].value_counts(normalize=True).items()))
    log("  channel: " + ", ".join(f"{k} {v:.0%}" for k, v in nba["channel"].value_counts(normalize=True).items())
        + f"; compliant {nba['compliant'].mean():.1%}, grounded {nba['grounded'].mean():.1%}")
    joblib.dump({"uplift": uplift, "split": split, "lead_curve": curve, "best_band": band, "as_of": as_of},
                models_dir() / ACTION)
    log(f"  next_actions: {path}")
    return {"next_actions": path}
