"""Decision-time inputs for step 6, Next best action, from observable tables only: what WoW knew when each
logged decision was made.

- **Anxiety score** (`anxiety_scores`): the chance the customer is worried, from their alerts opened and
  questions about why a holding moved in the last `window_days`, against their own usual rate over the
  `baseline_days` before. Two Poisson rates, usual and `lift` times usual, with a prior: a rule a bank can
  read, not a model fitted to labels. The cooling-off rule compares it with `pushes.cooling_off_anxiety`.
- **Maturity lead**: days from a maturity reminder to the maturity it reminds of (the next `maturity`
  transaction of that customer and L2 product). Maturity reminders are the money-moving nudges to execute.
- **Stage**: the stage model's probabilities at the start of the decision's day (filtered to the day before).
- **Pushes already delivered** to the customer earlier that week (weeks run Monday to Sunday).
- **Who the customer is and how they behave**, at the month end before the decision.
All scores are as of the start of the decision's day, so nothing from the day itself or later is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from wow_hp.config import PRODUCT_TYPES, Config
from wow_hp.contracts.schemas import ACTIONS
from wow_hp.features import tables as T
from wow_hp.features.events import EventStore
from wow_hp.models.stage import BLOCK, StageModel, forward

WEEK_ORIGIN = pd.Timestamp("1970-01-05")  # a Monday
MATURITY_MATCH_DAYS = 60
BEHAVIOUR = ["self_direction_share", "trades_per_month", "app_sessions_week", "rm_contacts_month", "held_away_share"]


def anxiety_scores(cfg: Config, store: EventStore) -> np.ndarray:
    """Customers x (days + 1): the anxiety score at the start of each day, from the days before it. The last
    column is the start of the day after the last day: what WoW knows when it decides the next best action."""
    ac = cfg.models.action.anxiety
    codes = [store.events.index(e) for e in ac.events]
    sel = np.isin(store.code, codes)
    n, d = len(store.ids), len(store.days)
    worry = np.zeros((n, d))
    np.add.at(worry, (store.cust[sel], store.day[sel]), 1)
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(worry, axis=1)], axis=1)  # cum[:, t] = days before t
    t = np.arange(d + 1)
    w0 = np.maximum(t - ac.window_days, 0)
    b0 = np.maximum(w0 - ac.baseline_days, 0)
    recent, t_recent = cum[:, t] - cum[:, w0], (t - w0)[None, :]
    usual = (cum[:, w0] - cum[:, b0] + 1) / ((w0 - b0)[None, :] + 1)  # per day, smoothed
    log_lr = recent * np.log(ac.lift) - (ac.lift - 1) * usual * t_recent
    return expit(np.log(ac.prior / (1 - ac.prior)) + log_lr).astype(np.float32)


def week_number(ts: pd.Series | np.ndarray) -> np.ndarray:
    return np.asarray((pd.to_datetime(ts) - WEEK_ORIGIN) // pd.Timedelta(days=7), dtype=np.int64)


def is_maturity_reminder(decisions: pd.DataFrame) -> np.ndarray:
    return ((decisions["trigger_type"] == "money_moving") & (decisions["action"] == "nudge_to_execute")
            & decisions["l2"].notna()).to_numpy()


def maturity_lead(decisions: pd.DataFrame, transactions: pd.DataFrame) -> np.ndarray:
    """Days from each maturity reminder to its maturity (NaN for other decisions or no maturity found)."""
    out = np.full(len(decisions), np.nan)
    sel = np.flatnonzero(is_maturity_reminder(decisions))
    if not len(sel):
        return out
    left = decisions.iloc[sel][["customer_id", "l2", "ts"]].assign(i=sel)
    left["l2"] = left["l2"].astype(str)
    mt = transactions[transactions["side"] == "maturity"][["customer_id", "l2", "ts"]].rename(columns={"ts": "mat_ts"})
    mt = mt.assign(l2=mt["l2"].astype(str)).sort_values("mat_ts")
    m = pd.merge_asof(left.sort_values("ts"), mt, left_on="ts", right_on="mat_ts", by=["customer_id", "l2"],
                      direction="forward", tolerance=pd.Timedelta(days=MATURITY_MATCH_DAYS))
    out[m["i"].to_numpy()] = ((m["mat_ts"] - m["ts"]).dt.total_seconds() / 86400).to_numpy()
    return out


def pushes_before_in_week(decisions: pd.DataFrame) -> np.ndarray:
    """Pushes delivered to the customer earlier in the same week (before each decision)."""
    d = decisions.assign(week=week_number(decisions["ts"]), i=np.arange(len(decisions)),
                         push=((decisions["channel"] == "push") & decisions["delivered"]).astype(int))
    d = d.sort_values(["customer_id", "week", "ts", "i"], kind="stable")
    before = d.groupby(["customer_id", "week"], sort=False)["push"].cumsum() - d["push"]
    out = np.zeros(len(decisions), dtype=np.int64)
    out[d["i"].to_numpy()] = before.to_numpy()
    return out


def day_index(store: EventStore, ts: pd.Series | np.ndarray) -> np.ndarray:
    day = (pd.to_datetime(ts).to_numpy(dtype="datetime64[ns]").astype("datetime64[D]")
           - store.days[0].to_datetime64().astype("datetime64[D]")).astype(np.int64)
    return np.clip(day, 0, len(store.days) - 1)


def stage_at(model: StageModel, store: EventStore, rows: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Stage probabilities at the start of each (customer row, day): forward-filtered to the day before."""
    out = np.zeros((len(rows), len(model.stages)))
    h = model.hmm
    order = np.argsort(rows, kind="stable")
    uniq = np.unique(rows)
    for lo in range(0, len(uniq), BLOCK):
        block = uniq[lo: lo + BLOCK]
        prior, _, _ = forward(h.startprob_, h.transmat_, h.emissionprob_, h.rate_, store.counts(block),
                              store.sessions[block], store.base[block])
        pos = order[np.searchsorted(rows[order], block[0]): np.searchsorted(rows[order], block[-1], side="right")]
        local = np.searchsorted(block, rows[pos])
        out[pos] = prior[local, days[pos]]
    return out / out.sum(axis=1, keepdims=True)


def customer_inputs(t: T.Tables, ids: pd.Index, ts: pd.Series) -> pd.DataFrame:
    """Who the customer is and how they behave, at the month end before each timestamp (one row per ts)."""
    c = t["customers"].set_index("customer_id").reindex(ids)
    pf = t["profile_features"][["customer_id", "as_of", *BEHAVIOUR]].sort_values("as_of")
    day = pd.to_datetime(ts).dt.normalize().to_numpy()
    q = pd.DataFrame({"customer_id": ids.to_numpy(), "day": day, "i": np.arange(len(ids))})
    m = pd.merge_asof(q.sort_values("day"), pf, left_on="day", right_on="as_of", by="customer_id",
                      direction="backward", allow_exact_matches=False)  # month ends strictly before the day
    m = m.sort_values("i")
    out = m[BEHAVIOUR].reset_index(drop=True)
    when = pd.to_datetime(ts).reset_index(drop=True)
    out["tier"] = c["tier"].to_numpy()
    out["age"] = (when.dt.year - c["birth_year"].to_numpy()).to_numpy()
    out["has_rm"] = c["rm_id"].notna().to_numpy()
    out["cka_passed"] = c["cka_passed"].to_numpy(dtype=bool)
    out["risk_profile"] = c["risk_profile"].to_numpy()
    out["consent_data_sharing"] = c["consent_data_sharing"].to_numpy(dtype=bool)
    return out


def decision_frame(cfg: Config, t: T.Tables, store: EventStore, model: StageModel,
                   anxiety: np.ndarray | None = None) -> pd.DataFrame:
    """Logged decisions with their outcomes and every decision-time input."""
    d = t["decisions"].merge(t["outcomes"].drop(columns="customer_id"), on="tracking_id", how="left",
                             validate="one_to_one").reset_index(drop=True)
    l2 = t["products_l2"].set_index("l2")
    rows = store.rows(pd.Index(d["customer_id"]))
    days = day_index(store, d["ts"])
    anxiety = anxiety_scores(cfg, store) if anxiety is None else anxiety
    stage = stage_at(model, store, rows, days)
    cust = customer_inputs(t, pd.Index(d["customer_id"]), d["ts"])
    l2_known = d["l2"].astype(object).where(d["l2"].notna(), None)
    out = d.assign(
        maturity_reminder=is_maturity_reminder(d),
        lead_days=maturity_lead(d, t["transactions"]),
        pushes_before_in_week=pushes_before_in_week(d),
        product_type=l2_known.map(l2["type"]).fillna("none").astype(str),
        complex=l2_known.map(l2["complex"]).astype("boolean").fillna(False).to_numpy(dtype=bool),
        house_view_uw=(l2_known.map(l2["house_view"]) == "UW").to_numpy(),
        rule_stage=d["stage"].astype(str),
        anxiety=anxiety[rows, days],
        week=week_number(d["ts"]),
        **{f"p_{s}": stage[:, i] for i, s in enumerate(model.stages)},
    )
    out["trigger_type"] = out["trigger_type"].astype(object).fillna("in_app").astype(str)
    return pd.concat([out.reset_index(drop=True), cust], axis=1)


def design_matrix(cfg: Config, frame: pd.DataFrame) -> pd.DataFrame:
    """The uplift inputs as numbers: categories one-hot over fixed lists, so columns never depend on the data."""
    feats = cfg.models.action.uplift_features
    cats = {"action": list(ACTIONS), "trigger_type": [*cfg.taxonomy.trigger_types, "in_app"],
            "product_type": [*PRODUCT_TYPES, "none"], "rule_stage": cfg.taxonomy.stage_ids,
            "tier": list(cfg.world.customers.tiers)}
    cols = {}
    for f in feats:
        if f in cats:
            v = frame[f].astype(str).to_numpy()
            for c in cats[f]:
                cols[f"{f}={c}"] = (v == c).astype(float)
        else:
            cols[f] = pd.to_numeric(frame[f], errors="coerce").astype(float).to_numpy()
    return pd.DataFrame(cols, index=frame.index)
