"""Client behaviour features over a lookback window, computed from contract tables only.

`client_features(..., as_of)` uses data strictly before `as_of`, so features attached to a
decision never see its outcome. The history pipeline computes them weekly (the overnight batch).

Windows: session and language features use 90 days, as the design specifies. Trade-channel features
use 365 days because the low-frequency segments (BD, PR) trade only a handful of times a year, so a
90-day trade count is mostly zeros and cannot separate them (ARI rose from 0.41 to 0.58 on the dev
world). `holding_risk` is the risk of the *invested* book (cash deposits excluded), so a cash-heavy
client is not mistaken for a low-risk-preference client.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEG_FEATURES = [  # the 8 behaviour features used by segmentation
    "app_trade_share", "log_trades_pw", "log_sessions_pw", "neg_share",
    "why_hv_share", "rm_share", "holding_risk", "cash_share",
]
EXTRA_FEATURES = ["push_open_rate", "yield_wrapper_share", "n_positions", "log_aum", "transfers_in_90d",
                  "transfers_out_90d", "inflow_to_aum", "ha_heuristic"]
CLIENT_FEATURES = SEG_FEATURES + EXTRA_FEATURES
DECLARED_MID = np.array([120_000, 350_000, 750_000, 2_000_000, 5_000_000], dtype=float)


def client_features(
    clients: pd.DataFrame, as_of: pd.Timestamp, transactions: pd.DataFrame, sessions: pd.DataFrame,
    decisions: pd.DataFrame, utter_pred: pd.DataFrame, holdings: pd.DataFrame, products: pd.DataFrame,
    exposures: pd.DataFrame, product_exposures: pd.DataFrame, lookback_days: int = 90,
    trade_lookback_days: int = 365,
) -> pd.DataFrame:
    """One row per client (indexed by client_id) with CLIENT_FEATURES."""
    lo = as_of - pd.Timedelta(days=lookback_days)
    weeks = lookback_days / 7
    ids = clients["client_id"]
    f = pd.DataFrame(index=pd.Index(ids, name="client_id"))

    t_lo = as_of - pd.Timedelta(days=trade_lookback_days)
    t_start = max(t_lo, transactions["ts"].min()) if len(transactions) else t_lo
    t_weeks = max((as_of - t_start).days / 7, 1.0)
    tx_long = transactions[(transactions["ts"] >= t_lo) & (transactions["ts"] < as_of)]
    trades_long = tx_long[tx_long["side"].isin(["buy", "sell"])]
    n_tr_long = trades_long.groupby("client_id").size().reindex(ids).fillna(0)
    n_app = trades_long[trades_long["channel"] == "app"].groupby("client_id").size().reindex(ids).fillna(0)
    f["app_trade_share"] = ((n_app + 0.5) / (n_tr_long + 1)).to_numpy()
    f["log_trades_pw"] = np.log1p(n_tr_long.to_numpy() / t_weeks)

    tx = transactions[(transactions["ts"] >= lo) & (transactions["ts"] < as_of)]
    trades = tx[tx["side"].isin(["buy", "sell"])]
    n_tr = trades.groupby("client_id").size()
    tin = tx[tx["side"] == "transfer_in"].groupby("client_id")["amount_sgd"].agg(["size", "sum"])
    tout = tx[tx["side"] == "transfer_out"].groupby("client_id").size()
    f["transfers_in_90d"] = tin["size"].reindex(ids).fillna(0).to_numpy()
    f["transfers_out_90d"] = tout.reindex(ids).fillna(0).to_numpy()

    se = sessions[(sessions["start"] >= lo) & (sessions["start"] < as_of)]
    n_se = se.groupby("client_id").size().reindex(ids).fillna(0)
    f["log_sessions_pw"] = np.log1p(n_se.to_numpy() / weeks)
    n_push_se = se[se["triggered_by"] == "push"].groupby("client_id").size().reindex(ids).fillna(0)
    dl = decisions[(decisions["ts"] >= lo) & (decisions["ts"] < as_of) & decisions["delivered"]
                   & (decisions["mode"] == "event")]
    n_push = dl.groupby("client_id").size().reindex(ids).fillna(0)
    f["push_open_rate"] = ((n_push_se + 0.5) / (n_push + 2)).to_numpy()
    rm_cta = se[se["cta"] == "rm_call"].groupby("client_id").size().reindex(ids).fillna(0)

    up = utter_pred.merge(se[["session_id", "client_id"]], on="session_id")
    n_u = up.groupby("client_id").size().reindex(ids).fillna(0)
    why = up[up["intent_pred"].isin(["why_move", "house_view"])].groupby("client_id").size().reindex(ids).fillna(0)
    rmq = up[up["intent_pred"] == "request_rm"].groupby("client_id").size().reindex(ids).fillna(0)
    neg = up.groupby("client_id")["p_neg"].sum().reindex(ids).fillna(0)
    f["why_hv_share"] = ((why + 0.2) / (n_u + 1)).to_numpy()
    rm_tr = trades[trades["channel"] == "rm"].groupby("client_id").size().reindex(ids).fillna(0)
    f["rm_share"] = ((rmq + rm_cta + rm_tr + 0.2) / (n_u + n_se + n_tr.reindex(ids).fillna(0) + 1)).to_numpy()
    f["neg_share"] = ((neg + 0.2) / (n_u + 1)).to_numpy()

    hd = holdings[holdings["date"] < as_of]
    if len(hd):
        hd = hd[hd["date"] == hd["date"].max()]
    pr = products.set_index("product_id")
    hd = hd.assign(risk=hd["product_id"].map(pr["risk_rating"]).astype(float),
                   value_sgd=hd["value_sgd"].astype(float), wrapper=hd["product_id"].map(pr["wrapper"]),
                   expo=hd["product_id"].map(pr["primary_exposure"]))
    cash_exp = set(exposures.loc[exposures["asset_class"] == "cash", "exposure_id"])
    hd = hd.assign(is_cash=hd["expo"].isin(cash_exp) & (hd["wrapper"] == "deposit"),
                   is_yield=hd["wrapper"].isin(["structured_note", "dci"]))
    g = hd.groupby("client_id")
    aum = g["value_sgd"].sum().reindex(ids).fillna(0)
    inv = hd[~hd["is_cash"]]
    inv_aum = inv.groupby("client_id")["value_sgd"].sum().reindex(ids).fillna(0)
    rv = (inv["risk"] * inv["value_sgd"]).groupby(inv["client_id"]).sum().reindex(ids).fillna(0)
    f["holding_risk"] = np.where(inv_aum > 0, rv / inv_aum.clip(lower=1), 2.0)
    cash = hd[hd["is_cash"]].groupby("client_id")["value_sgd"].sum().reindex(ids).fillna(0)
    yv = hd[hd["is_yield"]].groupby("client_id")["value_sgd"].sum().reindex(ids).fillna(0)
    f["cash_share"] = np.where(aum > 0, cash / aum.clip(lower=1), 1.0)
    f["yield_wrapper_share"] = np.where(aum > 0, yv / aum.clip(lower=1), 0.0)
    f["n_positions"] = g.size().reindex(ids).fillna(0).to_numpy()
    f["log_aum"] = np.log1p(aum.to_numpy())
    f["inflow_to_aum"] = (tin["sum"].reindex(ids).fillna(0) / aum.clip(lower=1000)).to_numpy()
    declared = DECLARED_MID[clients.set_index("client_id").loc[ids, "declared_wealth_band"].to_numpy(int)]
    f["ha_heuristic"] = np.clip(1 - aum.to_numpy() / declared, 0, 0.99)
    return f.astype(float)


def weekly_client_features(
    clients: pd.DataFrame, start: pd.Timestamp, n_weeks: int, tables: dict[str, pd.DataFrame],
    utter_pred: pd.DataFrame, log=None,  # noqa: ANN001
) -> pd.DataFrame:
    """Features as of the start of every week (the overnight batch, refreshed weekly)."""
    out = []
    for w in range(n_weeks):
        as_of = start + pd.Timedelta(weeks=w)
        f = client_features(clients, as_of, tables["transactions"], tables["sessions"], tables["decisions"],
                            utter_pred, tables["holdings"], tables["products"], tables["exposures"],
                            tables["product_exposures"])
        f["week"] = w
        out.append(f.reset_index())
        if log and w % 13 == 0:
            log(f"  client features week {w}")
    return pd.concat(out, ignore_index=True)
