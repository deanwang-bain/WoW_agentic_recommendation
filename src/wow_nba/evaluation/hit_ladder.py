"""Hit ladder: engagement, interest, exposure hit (main KPI), quality, opt-out.

Measured only from observable tables, the way it would be measured live. An exposure hit is net
flow into the recommended exposure (look-through, any product, any channel) within the need's
window. A flow tagged with a `rec_id` is credited only to that recommendation, so one induced
trade is never counted for several overlapping decisions; untagged flows count for every decision
whose window covers them. RM bookings that carry the `rec_id` count up to
`windows_days.rm_attribution` even beyond that window. Two attribution variants are reported for P3: rec_id-only, and app last-touch
(what is left when RM bookings cannot be tied back).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_nba.config import Config
from wow_nba.features.state import lookthrough_matrix

FLOW_SIGN = {"buy": 1.0, "transfer_in": 1.0, "sell": -1.0, "transfer_out": -1.0, "maturity": 0.0}


def decision_windows(decisions: pd.DataFrame, cfg: Config) -> np.ndarray:
    w = cfg.policies.windows_days
    base = decisions["need"].map(lambda n: w[cfg.policies.need_windows[n]]).to_numpy(float)
    base = np.where(decisions["action"].to_numpy(str) == "link_accounts", w["link_accounts"], base)
    lead = decisions["lead_days"].to_numpy(float)
    return np.where(decisions["need"].to_numpy(str) == "maturity", np.nan_to_num(lead) + base, base)


def compute_outcomes(
    cfg: Config, decisions: pd.DataFrame, transactions: pd.DataFrame, sessions: pd.DataFrame,
    client_events: pd.DataFrame, products: pd.DataFrame, product_exposures: pd.DataFrame,
    exposure_ids: list[str], n_chunks: int = 8,
) -> pd.DataFrame:
    """One `outcomes` row per decision (contract `outcomes`)."""
    if decisions.empty:
        return pd.DataFrame()
    L = lookthrough_matrix(products, product_exposures, exposure_ids)
    pidx = {p: i for i, p in enumerate(products["product_id"])}
    eidx = {e: j for j, e in enumerate(exposure_ids)}
    w = cfg.policies.windows_days
    min_hit = cfg.policies.ranker.min_hit_sgd

    d = decisions[["rec_id", "client_id", "ts", "mode", "action", "exposure_id", "session_id"]].copy()
    d["W"] = decision_windows(decisions, cfg)
    d["e"] = d["exposure_id"].map(eidx).astype(int)
    d["end"] = d["ts"] + pd.to_timedelta(d["W"], unit="D")
    d["rm_end"] = d["ts"] + pd.to_timedelta(np.maximum(d["W"], w["rm_attribution"]), unit="D")
    t = transactions[["client_id", "product_id", "side", "amount_sgd", "channel", "ts", "rec_id"]].copy()
    t["p"] = t["product_id"].map(pidx).astype(int)
    t["sign"] = t["side"].map(FLOW_SIGN).astype(float)
    t = t[t["sign"] != 0]

    chunk = d["client_id"].str[-3:].astype(int) % n_chunks
    tchunk = t["client_id"].str[-3:].astype(int) % n_chunks
    parts = []
    for k in range(n_chunks):
        dk, tk = d[chunk == k], t[tchunk == k]
        m = dk.merge(tk, on="client_id", suffixes=("", "_t"))
        m = m[(m["ts_t"] > m["ts"]) & (m["ts_t"] <= m["rm_end"])]
        wgt = L[m["p"].to_numpy(int), m["e"].to_numpy(int)]
        m = m.assign(flow=m["sign"] * m["amount_sgd"] * wgt, wgt=wgt)
        m = m[m["wgt"] > 0]
        in_win = m["ts_t"] <= m["end"]
        own = m["rec_id_t"] == m["rec_id"]
        untagged = m["rec_id_t"].isna()
        own_rm = own & (m["channel"] == "rm")
        # A flow tagged with a rec_id belongs to that recommendation only; untagged flows (organic,
        # or bookings that lost their tag) count for every decision whose window covers them.
        m = m.assign(counted=(in_win & (own | untagged)) | own_rm)
        m["cflow"] = np.where(m["counted"], m["flow"], 0.0)
        m["pos"] = np.where(m["counted"] & (m["flow"] > 0), m["flow"], 0.0)
        m["rid_flow"] = np.where((m["rec_id_t"] == m["rec_id"]) & (m["flow"] > 0), m["flow"], 0.0)
        app_win = in_win & (m["channel"] == "app") & (m["ts_t"] <= m["ts"] + pd.Timedelta(days=7))
        m["app_flow"] = np.where(app_win, m["flow"], 0.0)
        m["rm_pos"] = np.where(m["channel"] == "rm", m["pos"], 0.0)
        g = m.groupby("rec_id").agg(net=("cflow", "sum"), pos=("pos", "sum"), rid=("rid_flow", "sum"),
                                    app=("app_flow", "sum"), rm_pos=("rm_pos", "sum"))
        parts.append(g)
    agg = pd.concat(parts) if parts else pd.DataFrame(columns=["net", "pos", "rid", "app", "rm_pos"])
    out = d[["rec_id"]].merge(agg, left_on="rec_id", right_index=True, how="left").fillna(0.0)
    hit = out["net"].to_numpy() >= min_hit
    channel = np.where(~hit, "none", np.where(out["rm_pos"] > 0.5 * out["pos"], "rm", "app"))

    # Engagement and interest from sessions.
    s = sessions[["session_id", "client_id", "start", "rec_id", "cta"]]
    opened = s.dropna(subset=["rec_id"]).drop_duplicates("rec_id").set_index("rec_id")
    eng = d["rec_id"].map(opened["cta"]).notna().to_numpy().copy()
    interested = d["rec_id"].map(opened["cta"]).isin(["options", "rm_call"]).to_numpy().copy()
    conv = d["mode"].to_numpy(str) == "conversation"
    if conv.any():
        sc = s.set_index("session_id")["cta"]
        conv_cta = d.loc[conv, "session_id"].map(sc)
        interested[conv] = conv_cta.isin(["options", "rm_call"]).to_numpy()
        follow = _followup(d[conv], s)
        eng[conv] = follow | interested[conv]

    # Quality and opt-out from client events and later sells.
    ce = client_events[client_events["type"].isin(["complaint", "opt_out"])][["client_id", "type", "ts"]]
    comp = _event_within(d, ce[ce["type"] == "complaint"], w["quality"])
    opt = _event_within(d, ce[ce["type"] == "opt_out"], 7) & (d["mode"].to_numpy(str) == "event")
    early = _early_redemption(d, t, L, w["quality"], out["pos"].to_numpy(float))
    quality = np.where(hit, ~comp & ~early, np.nan)

    return pd.DataFrame({
        "rec_id": d["rec_id"].to_numpy(), "engaged": eng, "interested": interested,
        "exposure_hit": hit, "hit_channel": channel, "hit_value": np.maximum(out["pos"].to_numpy(), 0.0),
        "quality_ok": pd.array([None if np.isnan(q) else bool(q) for q in quality], dtype="boolean"),
        "opt_out": opt, "hit_rec_id": out["rid"].to_numpy() >= min_hit,
        "hit_app_last_touch": out["app"].to_numpy() >= min_hit, "window_days": d["W"].astype(int).to_numpy(),
    })


def _followup(d: pd.DataFrame, s: pd.DataFrame) -> np.ndarray:
    m = d[["rec_id", "client_id", "ts", "session_id"]].merge(
        s[["client_id", "start", "session_id"]], on="client_id", suffixes=("", "_s"))
    m = m[(m["start"] > m["ts"]) & (m["start"] <= m["ts"] + pd.Timedelta(days=1))
          & (m["session_id_s"] != m["session_id"])]
    return d["rec_id"].isin(set(m["rec_id"])).to_numpy()


def _event_within(d: pd.DataFrame, ev: pd.DataFrame, days: int) -> np.ndarray:
    if ev.empty:
        return np.zeros(len(d), dtype=bool)
    m = d[["rec_id", "client_id", "ts"]].merge(ev[["client_id", "ts"]], on="client_id", suffixes=("", "_e"))
    m = m[(m["ts_e"] >= m["ts"].dt.normalize()) & (m["ts_e"] <= m["ts"] + pd.Timedelta(days=days))]
    return d["rec_id"].isin(set(m["rec_id"])).to_numpy()


def _early_redemption(d: pd.DataFrame, t: pd.DataFrame, L: np.ndarray, days: int,
                      pos: np.ndarray) -> np.ndarray:
    """The hit was reversed: sells of the recommended exposure within the quality window after the
    decision exceed half the inflow that made the hit. Selling a little of an older holding in
    the same exposure is not an early redemption of what the recommendation bought."""
    sells = t[t["side"] == "sell"]
    if sells.empty:
        return np.zeros(len(d), dtype=bool)
    m = d[["rec_id", "client_id", "ts", "e", "W"]].merge(sells[["client_id", "ts", "p", "amount_sgd"]],
                                                         on="client_id", suffixes=("", "_t"))
    m = m[(m["ts_t"] > m["ts"]) & (m["ts_t"] <= m["ts"] + pd.Timedelta(days=days))]
    wgt = L[m["p"].to_numpy(int), m["e"].to_numpy(int)]
    m = m.assign(out=m["amount_sgd"].to_numpy(float) * wgt)[wgt > 0]
    sold = m.groupby("rec_id")["out"].sum()
    s = d["rec_id"].map(sold).fillna(0.0).to_numpy(float)
    return s > 0.5 * np.maximum(pos, 1.0)


def complete_window(decisions: pd.DataFrame, outcomes: pd.DataFrame, data_end: pd.Timestamp) -> np.ndarray:
    """True where the outcome window closed before the data ends (no censoring)."""
    w = outcomes.set_index("rec_id").loc[decisions["rec_id"], "window_days"].to_numpy()
    return (decisions["ts"] + pd.to_timedelta(w, unit="D")).to_numpy() <= np.datetime64(data_end)
