"""Outcomes of logged decisions: what happened in each decision's window, whether WoW caused it or not.

`booked` is the booking that carries the decision's tracking ID, or else an organic booking (one with no
tracking ID) that matches the decision within its window: the same product for product decisions, any take-up
for the others, and the reinvestment itself for maturity reminders. A booking caused by another WoW decision
counts only for that decision. Holdout and undelivered
decisions get the same measure, so delivered minus holdout is the effect of WoW. Bookings caused by WoW
carry the decision's tracking ID; organic ones do not. When a booking carries the decision's tracking ID, it is
the one recorded (channel, days, early redemption), even if it came after the window: attribution follows the
tracking ID, not the channel or the lag (E9).
Windows that run past the end of the history are censored: what had not happened by then counts as not booked.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def outcomes(decisions: pd.DataFrame, takeup: pd.DataFrame, maturity: pd.DataFrame,
             customer_ids: np.ndarray) -> pd.DataFrame:
    d = decisions.reset_index(drop=True)
    k = len(d)
    booked = np.zeros(k, dtype=bool)
    channel = np.full(k, None, dtype=object)
    days = np.full(k, np.nan)
    early = pd.array([pd.NA] * k, dtype="boolean")

    mrow = d["mrow"].to_numpy()
    is_mat = mrow >= 0
    if is_mat.any():
        r = maturity.iloc[mrow[is_mat]]
        re = r["reinvested"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        booked[is_mat] = re
        channel[is_mat] = np.where(re, r["reinvest_channel"].to_numpy(dtype=object), None)
        lag = (pd.to_datetime(r["maturity_ts"]).to_numpy() - d["ts"].to_numpy()[is_mat]) / np.timedelta64(1, "D")
        days[is_mat] = np.where(re, np.floor(lag), np.nan)

    if len(takeup):
        organic = takeup[takeup["tracking_id"].isna()]
        t = organic[["cust", "l2", "ts", "channel", "held_90d"]].rename(
            columns={"ts": "t_ts", "channel": "t_channel"}).sort_values("t_ts")
        t["l2"] = t["l2"].astype(object)
        has_l2 = d["l2"].notna().to_numpy() & ~is_mat & d["action"].isin(["show_products", "rm_handoff"]).to_numpy()
        other = ~is_mat & ~has_l2
        for flag, by in ((has_l2, ["cust", "l2"]), (other, ["cust"])):
            for wd in np.unique(d.loc[flag, "window_days"]):
                sel = np.flatnonzero(flag & (d["window_days"].to_numpy() == wd))
                left = d.iloc[sel][["cust", "l2", "ts"]].assign(i=sel)
                left["l2"] = left["l2"].astype(object)
                left = left.sort_values("ts")
                right = t if by == ["cust", "l2"] else t.drop(columns="l2")
                m = pd.merge_asof(left if by == ["cust", "l2"] else left.drop(columns="l2"), right, left_on="ts",
                                  right_on="t_ts", by=by, direction="forward", allow_exact_matches=False,
                                  tolerance=pd.Timedelta(days=int(wd)))
                hit = m["t_ts"].notna().to_numpy()
                i = m["i"].to_numpy()[hit]
                booked[i] = True
                channel[i] = m["t_channel"].to_numpy(dtype=object)[hit]
                days[i] = np.floor((m["t_ts"].to_numpy()[hit] - m["ts"].to_numpy()[hit]) / np.timedelta64(1, "D"))
                if by == ["cust", "l2"]:
                    held = m["held_90d"].astype("boolean").to_numpy()[hit]
                    early[i] = ~pd.array(held, dtype="boolean")

        # The booking that carries the decision's tracking ID, where there is one.
        tracked = takeup[takeup["tracking_id"].notna()].drop_duplicates("tracking_id").set_index("tracking_id")
        pos = tracked.index.get_indexer(d["tracking_id"].to_numpy(dtype=object))
        own = (pos >= 0) & ~is_mat
        if own.any():
            r = tracked.iloc[pos[own]]
            booked[own] = True
            channel[own] = r["channel"].to_numpy(dtype=object)
            days[own] = np.floor((r["ts"].to_numpy() - d["ts"].to_numpy()[own]) / np.timedelta64(1, "D"))
            product = own & d["l2"].notna().to_numpy() & d["action"].isin(["show_products", "rm_handoff"]).to_numpy()
            early[product] = ~r["held_90d"].astype("boolean").array[product[own]]

    return pd.DataFrame({
        "tracking_id": d["tracking_id"].to_numpy(dtype=object),
        "customer_id": customer_ids[d["cust"].to_numpy()],
        "window_days": d["window_days"].to_numpy(dtype=int),
        "opened": d["opened"].to_numpy(dtype=bool),
        "engaged": d["engaged"].to_numpy(dtype=bool),
        "booked": booked,
        "booked_channel": channel,
        "days_to_booking": pd.array(np.where(np.isnan(days), pd.NA, days), dtype="Int64"),
        "opted_out": d["opted_out"].to_numpy(dtype=bool),
        "early_redemption": early,
    })
