"""Keyword text features (`models.yaml: matters.text_features: keyword_fallback`).

Reads what customers typed to the avatar (`app_events.text`) and what RMs wrote (`rm_notes.text`) over
`matters.text_window_days`, and counts matches of each concern's keyword pattern (`matters.keywords`).
The optional language-model path (`genai.yaml`) would replace `match_texts`; the outputs stay the same.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.features.tables import Tables, window_end

SOURCES = ("avatar", "rm_note")
VOLUME_COLUMNS = tuple(f"n_{s}" for s in SOURCES)  # how much each customer said, how often the RM wrote


def texts_in_window(cfg: Config, t: Tables, as_of: pd.Timestamp) -> pd.DataFrame:
    """customer_id, ts, source (avatar or rm_note), text: everything said or written in the window."""
    end = window_end(as_of)
    start = end - pd.Timedelta(days=cfg.models.matters.text_window_days)
    ev = t["app_events"]
    av = ev.loc[ev["text"].notna() & (ev["channel"] == "avatar"), ["customer_id", "ts", "text"]].assign(source="avatar")
    notes = t["rm_notes"][["customer_id", "ts", "text"]].assign(source="rm_note")
    both = pd.concat([av, notes], ignore_index=True)
    return both[(both["ts"] >= start) & (both["ts"] < end)].reset_index(drop=True)


def match_texts(cfg: Config, texts: pd.Series) -> pd.DataFrame:
    """One boolean column per concern: does the text match the concern's keywords? Unique texts once."""
    uniq = pd.Series(texts.unique())
    hits = {c: uniq.str.contains(re.compile(p, re.IGNORECASE), regex=True).to_numpy(dtype=bool)
            for c, p in cfg.models.matters.keywords.items()}
    table = pd.DataFrame(hits, index=uniq.to_numpy())
    return table.reindex(texts.to_numpy()).set_axis(texts.index)


def mentions(cfg: Config, t: Tables, as_of: pd.Timestamp, ids: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(counts, evidence): keyword matches per customer and concern, and the latest matching text."""
    tx = texts_in_window(cfg, t, as_of)
    hit = match_texts(cfg, tx["text"])
    concerns = list(cfg.models.matters.keywords)
    counts = hit.groupby(tx["customer_id"]).sum().reindex(index=ids, columns=concerns).fillna(0).astype(int)
    order = np.argsort(tx["ts"].to_numpy(), kind="stable")
    tx, hit = tx.iloc[order], hit.iloc[order]
    evidence = pd.DataFrame(index=ids, columns=concerns, dtype=object)
    for c in concerns:
        latest = tx.loc[hit[c].to_numpy(), ["customer_id", "source", "text"]].groupby("customer_id").last()
        said = np.where(latest["source"] == "avatar", "Asked the avatar: ", "RM note: ")
        evidence[c] = pd.Series(said + ("“" + latest["text"] + "”").to_numpy(dtype=object),
                                index=latest.index).reindex(ids)
    return counts, evidence


def text_volume(cfg: Config, t: Tables, as_of: pd.Timestamp, ids: pd.Index) -> pd.DataFrame:
    """How much each customer said and how often their RM wrote: context for the mention counts."""
    tx = texts_in_window(cfg, t, as_of)
    n = tx.groupby(["customer_id", "source"]).size().unstack(fill_value=0)
    return n.reindex(index=ids, columns=list(SOURCES)).fillna(0).astype(int).add_prefix("n_")
