"""Product shelf: evergreen products per exposure and wrapper, plus weekly structured-note churn.

Exposures are stable; products churn. Notes sit on the shelf for an offer window, then are held
to maturity; bonds have fixed maturities and are replaced when they mature. Names are synthetic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_nba.config import Config

PRE_HISTORY_DAYS = 400  # notes launched before day 0 so the initial book has live maturities
LABEL = {
    "deposit": "Deposit", "bond": "Bond", "unit_trust": "Fund", "etf": "Tracker",
    "listed_stock": "Share", "structured_note": "Note", "dci": "DCI", "metal_account": "Metal Acct",
}
MIN_TICKET = {
    "deposit": 1_000.0, "bond": 10_000.0, "unit_trust": 1_000.0, "etf": 1_000.0,
    "listed_stock": 1_000.0, "structured_note": 20_000.0, "dci": 20_000.0, "metal_account": 1_000.0,
}
BOND_TENOR_YEARS = {"short": (0.3, 3.0), "mid": (2.0, 7.0), "long": (7.0, 15.0), None: (1.0, 5.0)}


@dataclass
class Shelf:
    products: pd.DataFrame
    product_exposures: pd.DataFrame
    lookthrough: np.ndarray  # n_products x n_exposures
    wrapper_idx: np.ndarray  # n_products
    wrappers: list[str]
    launch_day: np.ndarray
    expiry_day: np.ndarray  # shelf end (inclusive), large if evergreen
    maturity_day: np.ndarray  # fixed maturity for bonds and notes; -1 if none
    tenor_days: np.ndarray  # NaN if none
    primary_idx: np.ndarray
    requires_cka: np.ndarray
    house_preferred: np.ndarray
    risk: np.ndarray
    min_ticket: np.ndarray
    margin_bps: np.ndarray
    savings_sgd: int  # the SGD savings account product (cash)

    def live(self, day: int) -> np.ndarray:
        return (self.launch_day <= day) & (self.expiry_day >= day)


def make_shelf(cfg: Config, rng: np.random.Generator, n_days: int) -> Shelf:
    exps = cfg.exposures.exposures
    eidx = {e.id: i for i, e in enumerate(exps)}
    wcfg = cfg.exposures.wrappers
    start = pd.Timestamp(cfg.world.calendar.start)
    rows: list[dict] = []
    lt: list[tuple[int, int, float]] = []

    def add(wrapper: str, exp_id: str, name: str, launch: int, expiry: int | None,
            tenor: float | None, maturity: int | None, secondary: str | None = None) -> None:
        e = exps[eidx[exp_id]]
        risk = e.risk + (1 if wrapper in ("structured_note", "dci", "listed_stock") else 0)
        pid = len(rows)
        rows.append(
            {
                "pid": pid, "name": name, "wrapper": wrapper, "primary_exposure": exp_id,
                "risk_rating": int(min(5, risk)), "requires_cka": wcfg[wrapper].requires_cka,
                "tenor_days": tenor, "currency": e.currency if e.currency != "LCL" else "USD",
                "min_ticket_sgd": MIN_TICKET[wrapper],
                "margin_bps": round(wcfg[wrapper].margin_bps * float(rng.uniform(0.8, 1.2)), 1),
                "house_preferred": bool(rng.random() < cfg.world.shelf.house_preferred_share),
                "launch_day": launch, "expiry_day": expiry, "maturity_day": maturity,
            }
        )
        if secondary is None:
            lt.append((pid, eidx[exp_id], 1.0))
        else:
            w = float(np.round(rng.uniform(0.65, 0.85), 2))
            lt.append((pid, eidx[exp_id], w))
            lt.append((pid, eidx[secondary], round(1.0 - w, 2)))

    evergreen = -3 * 365
    # Base counts, scaled to the live target below.
    base_n = {"bond": 5, "unit_trust": 3, "etf": 2, "listed_stock": 6}
    offer_days = cfg.world.shelf.note_offer_weeks * 7
    live_notes = cfg.world.shelf.structured_note_launches_per_week * offer_days / 7
    fixed = 0
    scalable = 0
    for e in exps:
        for wname in e.wrappers:
            if wname in base_n:
                scalable += base_n[wname]
            elif wname == "deposit":
                fixed += 4 if e.asset_class == "cash" else 2
            elif wname in ("dci", "metal_account"):
                fixed += 1
    scale = max(0.5, (cfg.world.shelf.live_products_target - fixed - live_notes) / scalable)

    for e in exps:
        same_class = [x.id for x in exps if x.asset_class == e.asset_class and x.id != e.id]
        for wname in e.wrappers:
            if wname == "deposit":
                if e.asset_class == "cash":
                    add("deposit", e.id, f"{e.currency} Savings", evergreen, None, None, None)
                    for t in (90, 180, 365):
                        add("deposit", e.id, f"{e.currency} Time Deposit {t}D", evergreen, None, float(t), None)
                else:
                    for t in (30, 90):
                        add("deposit", e.id, f"{e.currency} FX Deposit {t}D", evergreen, None, float(t), None)
            elif wname == "dci":
                add("dci", e.id, f"DCI SGD/{e.currency}", evergreen, None, 21.0, None)
            elif wname == "metal_account":
                add("metal_account", e.id, "Gold Savings Account", evergreen, None, None, None)
            elif wname == "bond":
                lo, hi = BOND_TENOR_YEARS.get(e.duration, (1.0, 5.0))
                for i in range(max(1, int(round(base_n["bond"] * scale)))):
                    _add_bond_chain(add, rng, e.id, e.duration, lo, hi, i, n_days)
            elif wname in ("unit_trust", "etf", "listed_stock"):
                for i in range(max(1, int(round(base_n[wname] * scale)))):
                    sec = None
                    if wname == "unit_trust" and same_class and rng.random() < 0.3:
                        sec = str(rng.choice(same_class))
                    add(wname, e.id, f"{LABEL[wname]} {_pretty(e.id)} {i + 1}", evergreen, None, None, None, sec)

    # Structured notes: weekly launches from before day 0 to the end of the timeline.
    note_exps = [e.id for e in exps if "structured_note" in e.wrappers]
    lo_m, hi_m = cfg.world.shelf.note_tenor_months
    k = 0
    for week_start in range(-PRE_HISTORY_DAYS, n_days, 7):
        n_launch = rng.poisson(cfg.world.shelf.structured_note_launches_per_week)
        for _ in range(n_launch):
            launch = week_start + int(rng.integers(0, 7))
            exp_id = str(rng.choice(note_exps))
            tenor = float(rng.integers(lo_m, hi_m + 1) * 30)
            expiry = launch + offer_days - 1
            k += 1
            add("structured_note", exp_id, f"Note {_pretty(exp_id)} {int(tenor // 30)}M #{k}",
                launch, expiry, tenor, expiry + int(tenor))

    df = pd.DataFrame(rows)
    n = len(df)
    big = 10**6
    df["product_id"] = [f"P{i:05d}" for i in range(n)]
    df["launch"] = start + pd.to_timedelta(df["launch_day"], unit="D")
    exp_day = df["expiry_day"].astype("float")
    df["expiry"] = start + pd.to_timedelta(exp_day, unit="D")
    df.loc[exp_day.isna(), "expiry"] = pd.NaT

    L = np.zeros((n, len(exps)))
    for pid, ei, w in lt:
        L[pid, ei] += w
    pe = pd.DataFrame(
        [(f"P{pid:05d}", exps[ei].id, w) for pid, ei, w in lt],
        columns=["product_id", "exposure_id", "weight"],
    )
    wrappers = list(wcfg)
    products = df[[
        "product_id", "name", "wrapper", "primary_exposure", "risk_rating", "requires_cka",
        "tenor_days", "currency", "min_ticket_sgd", "margin_bps", "house_preferred", "launch",
        "expiry",
    ]].copy()
    savings = int(df.index[(df["name"] == "SGD Savings")][0])
    return Shelf(
        products=products,
        product_exposures=pe,
        lookthrough=L,
        wrapper_idx=np.array([wrappers.index(w) for w in df["wrapper"]]),
        wrappers=wrappers,
        launch_day=df["launch_day"].to_numpy(int),
        expiry_day=np.where(exp_day.isna(), big, exp_day.fillna(0)).astype(int),
        maturity_day=df["maturity_day"].fillna(-1).to_numpy(int),
        tenor_days=df["tenor_days"].astype(float).to_numpy(),
        primary_idx=np.array([eidx[x] for x in df["primary_exposure"]]),
        requires_cka=df["requires_cka"].to_numpy(bool),
        house_preferred=df["house_preferred"].to_numpy(bool),
        risk=df["risk_rating"].to_numpy(int),
        min_ticket=df["min_ticket_sgd"].to_numpy(float),
        margin_bps=df["margin_bps"].to_numpy(float),
        savings_sgd=savings,
    )


def _add_bond_chain(add, rng, exp_id, duration, lo, hi, i, n_days) -> None:  # noqa: ANN001
    """A bond line: each bond matures on a fixed date and is replaced by a new issue."""
    launch = -3 * 365
    first_maturity = int(rng.uniform(30, hi * 365))
    maturity = first_maturity
    gen = 0
    while True:
        gen += 1
        tenor = float(maturity - max(launch, 0)) if launch >= 0 else float(maturity)
        add("bond", exp_id, f"{LABEL['bond']} {_pretty(exp_id)} {i + 1}{chr(64 + min(gen, 26))}",
            launch, maturity - 1, max(tenor, 1.0), maturity)
        if maturity >= n_days:
            break
        launch = maturity
        maturity = launch + int(rng.uniform(lo, hi) * 365)


def _pretty(exp_id: str) -> str:
    return exp_id.replace("_", " ").upper()
