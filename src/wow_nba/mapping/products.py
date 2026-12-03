"""Exposure to product mapping (deterministic): eligible, live, house-preferred first.

ML ranks exposures; this maps the chosen exposure to shelf products the client may buy. CKA is
handled here as a route: if the preferred wrapper needs CKA the client lacks, fall back to the next
eligible wrapper and say so.
"""

from __future__ import annotations

import numpy as np

from wow_nba.features.state import ObservableView


class ProductMapper:
    def __init__(self, view: ObservableView, wrappers: list[str]) -> None:
        p = view.products
        self.view = view
        self.wrappers = wrappers
        self.product_ids = p["product_id"].to_numpy(str)
        self.wrapper = p["wrapper"].to_numpy(str)
        self.requires_cka = p["requires_cka"].to_numpy(bool)
        self.risk = p["risk_rating"].to_numpy(int)
        main = view.lookthrough.argmax(axis=1)
        strong = view.lookthrough.max(axis=1) >= 0.5
        hp = p["house_preferred"].to_numpy(bool)
        margin = p["margin_bps"].to_numpy(float)
        self.by_exposure: dict[int, np.ndarray] = {}
        for j in range(view.lookthrough.shape[1]):
            idx = np.flatnonzero(view.live_products & strong & (main == j))
            order = np.lexsort((-margin[idx], ~hp[idx]))  # house-preferred first, then margin
            self.by_exposure[j] = idx[order]

    def map(self, client_idx: int, exposure_idx: int,
            wrapper_probs: np.ndarray | None = None, k: int = 3) -> tuple[str | None, list[str], str]:
        """Return (wrapper, product ids shown, cka route note)."""
        idx = self.by_exposure.get(exposure_idx, np.array([], dtype=int))
        if len(idx) == 0:
            return None, [], "block:no_live_product"
        cka = bool(self.view.clients["cka_passed"].iat[client_idx])
        rp = int(self.view.clients["risk_profile"].iat[client_idx])
        suitable = idx[self.risk[idx] <= max(rp, 1)]
        if len(suitable) == 0:
            suitable = idx
        eligible = suitable[cka | ~self.requires_cka[suitable]]
        route = ""
        if wrapper_probs is not None:
            pref = [self.wrappers[i] for i in np.argsort(-wrapper_probs)]
        else:
            pref = list(dict.fromkeys(self.wrapper[suitable]))
        top_pref = next((w for w in pref if (self.wrapper[suitable] == w).any()), None)
        if len(eligible) == 0:
            return None, [], "block:cka_required"
        chosen = next((w for w in pref if (self.wrapper[eligible] == w).any()), self.wrapper[eligible[0]])
        if top_pref is not None and chosen != top_pref:
            route = f"route:{top_pref}_needs_cka"
        shown = eligible[self.wrapper[eligible] == chosen][:k]
        return str(chosen), [str(x) for x in self.product_ids[shown]], route
