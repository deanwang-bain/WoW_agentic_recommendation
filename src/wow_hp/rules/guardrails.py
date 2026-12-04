"""Step 6, rule-based guardrails that hold whatever the models say (policies.yaml: pushes, consent_needed).

- **Cooling-off.** Above the cooling-off anxiety score WoW names no products: an action that shows products
  becomes a portfolio update (what is happening and why); a reminder about the customer's own money (a
  maturity, an unfinished order) still goes out, without the product idea.
- **Opted out.** A customer who opted out of pushes gets nothing pushed; in-app and the RM brief still work.
- **Consent.** Products in `consent_needed` (consolidation) are shown only with data-sharing consent.
- **Holdout.** Customers in the global holdout are logged but never sent anything.
"""

from __future__ import annotations

import numpy as np

from wow_hp.config import Config

SHOWS_PRODUCTS = ("show_products", "rm_handoff")  # actions that are about a product idea
COOLED_ACTION = "portfolio_update"


def cooled_off(cfg: Config, anxiety: np.ndarray, names_products: np.ndarray) -> np.ndarray:
    """True where a product idea is held back: the anxiety score is above the cooling-off level."""
    return (np.asarray(anxiety, dtype=float) > cfg.policies.pushes.cooling_off_anxiety) & np.asarray(names_products)


def after_cooling_off(action: np.ndarray, cooled: np.ndarray) -> np.ndarray:
    a = np.asarray(action, dtype=object).copy()
    a[cooled & np.isin(a, SHOWS_PRODUCTS)] = COOLED_ACTION
    return a


def consent_ok(cfg: Config, l2: np.ndarray, consent: np.ndarray) -> np.ndarray:
    """True where the product may be shown: it needs no consent, or the customer gave it."""
    needs = np.isin(np.asarray(l2, dtype=object), cfg.policies.consent_needed)
    return ~needs | np.asarray(consent, dtype=bool)
