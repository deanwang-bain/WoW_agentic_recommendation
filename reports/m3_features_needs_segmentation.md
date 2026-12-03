# M3: features, needs, segmentation

*Illustrative, synthetic data.*

## What was built
- `features/client.py`: weekly client behaviour features (the overnight batch) computed only from
  contract tables, strictly before `as_of`, so a decision never sees its own outcome.
- `features/session.py`, `features/context.py`: session features for the moment detector and one
  decision-context matrix shared by propensity, uplift, wrapper and bandit models. Training rows
  (`decision_features`) and live candidates (`candidate_features`) produce identical columns and
  categories.
- `needs/detect.py`: deterministic needs (event exposure, house-view change on a holding,
  maturity, idle cash, allocation drift, concentration, held-away gap, goal milestone) with
  cooldowns. `tests/test_needs.py` has a hand-built case for each need, plus the cooldown, opt-out and
  rules-gate behaviour.
- `models/segmentation.py`: Gaussian mixture (k=4, diagonal covariance) with max-posterior
  confidence; clusters named from centroid rules only (no truth).

## Choices made (defaults to review)
- **Feature windows.** Session and language features use 90 days, as the design specifies.
  Trade-channel features (`app_trade_share`, `log_trades_pw`) use 365 days: BD and PR clients
  trade only a handful of times a year, so 90-day counts are mostly zeros. `holding_risk` is the
  risk of the invested book (cash deposits excluded).
- **The 8 segmentation features** are app trade share, trades per week, sessions per week,
  negative-sentiment share, why/house-view question share, RM reliance, invested-book risk, cash share.
  `push_open_rate` was tried and dropped (it is mostly policy-driven, not style-driven).
- **Diagonal covariance** beat full covariance on the dev world (ARI 0.58 vs 0.54).

## Result (dev world, 5,000 clients x 52 weeks)
Adjusted Rand index vs true advice style **0.59** (it was 0.41 with 90-day trade features and full
covariance). AD and VA separate cleanly; BD and PR overlap (both low-activity, cash-heavy), which
is the realistic failure mode.

## Result (full scale, 20,000 clients x 52 weeks)
ARI **0.61**; label accuracy after centroid naming 79.9%; mean confidence 0.93. BD and PR remain
the confused pair. Details in `reports/truth_check.md`.
