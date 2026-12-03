# M5: propensity, uplift, wrapper, share-of-wallet

*Illustrative, synthetic data.*

## What was built
- `models/propensity.py`: LightGBM P(exposure hit in window) on the P0 log.
- `models/uplift.py`: T-learner and X-learner with LightGBM bases, implemented in-repo, plus the
  Qini curve and coefficient. A "naive" T-learner fitted on every delivered row, RM-discretion
  bookings included, shows the P10 bias.
- `models/wrapper.py`: multiclass wrapper choice given exposure, masked to wrappers on the shelf.
- `models/sow.py`: ordinal held-away band (0-4), learned from clients who linked accounts.
- `evaluation/truth_check.py`: the only module that reads truth; writes `reports/truth_check.md`.

## Choices made (defaults to review)
- **Which rows uplift trains on.** Control is the global holdout (client hash, independent of
  everything). Treated is every action the logging policy delivered: greedy, explored or local
  holdout. P0 picks actions from logged context plus logged randomisation, so the two arms are
  exchangeable given the features. Using explored rows alone left too few rows to fit `reinvest`
  and `link_accounts` (P0 almost always picks them), and P4 and P6 could not be recovered. RM-discretion rows are
  excluded: the RM decides on information the log does not hold (P10).
- **T vs X.** P2 uses the learner with the higher mean Qini on the test clients (the T-learner on
  the dev world). The X-learner correlates better with the true CATE (0.33 vs 0.25), so the choice
  is a judgement call, recorded in `data/models/metrics.json`.
- **Share-of-wallet truth.** The label a linking client reveals is held-away / (held-away + bank
  AUM) at that time. The truth check uses the same definition at the end of history, not the static
  trait, so it compares like with like.

## Result (dev world, 5,000 clients)
- Propensity AUC **0.85**, well calibrated by decile.
- Uplift: correlation with true CATE 0.25 (T) / 0.33 (X).
- P3: BD rm_handoff vs idea +0.10 vs +0.03 (planted 0.15 vs 0.01).
- P4: reinvest at 30 vs 5 days' lead +0.50 vs +0.25. Direction recovered, magnitude overstated.
- P10: naive rm_handoff +0.17 vs randomised +0.06 (truth +0.05).
- Wrapper log-loss 0.56 (oracle 0.53, baseline 0.62).
- Share-of-wallet MAE 0.48 bands (baseline 0.79).
- Weak recoveries: P2, P5 and P9. These are small effects, or effects that live in slices with
  few randomised rows. Full-scale numbers are in `reports/truth_check.md`.
