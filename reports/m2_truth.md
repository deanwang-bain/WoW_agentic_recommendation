# M2: planted effects visible in the randomised arm

*Illustrative, synthetic data.*

Each planted effect, measured the way it would be measured live: delivered decisions minus the global holdout (randomised by client) within the same need and action, stratified and weighted by delivered volume. `truth` is the mean planted CATE of the same delivered decisions. CI is a 95% normal half-width.

## Summary
| effect | measure | n | measured | ci95 | truth | planted |
|---|---|---|---|---|---|---|
| P1 sure things | AD: contact effect, all actions | 139786 | 0.001 | 0.005 | 0.001 | 0.000 |
| P2 persuadable validators | VA, house-view change: explain | 571 | 0.134 | 0.030 | 0.135 | 0.120 |
| P2 persuadable validators | VA, house-view change: idea | 5197 | 0.065 | 0.010 | 0.065 | 0.040 |
| P3 delegators via RM | BD: rm_handoff | 5916 | 0.103 | 0.010 | 0.148 | 0.150 |
| P3 delegators via RM | BD: idea | 31980 | 0.022 | 0.003 | 0.036 | 0.010 |
| P4 maturity timing | PR reinvest push, lead <7 days | 220 | 0.031 | 0.075 | 0.028 | 0.030 |
| P4 maturity timing | PR reinvest push, lead 25-35 days | 258 | 0.197 | 0.073 | 0.170 | 0.200 |
| P5 anxiety backfire | idea push engagement, anxious minus calm | 3650 | -0.071 | 0.015 |  | -0.050 |
| P5 anxiety backfire | quality failures after idea hits, anxious minus calm | 445 | 0.121 | 0.039 |  | 0.100 |
| P5 anxiety backfire | anxious: explain or RM vs holdout | 1962 | 0.090 | 0.016 | 0.107 |  |
| P6 split wallet | link-accounts invite vs holdout (consenting) | 4134 | 0.114 | 0.028 | 0.092 | 0.2 x held-away |
| P7 wrapper taste | share of notes/DCI in buys, high minus low taste (CKA) | 65219 | 0.370 |  |  | taste-driven |
| P8 fatigue | opt-out per push, 3rd+ push in a week minus first | 3030 | 0.011 | 0.004 |  | 0.010 |
| P9 house-view tilt | idea-like on OW exposures (incl. base uplift) | 101263 | 0.065 | 0.003 | 0.061 | 0.030 |
| P9 house-view tilt | idea-like on UW exposures (incl. base uplift) | 22070 | 0.005 | 0.010 | 0.004 | -0.030 |
| P10 confounded history | naive RM effect (all RM contacts incl. RM discretion vs holdout) | 59369 | 0.093 |  | 0.061 | biased up |
| P10 confounded history | randomised RM effect (P0 handoffs vs holdout handoffs) | 28221 | 0.050 | 0.008 | 0.049 | unbiased |

## Notes
- P1 baseline: holdout hit rate AD 22.3% vs others 6.1% (planted base-hit lift 0.25, on a taste-drawn exposure).
- P4: PR maturity holdout hit rate (organic reinvestment) 31.9%; planted no-contact base 0.35.
- P5 rows compare anxious with calm clients directly (the anxious state is truth); the rules gate in P2 uses an observable anxiety proxy instead.
- P10: RM-discretion contacts reach 2336 distinct clients, all in the top wealth decile at the time of the call, and carry no logging propensity.

## P4 by lead time (PR, reinvest or RM handoff; holdout pooled across leads)
| lead_days | n | measured | ci95 | truth |
|---|---|---|---|---|
| <7 | 220 | 0.031 | 0.075 | 0.028 |
| 7-24 | 4260 | 0.029 | 0.042 | 0.034 |
| 25-35 | 258 | 0.197 | 0.073 | 0.170 |
| >35 | 119 | 0.110 | 0.098 | 0.123 |

## P6 by true held-away share
| held_away | n | measured | ci95 | truth |
|---|---|---|---|---|
| <25% | 648 | 0.030 | 0.075 | 0.030 |
| 25-50% | 1737 | 0.095 | 0.046 | 0.079 |
| >50% | 1749 | 0.163 | 0.042 | 0.128 |

## P7 share of yield wrappers in buys by yield taste (CKA clients)
| taste | yield_wrapper_share |
|---|---|
| low | 0.068 |
| mid | 0.181 |
| high | 0.437 |

## P8 by pushes already received that week
| pushes_7d | n | opt_out | engaged |
|---|---|---|---|
| 0 | 178465 | 0.001 | 0.328 |
| 1 | 27778 | 0.002 | 0.362 |
| 2 | 2665 | 0.010 | 0.351 |
| 3 | 365 | 0.027 | 0.321 |

## P3 RM booking lag (days from decision to RM booking carrying the rec_id)
n = 3886; p10 3, median 8, p90 14 days; 55.8% land after a 7-day event window.
