# M1: synthetic world

*Illustrative, synthetic data.*

## Clients by true segment
| segment | clients | risk_profile | risk_appetite_true | self_direction | digital | held_away | yield_taste | cka_passed | trade_rate_per_week |
|---|---|---|---|---|---|---|---|---|---|
| AD | 3970 | 4.081 | 4.091 | 0.850 | 0.844 | 0.449 | 0.404 | 0.699 | 2.130 |
| VA | 5989 | 3.211 | 3.208 | 0.601 | 0.699 | 0.353 | 0.304 | 0.538 | 0.218 |
| BD | 5924 | 3.015 | 3.010 | 0.151 | 0.300 | 0.306 | 0.206 | 0.252 | 0.072 |
| PR | 4117 | 1.649 | 1.615 | 0.251 | 0.397 | 0.500 | 0.504 | 0.319 | 0.073 |

## Tiers
| tier | clients | median_total_wealth |
|---|---|---|
| emerging_affluent | 6121 | 180,623 |
| premier | 10829 | 602,819 |
| premier_private | 3050 | 3,017,966 |

## Shelf
- Products ever on the shelf: 996; live per week: mean 244, min 236, max 252 (target 250).
- Structured notes launched in history: 322 (6.2 per week); each sits on the shelf for 3 weeks, so the product list churns while the 29 exposures stay fixed.

| wrapper | live_at_start |
|---|---|
| unit_trust | 68 |
| bond | 49 |
| listed_stock | 45 |
| etf | 39 |
| deposit | 18 |
| structured_note | 17 |
| dci | 5 |
| metal_account | 1 |

## Market events per week (history + forward path)
| type | per_week |
|---|---|
| house_view_change | 0.344 |
| news | 14.766 |
| price_move | 8.281 |
| rate_move | 0.406 |

House-view rows (initial + changes): 51.

## Trades per client-week by channel
| segment | app | rm |
|---|---|---|
| AD | 3.012 | 0.402 |
| VA | 0.339 | 0.135 |
| BD | 0.030 | 0.083 |
| PR | 0.038 | 0.036 |

## Trades by cause (truth)
| cause | trades |
|---|---|
| consolidation | 895 |
| early_redemption | 15781 |
| induced | 12520 |
| inflow | 26255 |
| maturity | 87779 |
| organic | 790794 |
| reinvest | 44722 |

## Sessions
| segment | sessions_per_client_week |
|---|---|
| AD | 1.157 |
| BD | 0.136 |
| PR | 0.269 |
| VA | 0.545 |

Triggered by: {'organic': 438518, 'push': 69662}.

## Client events
| type | events |
|---|---|
| maturity | 148898 |
| quarter_end | 80000 |
| goal_milestone | 20135 |
| inflow | 16936 |
| accounts_linked | 1463 |
| complaint | 908 |
| opt_out | 219 |

## Holdings
Weekly snapshots: 52; positions per client at the end: mean 10.7, median 9.

## Decisions logged under P0
| mode | need | n |
|---|---|---|
| conversation | conversation | 150876 |
| event | allocation_drift | 3668 |
| event | event_exposure | 33179 |
| event | goal_gap | 15585 |
| event | held_away_gap | 6336 |
| event | house_view_change_on_holding | 21719 |
| event | idle_cash | 65652 |
| event | maturity | 87510 |
| rm | allocation_drift | 31035 |

Delivered 91.0%; explored 23.4%; holdout flags {'none': 350309, 'global': 37428, 'local': 27823}.
