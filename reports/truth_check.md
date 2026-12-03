# Truth check: what the models recover

*Illustrative, synthetic data.*

**Headline:** Segmentation ARI 0.61; intent accuracy 0.90; moment macro-F1 0.86; propensity AUC 0.85; uplift corr. with true CATE 0.41; wrapper log-loss 0.56 (oracle 0.54); share-of-wallet MAE 0.53 bands.

## Planted-effect recovery
What the trained models say about each planted effect (uplift from the T-learner, scored on the randomised rows with counterfactual inputs where noted).

| effect | check | model | truth / note |
|---|---|---|---|
| P1 | AD idea uplift in events (high propensity, ~no uplift) | -0.027 | planted 0.00; AD propensity 0.203 vs others 0.105 |
| P2 | VA, house-view change: explain vs idea | +0.060 vs +0.057 | planted 0.12 vs 0.04 |
| P3 | BD: rm_handoff vs idea | +0.108 vs +0.034 | planted 0.15 vs 0.01 |
| P4 | PR maturity reinvest at lead 30 vs 5 days | +0.538 vs +0.200 | planted 0.20 vs 0.03 |
| P5 | idea uplift, truly anxious vs calm (non-AD events) | +0.040 vs +0.035 | planted: ideas lose most of their effect under anxiety |
| P6 | link_accounts uplift, true held-away >50% vs <25% | +0.112 vs +0.075 | planted 0.2 x held-away share |
| P9 | idea uplift with stance OW vs UW (non-AD) | +0.032 vs +0.034 | planted +0.03 vs -0.03 |
| P10 | rm_handoff uplift: naive (all rows) vs randomised model vs truth | +0.094 vs +0.048 | truth +0.060 |
| P7 | P(note or DCI), high vs low true taste | 0.117 vs 0.063 | truth 0.154 vs 0.033 |

## Segmentation (Gaussian mixture, k=4)
Adjusted Rand index vs true advice style: **0.614**; label accuracy after centroid naming 79.9%; mean confidence 0.93.

Rows: true segment; columns: predicted.

| segment | AD | VA | BD | PR |
|---|---|---|---|---|
| AD | 3957 | 13 | 0 | 0 |
| VA | 11 | 5475 | 65 | 438 |
| BD | 0 | 49 | 3192 | 2683 |
| PR | 0 | 274 | 495 | 3348 |

Centroids (behaviour features):

| app_trade_share | log_trades_pw | log_sessions_pw | neg_share | why_hv_share | rm_share | holding_risk | cash_share | segment |
|---|---|---|---|---|---|---|---|---|
| 0.706 | 0.274 | 0.410 | 0.136 | 0.416 | 0.082 | 3.321 | 0.329 | VA |
| 0.879 | 1.444 | 0.757 | 0.124 | 0.146 | 0.084 | 3.765 | 0.102 | AD |
| 0.307 | 0.117 | 0.080 | 0.154 | 0.181 | 0.360 | 3.087 | 0.435 | BD |
| 0.453 | 0.098 | 0.203 | 0.180 | 0.368 | 0.117 | 2.896 | 0.541 | PR |

## Intent and sentiment (TF-IDF + logistic regression)
Accuracy vs truth on all 1,389,955 utterances: intent **0.905**, sentiment **0.922** (labelled-holdout: 0.883 / 0.920).

| intent | accuracy |
|---|---|
| check_portfolio | 0.890 |
| market_news | 0.884 |
| why_move | 0.897 |
| house_view | 0.903 |
| explore_ideas | 0.919 |
| compare_options | 0.925 |
| request_rm | 0.882 |
| place_trade | 0.888 |

## Moment detector (LightGBM, 5 stages)
Macro-F1 vs true stage on all 508,180 sessions: **0.859**.

Rows: true stage; columns: predicted.

| index | Monitor | Learn | Explore | Consider | Act |
|---|---|---|---|---|---|
| Monitor | 111166 | 7033 | 1871 | 0 | 206 |
| Learn | 9233 | 95989 | 8651 | 482 | 604 |
| Explore | 2226 | 10417 | 68299 | 7734 | 1163 |
| Consider | 0 | 849 | 9028 | 89453 | 3672 |
| Act | 176 | 454 | 1801 | 5482 | 72191 |

## Exposure propensity (LightGBM)
Test AUC **0.848**; correlation with the true hit probability 0.890.

Calibration (test deciles):

| n | predicted | observed |
|---|---|---|
| 7104 | 0.0209 | 0.0166 |
| 7104 | 0.0300 | 0.0274 |
| 7104 | 0.0380 | 0.0398 |
| 7104 | 0.0465 | 0.0474 |
| 7104 | 0.0561 | 0.0624 |
| 7103 | 0.0664 | 0.0690 |
| 7104 | 0.0805 | 0.0845 |
| 7104 | 0.1105 | 0.1130 |
| 7104 | 0.3062 | 0.3160 |
| 7104 | 0.6969 | 0.6903 |

## Uplift (randomised arm)
Correlation of predicted uplift with the planted CATE on test decisions (treated rows: the action they got; holdout rows: the action they would have got). Policy P2 uses the **T-learner** (higher mean Qini on test).

| learner | mean_qini | corr_true_cate_treated | corr_true_cate_holdout | mean_pred | mean_true |
|---|---|---|---|---|---|
| T | 0.013 | 0.414 | 0.433 | 0.027 | 0.027 |
| X | 0.008 | 0.474 | 0.553 | 0.026 | 0.027 |

Qini coefficient by action (test):

| action | T | X |
|---|---|---|
| execute | 0.004 | 0.006 |
| explain | 0.003 | -0.004 |
| hold_for_brief | 0.024 | 0.022 |
| idea | 0.028 | 0.017 |
| link_accounts | 0.001 | -0.011 |
| reinvest | 0.018 | 0.014 |
| rm_handoff | 0.024 | 0.020 |
| show_impact | 0.002 | 0.002 |

## Uplift by true segment and action (randomised rows)
| segment | action | n | predicted | true |
|---|---|---|---|---|
| AD | execute | 11353 | 0.006 | 0.000 |
| AD | explain | 1300 | 0.067 | 0.000 |
| AD | hold_for_brief | 3112 | -0.005 | 0.000 |
| AD | idea | 74773 | 0.010 | 0.000 |
| AD | link_accounts | 646 | 0.108 | 0.101 |
| AD | reinvest | 24276 | -0.013 | 0.000 |
| AD | rm_handoff | 8900 | 0.002 | 0.000 |
| AD | show_impact | 5924 | 0.033 | 0.000 |
| BD | execute | 1202 | 0.040 | 0.033 |
| BD | explain | 1349 | 0.033 | 0.028 |
| BD | hold_for_brief | 3074 | 0.041 | 0.075 |
| BD | idea | 30105 | 0.041 | 0.036 |
| BD | link_accounts | 934 | 0.097 | 0.075 |
| BD | reinvest | 6534 | 0.050 | 0.008 |
| BD | rm_handoff | 5476 | 0.106 | 0.148 |
| BD | show_impact | 9391 | 0.011 | 0.010 |
| PR | execute | 1455 | 0.028 | 0.032 |
| PR | explain | 879 | 0.040 | 0.034 |
| PR | hold_for_brief | 2456 | 0.026 | 0.019 |
| PR | idea | 31218 | 0.028 | 0.031 |
| PR | link_accounts | 886 | 0.104 | 0.111 |
| PR | reinvest | 3769 | 0.058 | 0.040 |
| PR | rm_handoff | 5232 | 0.051 | 0.043 |
| PR | show_impact | 4414 | 0.023 | 0.020 |
| VA | execute | 5555 | 0.061 | 0.071 |
| VA | explain | 1861 | 0.050 | 0.068 |
| VA | hold_for_brief | 2986 | 0.000 | 0.020 |
| VA | idea | 48949 | 0.063 | 0.072 |
| VA | link_accounts | 1003 | 0.030 | 0.085 |
| VA | reinvest | 8861 | 0.050 | 0.048 |
| VA | rm_handoff | 6776 | 0.036 | 0.038 |
| VA | show_impact | 10457 | 0.021 | 0.020 |

## Wrapper preference (LightGBM)
Test log-loss: model **0.563**, true taste (oracle) 0.541, exposure-frequency baseline 0.636.

P(yield wrapper) by true yield-taste tercile:

| taste | model | truth |
|---|---|---|
| low | 0.063 | 0.033 |
| mid | 0.092 | 0.085 |
| high | 0.117 | 0.154 |

## Share-of-wallet (LightGBM, ordinal)
Trained on 1463 clients who linked accounts (MAE on held-out linked clients 0.48). MAE vs true held-away band (0-4) on all clients: **0.53** (median-band baseline 0.77); exact band 50.7%. Clients who link are self-selected, so all-client error is the honest test.
