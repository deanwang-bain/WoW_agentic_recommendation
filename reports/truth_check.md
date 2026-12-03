# Truth check: what the models recover

*Illustrative, synthetic data.*

**Headline:** Segmentation ARI 0.59; intent accuracy 0.90; moment macro-F1 0.85; propensity AUC 0.85; uplift corr. with true CATE 0.25; wrapper log-loss 0.56 (oracle 0.53); share-of-wallet MAE 0.48 bands.

## Planted-effect recovery
What the trained models say about each planted effect (uplift from the T-learner, scored on the randomised rows with counterfactual inputs where noted).

| effect | check | model | truth / note |
|---|---|---|---|
| P1 | AD idea uplift (pred) vs AD propensity rank | -0.057 | AD mean propensity 0.217 vs others 0.102 |
| P2 | VA, house-view change: explain vs idea | +0.056 vs +0.055 | planted 0.12 vs 0.04 |
| P3 | BD: rm_handoff vs idea | +0.100 vs +0.028 | planted 0.15 vs 0.01 |
| P4 | PR maturity reinvest at lead 30 vs 5 days | +0.499 vs +0.247 | planted 0.20 vs 0.03 |
| P5 | idea uplift, truly anxious vs calm (non-AD events) | +0.022 vs +0.032 | planted: ideas lose most of their effect under anxiety |
| P6 | link_accounts uplift, true held-away >50% vs <25% | +0.181 vs +0.172 | planted 0.2 x held-away share |
| P9 | idea uplift with stance OW vs UW (non-AD) | +0.030 vs +0.031 | planted +0.03 vs -0.03 |
| P10 | rm_handoff uplift: naive (all rows) vs randomised model vs truth | +0.174 vs +0.062 | truth +0.049 |
| P7 | P(note or DCI), high vs low true taste | 0.105 vs 0.077 | truth 0.143 vs 0.040 |

## Segmentation (Gaussian mixture, k=4)
Adjusted Rand index vs true advice style: **0.588**; label accuracy after centroid naming 78.0%; mean confidence 0.93.

Rows: true segment; columns: predicted.

| segment | AD | VA | BD | PR |
|---|---|---|---|---|
| AD | 1015 | 5 | 0 | 0 |
| VA | 3 | 1316 | 9 | 147 |
| BD | 0 | 7 | 760 | 728 |
| PR | 0 | 81 | 118 | 811 |

Centroids (behaviour features):

| app_trade_share | log_trades_pw | log_sessions_pw | neg_share | why_hv_share | rm_share | holding_risk | cash_share | segment |
|---|---|---|---|---|---|---|---|---|
| 0.441 | 0.096 | 0.199 | 0.172 | 0.370 | 0.127 | 2.922 | 0.518 | PR |
| 0.715 | 0.232 | 0.412 | 0.131 | 0.423 | 0.078 | 3.340 | 0.323 | VA |
| 0.880 | 1.164 | 0.757 | 0.127 | 0.148 | 0.077 | 3.729 | 0.049 | AD |
| 0.321 | 0.098 | 0.074 | 0.154 | 0.151 | 0.340 | 3.122 | 0.455 | BD |

## Intent and sentiment (TF-IDF + logistic regression)
Accuracy vs truth on all 349,779 utterances: intent **0.904**, sentiment **0.922** (labelled-holdout: 0.883 / 0.922).

| intent | accuracy |
|---|---|
| check_portfolio | 0.893 |
| market_news | 0.884 |
| why_move | 0.897 |
| house_view | 0.908 |
| explore_ideas | 0.906 |
| compare_options | 0.924 |
| request_rm | 0.880 |
| place_trade | 0.897 |

## Moment detector (LightGBM, 5 stages)
Macro-F1 vs true stage on all 127,941 sessions: **0.849**.

Rows: true stage; columns: predicted.

| index | Monitor | Learn | Explore | Consider | Act |
|---|---|---|---|---|---|
| Monitor | 27372 | 2423 | 458 | 0 | 90 |
| Learn | 1867 | 24508 | 1741 | 195 | 234 |
| Explore | 430 | 2890 | 16415 | 2492 | 363 |
| Consider | 0 | 286 | 2202 | 22084 | 1386 |
| Act | 38 | 236 | 498 | 1167 | 18566 |

## Exposure propensity (LightGBM)
Test AUC **0.852**; correlation with the true hit probability 0.900.

Calibration (test deciles):

| n | predicted | observed |
|---|---|---|
| 1860 | 0.0228 | 0.0172 |
| 1860 | 0.0322 | 0.0333 |
| 1860 | 0.0400 | 0.0387 |
| 1860 | 0.0478 | 0.0522 |
| 1860 | 0.0566 | 0.0591 |
| 1860 | 0.0674 | 0.0667 |
| 1860 | 0.0836 | 0.0882 |
| 1860 | 0.1204 | 0.1323 |
| 1860 | 0.3448 | 0.3355 |
| 1860 | 0.7278 | 0.7274 |

## Uplift (randomised arm)
Correlation of predicted uplift with the planted CATE on test decisions (treated rows: the action they got; holdout rows: the action they would have got). Policy P2 uses the **T-learner** (higher mean Qini on test).

| learner | mean_qini | corr_true_cate_treated | corr_true_cate_holdout | mean_pred | mean_true |
|---|---|---|---|---|---|
| T | 0.013 | 0.245 | 0.214 | 0.034 | 0.027 |
| X | 0.007 | 0.327 | 0.328 | 0.028 | 0.027 |

Qini coefficient by action (test):

| action | T | X |
|---|---|---|
| execute | 0.005 | 0.002 |
| explain | -0.018 | -0.012 |
| hold_for_brief | 0.020 | 0.011 |
| idea | 0.037 | 0.034 |
| link_accounts | -0.003 | -0.003 |
| reinvest | 0.026 | 0.014 |
| rm_handoff | 0.024 | 0.013 |
| show_impact | 0.010 | -0.000 |

## Uplift by true segment and action (randomised rows)
| segment | action | n | predicted | true |
|---|---|---|---|---|
| AD | execute | 2931 | 0.026 | 0.000 |
| AD | explain | 291 | 0.050 | 0.000 |
| AD | hold_for_brief | 771 | 0.011 | 0.000 |
| AD | idea | 18465 | 0.027 | 0.000 |
| AD | link_accounts | 87 | -0.079 | 0.114 |
| AD | reinvest | 6445 | -0.008 | 0.000 |
| AD | rm_handoff | 2231 | 0.024 | 0.000 |
| AD | show_impact | 1350 | 0.026 | 0.000 |
| BD | execute | 291 | 0.050 | 0.034 |
| BD | explain | 348 | 0.050 | 0.029 |
| BD | hold_for_brief | 752 | 0.035 | 0.075 |
| BD | idea | 7847 | 0.046 | 0.036 |
| BD | link_accounts | 253 | 0.069 | 0.088 |
| BD | reinvest | 1573 | 0.043 | 0.008 |
| BD | rm_handoff | 1455 | 0.116 | 0.149 |
| BD | show_impact | 2588 | 0.006 | 0.010 |
| PR | execute | 353 | 0.026 | 0.038 |
| PR | explain | 216 | 0.054 | 0.035 |
| PR | hold_for_brief | 589 | 0.010 | 0.019 |
| PR | idea | 7505 | 0.038 | 0.029 |
| PR | link_accounts | 219 | 0.137 | 0.106 |
| PR | reinvest | 925 | 0.072 | 0.040 |
| PR | rm_handoff | 1294 | 0.053 | 0.040 |
| PR | show_impact | 1073 | 0.016 | 0.020 |
| VA | execute | 1378 | 0.055 | 0.071 |
| VA | explain | 461 | 0.056 | 0.070 |
| VA | hold_for_brief | 717 | 0.027 | 0.020 |
| VA | idea | 12080 | 0.068 | 0.072 |
| VA | link_accounts | 310 | 0.050 | 0.088 |
| VA | reinvest | 2168 | 0.102 | 0.047 |
| VA | rm_handoff | 1604 | 0.051 | 0.038 |
| VA | show_impact | 2758 | 0.022 | 0.020 |

## Wrapper preference (LightGBM)
Test log-loss: model **0.560**, true taste (oracle) 0.531, exposure-frequency baseline 0.622.

P(yield wrapper) by true yield-taste tercile:

| taste | model | truth |
|---|---|---|
| low | 0.077 | 0.040 |
| mid | 0.083 | 0.082 |
| high | 0.105 | 0.143 |

## Share-of-wallet (LightGBM, ordinal)
Trained on 372 clients who linked accounts (MAE on held-out linked clients 0.57). MAE vs true held-away band (0-4) on all clients: **0.48** (median-band baseline 0.79); exact band 55.4%. Clients who link are self-selected, so all-client error is the honest test.
