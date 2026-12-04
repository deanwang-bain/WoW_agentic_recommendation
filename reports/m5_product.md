# M5 Step 4: Which product fits

*Illustrative, synthetic data.* Sections marked **simulation only** read the planted truth (`evaluation/truth_check.py`); everything else runs the same on real data.

As of 2026-12-31, 20,000 customers. Seed 20261203. Numbers come from `data/eval/metrics.json` (`uv run wow evaluate`).

## Summary

| Check | Value | Target | Status |
|---|---|---|---|
| suitability_breaches | 0.000 | == 0 | met |
| replay_identical | 1.000 | == 1.0 | met |
| preference_top1_vs_popular | 0.083 | +15 pts or better | **not met** |
| E4 yield seekers vs the rest, AUC (simulation only) | 0.560 | >= 0.60 | partial |
| Preference ceiling with the true traits, vs most popular (simulation only) | 0.094 | +15 pts or better | for reference |

Every pick passes an independent audit (0 breaches in 59,894 picks) and a replay on shuffled inputs gives the same answer for 100% of customers. The type-preference model names the right product type for 42.7% of held-out take-ups, against 34.4% for always naming the most common type (fund): +8.3 pts, short of the +15 pts or better target; with the true traits and concerns the same model reaches +9.4 pts, so the target is out of reach in this world.

## How step 4 decides

Step 4 takes the step 3 matches (`matching`) and decides, for every customer and L2 product, whether it may be shown and with which L3 product. **Rule-based** (`policies.yaml`), from what the bank has on file at the month end:

| Outcome | Rule |
|---|---|
| Blocked | Product risk above the customer's risk profile (suitability, 0 levels allowed above) |
| Blocked | A purchase adds to the largest position or theme, already above 20% of the portfolio (concentration) |
| Blocked | A complex product without CKA, and no RM to complete it |
| Route | A complex product without CKA: shown with the RM, who completes the CKA |
| Held | Data-sharing consent needed first (consolidation) |
| Held | No L3 product within investable cash (AUM x cash share) |
| Held | Same L1 asset class as a higher pick (at most 1 per L1 in the top 3) |
| Down | House view underweight: the ordering score x 0.7 |

**AI-based, type preference:** multiclass gradient boosting (LightGBM) on take-ups outside WoW. The label is the product type taken up; the inputs are behaviour, who the customer is, the portfolio and the share of holdings in each product type, at the month end before the take-up. Concerns are left out: step 3 already matches on them.

**Ordering:** step 3 score x house view x (preference for the product's type / the type's base rate)^1, with the ratio clipped to [0.5, 2] so preference reorders but cannot veto. Products are taken in this order until 3 are picked. Preference never decides pass or block.

**L3 product:** on the shelf at the month end (for notes, the latest launch), within investable cash, and not the position already above the concentration limit; house-preferred first, then the customer's preference for the L3 type, then the smaller ticket.

## What WoW would show

2.99 picks per customer; 106 customers get fewer than three. Routed to the RM: 0.0% of picks.

| Outcome (all customer x L2 rows) | Share |
|---|---|
| blocked | 33.6% |
| pass | 32.1% |
| held | 16.6% |
| pick | 15.8% |
| route | 1.4% |
| down | 0.6% |

| Reason | Rows |
|---|---|
| blocked: risk above profile | 120,929 |
| blocked: concentration | 6,108 |
| blocked: needs CKA, no RM | 10,059 |
| route: needs CKA | 23,295 |
| held: consent needed | 9,079 |
| held: no L3 within investable cash | 74,537 |
| held: same asset class as a higher pick | 9,191 |
| down: house view underweight | 20,000 |

Picks by L2 product: term_life 11,886, sd_bond_fund 7,269, income_multi 7,096, mca 5,802, fd_ladder 5,668, estate_referral 4,320, retirement_plan 3,717, balanced_fund 3,053, gold_etf 3,010, bond_ladder 2,635, global_eq_fund 1,855, consolidation 1,710, dci 686, whole_life_legacy 483, gold_account 393, cp_note 238, asia_income_eq 69, autocall_note 4.

### Example: customer C00001

| L1 | L2 | Step 3 rank | Step 3 score | Order score | Outcome | Pick | L3 | Reason |
|---|---|---|---|---|---|---|---|---|
| fx | mca | 1 | 0.0221 | 0.0345 | pick | 1 | mca_gbp | Suitable, eligible, on the shelf |
| equities | global_eq_fund | 2 | 0.0202 | 0.0188 | blocked | – | – | Risk rating 4 above the customer's risk profile 3 |
| insurance | retirement_plan | 3 | 0.0158 | 0.0181 | pick | 2 | rip_65 | Suitable, eligible, on the shelf |
| metals | gold_etf | 5 | 0.0107 | 0.0171 | pick | 3 | gold_etf_glb | Suitable, eligible, on the shelf |
| multi_asset | income_multi | 4 | 0.0151 | 0.0141 | blocked | – | – | Adds to Global income fund, already 22% of the portfolio (limit 20%) |
| insurance | term_life | 6 | 0.0095 | 0.0109 | pass | – | – | Suitable, eligible, on the shelf; ranked below the picks |
| deposits | fd_ladder | 9 | 0.0038 | 0.0059 | pass | – | – | Suitable, eligible, on the shelf; ranked below the picks |
| multi_asset | balanced_fund | 7 | 0.0048 | 0.0045 | pass | – | – | Suitable, eligible, on the shelf; ranked below the picks |
| bonds | sd_bond_fund | 8 | 0.0039 | 0.0036 | pass | – | – | Suitable, eligible, on the shelf; ranked below the picks |
| fx | dci | 10 | 0.0034 | 0.0033 | pass | – | – | Suitable, eligible, on the shelf; ranked below the picks |

## Checks

### Suitability audit

Every pick re-checked from the raw tables (`customers`, `concerns_rule`, `products_l2`, `products_l3`), independently of the rules code.

| Rule | Breaches |
|---|---|
| risk above profile | 0 |
| complex without CKA, not routed | 0 |
| routed without an RM | 0 |
| routed although CKA passed | 0 |
| adds to a concentrated exposure | 0 |
| L3 product not on the shelf | 0 |
| ticket above investable cash | 0 |
| consent missing | 0 |
| more than the allowed picks per L1 | 0 |
| more than three picks | 0 |

### Replay

Step 4 rerun with every input table's rows shuffled: 100.0% of 20,000 customers identical (outcome, pick, L3, reason and ordering score); 0 rows differ.

### Type preference on held-out take-ups

10,783 take-ups by held-out customers (the same customers held out in step 3), 43,529 by training customers. Top-1 42.7%, top-2 63.6%; always naming fund: 34.4%.

| Product type | Share of take-ups | Mean predicted share | Precision (top-1) | Recall (top-1) |
|---|---|---|---|---|
| deposit | 9.1% | 9.0% | 0.00 | 0.00 |
| structured | 17.6% | 17.7% | 0.47 | 0.86 |
| account | 2.9% | 2.7% | – | 0.00 |
| etf | 9.6% | 9.8% | 0.00 | 0.00 |
| fund | 34.4% | 34.3% | 0.42 | 0.72 |
| bond | 5.5% | 5.9% | 0.34 | 0.04 |
| insurance | 15.8% | 15.2% | 0.31 | 0.13 |
| service | 5.1% | 5.5% | 0.29 | 0.13 |

Inputs by share of the model's gain: cka_passed 25%, aum 14%, cash_share 9%, app_sessions_week 7%, age 5%, portfolio_risk 5%, family_spend_share 4%, held_away_share 4%, portfolio_yield 3%, hold_account 3%.

### Ordering on held-out profiles

The step 3 check carried on: the same held-out profiles and kept take-ups, top 3 by each ordering, and what step 4 would show after the rules (at each profile's month end).

| Ordering | Hit rate, top 3 |
|---|---|
| Step 3 order (filtering weighted by outcome) | 42.0% |
| With the house view | 41.3% |
| With house view and type preference | 43.1% |
| What step 4 shows, after the rules | 37.4% |

Of 4,965 kept take-ups in the window, 1,549 (31%) were of products the rules block for that customer: risk above profile 1,520, concentration 112, needs CKA, no RM 0 (a take-up can break more than one). That is the gap between the last two rows.

## Planted vs recovered (simulation only)

### E4: type preference

Planted: customers whose yield taste is above the median (0.37) prefer structured and deposit; the rest prefer fund, etf, bond.

| Product type | Take-ups, yield seekers | Take-ups, others | Predicted, yield seekers | Predicted, others |
|---|---|---|---|---|
| deposit | 9.7% | 8.4% | 7.8% | 10.6% |
| structured | 21.1% | 13.8% | 11.3% | 7.2% |
| account | 3.0% | 2.4% | 2.1% | 2.2% |
| etf | 7.4% | 12.0% | 8.6% | 10.9% |
| fund | 30.6% | 38.0% | 34.9% | 36.3% |
| bond | 4.8% | 6.8% | 5.1% | 5.4% |
| insurance | 16.3% | 14.5% | 20.3% | 20.1% |
| service | 7.1% | 4.2% | 9.9% | 7.3% |

The planted effect is in the take-ups. Taken together, the model's preferred types lean the right way (yes), though deposit on its own leans the wrong way; the lean (preferred minus other types) separates the true groups with AUC 0.56 (target >= 0.60). **E4 partial.**

### Ceiling

The same model, also given true yield taste, true segment, true concern intensities, on the same split: top-1 43.8% (+9.4 pts over the most common type). The type of the next take-up is mostly chance once everything is known, so top-1 accuracy cannot reach the target here.

## Choices made

- **Consent rule for consolidation** (`policies.yaml: consent_needed`, new): consolidation is held back without data-sharing consent, since the bank cannot see the wealth to move (E11 needs consent).
- **No RM, no route.** A complex product without CKA is routed to the RM; with no RM it is blocked.
- **Investable cash = AUM x cash share**, as in the logged policy. A planned cash level is only on file after a fact-find.
- **Notes: the latest launch** on or before the month end, as the simulator sells them.
- **Preference ratio clipped** (`product.preference_ratio_bounds`, new). Customers without CKA never took up complex products, so an unclipped ratio sank every product routed to the RM.
- **Same customer split as step 3**, so the ordering check runs on customers neither model saw.
- **New output contracts** (`contracts/outputs.py`): `fit` (per customer and L2: rule results, ordering score, outcome, pick, L3 product, reason) and `type_preference` (per customer and product type).

## Findings and surprises

- **CKA drives the type choice most** (cka_passed 25% of the gain): without it, a customer cannot take up structured products. Preference learns that from the history; the clip keeps it from overriding the route-to-RM rule.
- **Type preference improves the order**: 42.0% with the step 3 order, 41.3% with the house view, 43.1% with house view and preference.
- **The house view costs a little hit rate** (0.7 pts): customers do take up and keep the underweight product. That is the bank's call, not a model error.
- **The rules cost 5.7 pts of hit rate.** In the synthetic history, 31% of kept take-ups were of products the rules block for that customer, mostly above their risk profile: take-ups outside WoW were never checked against it. WoW will not show those.

## Open items

1. **Preference target not met (+8.3 pts against +15 pts or better; decided after M5: the target stays and is reported as not met).** The ceiling is +9.4 pts. The other options were to measure the preference in a way that suits an eight-way choice (top-2 accuracy, or the log-loss gain over base rates) or to set the target from the ceiling. Nothing in the simulator was changed.
2. **E4 partial (AUC 0.56).** Yield taste shows only through what customers held and took up, and CKA explains more of the type choice than taste does. An input that tracks yield taste more directly (for example, the yield of past take-ups) could be tried.
3. **Routed share is 0.0%.** The complex products are DCI and the notes, which outcome weighting in step 3 moves down (M4, E3), so they rarely reach a top three. The demo's "Routed to the RM" figure will show this run's value.
4. **Dashboard fields (M8).** `matching[].outcome` = this table's outcome; `pick` and `l3` from the picks; `preference` = the customer's predicted share per product type; `evaluation.product` = breaches, replay_identical, pref_top1, pref_top1_popular, routed_share.

