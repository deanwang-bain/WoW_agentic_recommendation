# M4 Step 3: What may interest you

*Illustrative, synthetic data.* Sections marked **simulation only** read the planted truth (`evaluation/truth_check.py`); everything else runs the same on real data.

Matches as of 2026-12-31. Seed 20261203. Numbers come from `data/eval/metrics.json` (`uv run wow evaluate`).

## Summary

| Check | Value | Target | Status |
|---|---|---|---|
| hit_at_3_vs_expert_model | 0.057 | +2 pts or better | met |
| pushed_share_in_top3_max | 0.003 | <= 0.05 | met |
| E1 secondary links found (simulation only) | 0.650 | >= 0.50 | recovered |
| E2 planted pairs ranked in the top 3 for their product (simulation only) | 3 of 5 | rank <= 3 | partial |
| E3 pushed share in the top 3, weighted by outcome (simulation only) | 0.003 | <= 0.05 | recovered |

The model WoW uses, filtering weighted by outcome, finds a kept take-up in the top 3 for 42.0% of held-out profiles that had one, against 36.3% for the expert model (+5.7 pts). Filtering on raw sales does no better than the expert model (36.0%) and puts a campaign product in the top 3 for 49% of profiles; weighting by outcome brings that to 0.3%.

## How step 3 matches

**Rule-based, the expert model** (`products.yaml: l2.expert`): a product scores the customer's strongest concern it is linked to; products with no linked concern score 0. **Baseline:** the most popular products (take-ups among training customers). Ties go to the more popular product in every method.

**AI-based:** neighbourhood filtering on concern profiles plus concern affinity and concern pairs, weighted by outcome. The score has three parts, and the dashboard shows each:

- *people like you*: the share of the 400 nearest training profiles that took the product up in the window, pulled toward the product's base rate by 25 neighbours (weight 0.25);
- *affinity*: a logistic regression per product on the ten concerns (weight 0.75);
- *combination*: the same regression's 45 concern-pair terms, which raise (or lower) a product when two concerns come together.

The two filtering methods are the same model trained on different labels: **raw sales** counts every take-up; **weighted by outcome** counts only take-ups that resolved a concern and were held 90 days.

**Training data.** A concern profile is taken for every customer at 10 month ends, every 3 months from 2024-03-31 to 2026-06-30 (later month ends would have take-ups whose outcome is not yet known). The profile is the step 2 result at that month end: the AI-based concern score, set to 1 where the rule fires (with all its inputs on file) or where a concern with no rule was named in an avatar ask or an RM note. Take-ups in the next 90 days are what followed; take-ups that followed a WoW decision are left out (they reflect what the logged policy chose to show; step 6 uses them).

**Split.** 20% of customers are held out with all their profiles: 160,650 training profiles, 39,350 held out, 4,740 of them followed by a kept take-up. The neighbour count and weight were chosen on validation customers inside the training 80% (25% of them), never on the held-out customers.

## Held-out customers

Hit rate: share of profiles followed by a kept take-up whose top 3 holds one. Precision: share of the top 3 that was taken up and kept. Pushed share: share of all profiles whose top 3 holds a campaign product (dci, autocall_note). Last column: hit rate counting any take-up.

| Method | Hit rate, top 3 | Precision, top 3 | Pushed share | Hit rate, any take-up |
|---|---|---|---|---|
| Most popular products | 24.7% | 8.3% | 100.0% | 27.5% |
| Expert model (rule-based) | 36.3% | 12.2% | 0.0% | 28.5% |
| Filtering on raw sales | 36.0% | 12.1% | 48.7% | 37.7% |
| Filtering weighted by outcome | 42.0% | 14.2% | 0.3% | 33.3% |

Filtering on raw sales has the best hit rate on *any* take-up, because it learns what was sold, campaign products included; on kept take-ups it falls behind. That is the gap outcome weighting closes.

### By month end

| Month end | Profiles with a kept take-up | Weighted by outcome | Expert model | Difference |
|---|---|---|---|---|
| 2024-03-31 | 528 | 40.7% | 39.4% | +1.3 pts |
| 2024-06-30 | 487 | 42.9% | 39.6% | +3.3 pts |
| 2024-09-30 | 494 | 39.9% | 35.8% | +4.0 pts |
| 2024-12-31 | 463 | 43.6% | 40.2% | +3.5 pts |
| 2025-03-31 | 526 | 42.4% | 33.3% | +9.1 pts |
| 2025-06-30 | 468 | 43.4% | 35.0% | +8.3 pts |
| 2025-09-30 | 461 | 44.0% | 36.2% | +7.8 pts |
| 2025-12-31 | 439 | 40.3% | 34.9% | +5.5 pts |
| 2026-03-31 | 482 | 40.9% | 33.4% | +7.5 pts |
| 2026-06-30 | 392 | 42.6% | 35.2% | +7.4 pts |

The model beats the expert model at 10 of 10 month ends.

### The three parts

| Parts used | Hit rate, top 3 | Precision, top 3 | Pushed share |
|---|---|---|---|
| People like you only | 39.7% | 13.4% | 1.6% |
| Affinity only | 40.3% | 13.6% | 0.0% |
| Affinity and combination | 41.9% | 14.2% | 0.5% |
| All three (chosen) | 42.0% | 14.2% | 0.3% |

Validation hit rate by neighbour count and weight on people like you (weight 0 is the regression alone):

| Neighbours | weight 0 | weight 0.1 | weight 0.25 | weight 0.5 |
|---|---|---|---|---|
| 25 | 42.5% | 42.2% | 41.2% | 36.2% |
| 100 | 42.5% | 42.1% | 42.1% | 40.4% |
| 400 | 42.5% | 42.4% | 42.9% | 42.8% |

## Lift heatmap

For each product and concern: the kept take-up rate among training profiles with the concern minus the rate among those without it (concern present: profile 0.5 or more), in percentage points. The full grid is in `metrics.json` (`interest.lift`); the dashboard draws it. Below, the two strongest concerns per product, with the expert model's links for comparison.

| Product | Expert model links | Strongest lift (pts) |
|---|---|---|
| fd_ladder | maturity_coming | retirement_short +0.55 (not linked); income_shortfall +0.32 (not linked) |
| mca | currency_mismatch | currency_mismatch +1.86; protection_short +0.64 (not linked) |
| dci | – | idle_cash +0.34 (not linked); currency_mismatch +0.26 (not linked) |
| gold_account | – | idle_cash +0.33 (not linked); protection_short +0.14 (not linked) |
| gold_etf | – | retirement_short +0.39 (not linked); currency_mismatch +0.22 (not linked) |
| sd_bond_fund | idle_cash, risk_above_profile | risk_above_profile +0.79; concentration +0.60 (not linked) |
| bond_ladder | maturity_coming, income_shortfall | income_shortfall +1.38; maturity_coming +1.13 |
| single_bonds | – | currency_mismatch +0.03 (not linked); maturity_coming +0.02 (not linked) |
| global_eq_fund | – | retirement_short +0.82 (not linked); currency_mismatch +0.63 (not linked) |
| asia_income_eq | income_shortfall | income_shortfall +0.50; retirement_short +0.39 (not linked) |
| income_multi | income_shortfall, idle_cash | idle_cash +0.87; currency_mismatch +0.82 (not linked) |
| balanced_fund | concentration | concentration +1.34; risk_above_profile +0.68 (not linked) |
| cp_note | – | concentration +0.29 (not linked); risk_above_profile +0.29 (not linked) |
| autocall_note | – | idle_cash +0.27 (not linked); concentration +0.26 (not linked) |
| term_life | protection_short | protection_short +0.57; spread_across_banks +0.52 (not linked) |
| retirement_plan | retirement_short | retirement_short +1.11; income_shortfall +0.77 (not linked) |
| whole_life_legacy | legacy_unplanned | spread_across_banks +1.18 (not linked); legacy_unplanned +0.96 |
| estate_referral | legacy_unplanned | spread_across_banks +1.51 (not linked); legacy_unplanned +1.28 |
| consolidation | spread_across_banks | spread_across_banks +1.40; legacy_unplanned +0.69 (not linked) |

## Concern pairs the combination signal learned

Each pair's own term: how much it raises the product's score, on average, for training profiles with both concerns (percentage points). Rank: among the pairs learned for that product.

| Product | Concerns | Profiles with both | Lift (pts) | Pair weight | Rank |
|---|---|---|---|---|---|
| bond_ladder | income_shortfall + retirement_short | 22,281 | +1.49 | 1.52 | 1 |
| asia_income_eq | income_shortfall + retirement_short | 22,281 | +0.89 | 1.19 | 1 |
| retirement_plan | income_shortfall + retirement_short | 22,281 | +0.80 | 0.84 | 1 |
| mca | idle_cash + currency_mismatch | 8,357 | +0.75 | 0.55 | 1 |
| estate_referral | income_shortfall + spread_across_banks | 11,994 | +0.74 | 0.98 | 1 |
| bond_ladder | income_shortfall + currency_mismatch | 3,936 | +0.69 | 0.67 | 2 |
| income_multi | income_shortfall + retirement_short | 22,281 | +0.68 | 1.03 | 1 |
| estate_referral | legacy_unplanned + spread_across_banks | 6,988 | +0.68 | 0.43 | 2 |
| term_life | income_shortfall + spread_across_banks | 11,994 | +0.65 | 0.97 | 1 |
| mca | retirement_short + currency_mismatch | 13,327 | +0.64 | 0.58 | 2 |
| asia_income_eq | income_shortfall + currency_mismatch | 3,936 | +0.64 | 0.89 | 2 |
| whole_life_legacy | income_shortfall + spread_across_banks | 11,994 | +0.61 | 0.98 | 1 |

## Campaign products

Share of take-ups outside WoW (closed outcomes) that resolved a concern and were held 90 days: dci 20%, autocall_note 15%; every other product 60%. The campaign list is the bank's own (`interest.campaign_products`); it is used to measure pushed share, never as a model input.

## Consolidation and held-away wealth (E11, observable)

Held-out profiles by the held-away share the bank can see, which needs data-sharing consent. Consolidation's score, how often it is in the top 3, and its kept take-up rate in the window.

| Held-away share seen | Profiles | Mean score | In the top 3 | Kept take-up |
|---|---|---|---|---|
| no consent | 17,460 | 0.0029 | 7% | 0.26% |
| 0.00–0.20 | 18,476 | 0.0017 | 2% | 0.12% |
| 0.20–0.35 | 2,405 | 0.0089 | 29% | 1.08% |
| 0.35–0.50 | 875 | 0.0111 | 40% | 1.14% |
| 0.50 and above | 134 | 0.0139 | 51% | 1.49% |

The matching side works: consolidation rises with the held-away share. The consent rule (step 4, M5) and the consolidation uplift (step 6, M7) come later.

## Planted vs recovered (simulation only)

### E1: true concern-to-product fit

The expert model knows the main links only. The simulator also planted secondary links. Found: a positive concern weight in the outcome-weighted model (affinity). Lift: the heatmap value.

| Planted link | Links | Positive weight | Positive lift | Mean lift (pts) |
|---|---|---|---|---|
| expert | 15 | 80% | 93% | +0.91 |
| secondary | 20 | 65% | 80% | +0.23 |
| background | 155 | 17% | 36% | -0.05 |

Secondary links found: 65% (target >= 0.50); background pairs with a positive weight: 17%. The weight separates secondary links from background pairs with AUC 0.77. Rank correlation of lift with the true fit over all pairs: 0.43. Hit rate vs the expert model met: yes. **E1 recovered.**

Secondary links not found (weight 0 or below): concentration → bond_ladder (fit 0.33); income_shortfall → global_eq_fund (fit 0.39); income_shortfall → term_life (fit 0.44); legacy_unplanned → cp_note (fit 0.35); legacy_unplanned → retirement_plan (fit 0.49); protection_short → fd_ladder (fit 0.31); risk_above_profile → term_life (fit 0.44).

### E2: concern combinations

| Planted pair | Product | Planted fit lift | Profiles with both | Rank for product | Learned lift (pts) | Kept take-up, both | First only | Second only | Neither | Both, from main effects alone | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| maturity_coming + income_shortfall | bond_ladder | +0.30 | 14,571 | 24 of 45 | +0.05 | 2.57% | 0.77% | 1.49% | 0.38% | 3.04% | not found |
| retirement_short + income_shortfall | retirement_plan | +0.30 | 22,281 | 1 of 45 | +0.80 | 2.09% | 1.16% | 0.78% | 0.46% | 1.98% | found |
| concentration + risk_above_profile | cp_note | +0.25 | 16,523 | 7 of 45 | +0.07 | 0.58% | 0.33% | 0.21% | 0.11% | 0.65% | not found |
| legacy_unplanned + protection_short | whole_life_legacy | +0.30 | 1,758 | 3 of 45 | +0.38 | 2.05% | 1.07% | 0.21% | 0.24% | 0.96% | found |
| idle_cash + currency_mismatch | mca | +0.20 | 8,357 | 1 of 45 | +0.75 | 2.87% | 0.43% | 1.86% | 0.31% | 2.57% | found |

Target: rank <= 3 among the pairs learned for the product. **E2 partial** (3 of 5). In every planted pair, customers with both concerns take the product up and keep it more often than with either concern alone, so the signal is in the data. “From main effects alone” is first only x second only / neither: the rate a model with no pair term already gives. Where the observed rate is at or below it, a pair term has nothing to add.

### E3: sales push

| Pushed product | Planted resolve rate, pushed sales | Kept and resolved, all sales |
|---|---|---|
| autocall_note | 15% | 15% |
| dci | 20% | 20% |

| Method | Pushed share in the top 3 |
|---|---|
| Most popular products | 100.0% |
| Expert model (rule-based) | 0.0% |
| Filtering on raw sales | 48.7% |
| Filtering weighted by outcome | 0.3% |

The campaign list in `models.yaml` matches the planted pushed products: yes. **E3 recovered.**

### E11: held-away wealth, matching side

Held-out profiles whose true concern list includes spread across banks (28%): consolidation is in the top 3 for 24%, against 0.4% for the rest (AUC of the score 0.80). Planted uplift: +0.20 consolidation response per unit of held-away share, with consent. Status: matching side only: the consent rule is step 4 (M5), the uplift step 6 (M7).

## Choices made

- **Profiles over time, not one snapshot.** 10 month ends give 200,000 profiles, so the model learns from what followed a profile, never from a take-up that came before it.
- **Take-ups outside WoW only.** Take-ups after a WoW decision carry a tracking ID and reflect the logged policy; they are kept for step 6.
- **Weighted by outcome means kept and resolved.** A take-up counts if it resolved a concern and was held 90 days, both on file in `takeup`. Raw sales counts every take-up.
- **Campaign list in config.** `interest.campaign_products` (dci, autocall_note) is the bank's own list of campaign-sold products. It measures pushed share and is never a model input.
- **Neighbour count and weight tuned on validation customers** inside the training set (neighbours [25, 100, 400], weights [0.0, 0.1, 0.25, 0.5]).
- **New output contract `matching`** (`contracts/outputs.py`): per customer and product, the score and its three parts, the rank, the raw-sales score, the expert model's score and whether the expert model links the product to one of the customer's concerns. Rule-based and AI-based side by side.

## Findings and surprises

- **People like you adds little.** On validation the best blend beats the regression alone by 0.4 pts; on held-out customers, people like you alone reaches 39.7% against 42.0% for all three. Ten concern values per profile leave little for neighbours to add beyond the regression.
- **The combination signal earns its place**: affinity alone 40.3%, with concern pairs 41.9%.
- **Raw sales is the trap the design expects.** Filtering on raw sales puts a campaign product in the top 3 for 49% of profiles, and its hit rate on kept take-ups (36.0%) is no better than the expert model's.
- **Why some planted pairs rank low.** The simulator adds a pair's lift to appeal, on the probability scale; the regression works on the logit scale, where two main effects already multiply. For bond_ladder (kept take-up with both 2.57%, main effects alone 3.04%) and cp_note (kept take-up with both 0.58%, main effects alone 0.65%), the main effects already cover the joint rate, so the pair term has nothing left to learn. On held-out profiles with both concerns, the product is in the top 3 for bond_ladder 90% (one concern only 46%) and cp_note 5% (one concern only 1%); the rank above measures only the pair term.
- **Unplanned pairs score high too**, mostly with income shortfall (for example income shortfall + retirement short on the bond ladder). Customers with both concerns take up more of everything, so the pair term partly carries take-up volume. These lifts are learned from the take-ups, but they are not planted fit.

## Open items

1. **E2 partial: maturity_coming + income_shortfall → bond_ladder (rank 24), concentration + risk_above_profile → cp_note (rank 7).** Options: (a) accept and report as partial, since the model already scores these customers high through the main effects; (b) measure E2 as the model's joint effect (score with both concerns minus the sum of each alone), which credits main effects too; (c) fit pair terms on the probability scale, as the simulator adds them. Nothing was changed to move this number; your call.
2. **Customer split, not a time split.** Held-out customers' profiles span all month ends, the same as training. The model in use is steady across month ends (40%–44%); the expert model is not (33%–40%): the gap averages +4.2 pts over the first half of the month ends and +7.3 pts over the second. A strict time split (train on early month ends, test on late) can be added if you want it.
3. **Design default k = 25** (`interest.k_neighbours`) is kept in the config; tuning picked 400. With 25 neighbours the rates are too sparse to help.
4. **Dashboard fields (M8).** Step 3 methods in this order: Most popular products, Expert model (rule-based), Filtering on raw sales, Filtering weighted by outcome. The demo reads the raw-sales entry for its pushed share and the last entry as the model in use.

