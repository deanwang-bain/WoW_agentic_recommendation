# M3 Steps 1–2: segments, goals and concerns

*Illustrative, synthetic data.* Sections marked **simulation only** read the planted truth (`evaluation/truth_check.py`); everything else runs the same on real data.

As of 2026-12-31, 20,000 customers. Seed 20261203. Numbers come from `data/eval/metrics.json` (`uv run wow evaluate`).

## Summary

| Check | Value | Target | Status |
|---|---|---|---|
| Step 1 silhouette | 0.282 | >= 0.35 | **not met** |
| Step 1 month_on_month_stability | 0.958 | >= 0.85 | met |
| Step 1 smallest_segment_share | 0.122 | >= 0.05 | met |
| Step 2 precision_min | 0.969 | >= 0.70 | met |
| Step 2 calibration_error_max | 0.006 | <= 0.05 | met |
| Step 2 coverage | 1.000 | >= 0.90 | met |
| Step 1 adjusted Rand vs truth (simulation only) | 0.696 | >= 0.60 | met |
| E5 unstated goals found, lowest goal (simulation only) | 0.862 | >= 0.50 | recovered |

Not met: silhouette. See the findings below; nothing in the simulator was changed to move these numbers.

## Step 1, Who you are

**Rule-based:** tier, life stage and the main holding, as the RM tool shows them (`models.yaml: who.rule_based`). **AI-based:** Gaussian mixture (tied covariance, k = 5) on 90 days of behaviour (`profile_features`) and the product mix. Counts enter as log(1 + x), the product mix (nine L1 shares) as its first 2 principal components, and every input is standardized. No labels are used. Segments are then named without labels: each segment's average profile is scored against the business description in `who.names` and names are matched one to one.

| Check | Gaussian mixture | k-means baseline | Target |
|---|---|---|---|
| Silhouette | 0.282 | 0.283 | >= 0.35 |
| Month-on-month stability | 0.958 | 0.952 | >= 0.85 |
| Smallest segment share | 0.122 | 0.128 | >= 0.05 |
| Separation (closest centres, in within-segment spreads) | 4.01 | 4.06 | – |
| Mean membership probability of the assigned segment | 0.963 | – | – |
| Adjusted Rand vs truth (simulation only) | 0.696 | 0.695 | >= 0.60 |
| Named segment = true segment (simulation only) | 79% | 78% | – |

Stability refits the model at each month end and matches consecutive fits by overlap: 2026-10-31 95.9%, 2026-11-30 95.7%, 2026-12-31 95.8%.

### Segment profiles

| AI-based segment | Share | True share (sim only) | Self-direction | Trades/month | Sessions/week | RM contacts/month | Family spend | Deposits | Equities | Age | Has an RM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| accumulator | 26% | 25% | 0.79 | 5.18 | 7.53 | 0.36 | 0.12 | 0.05 | 0.41 | 38 | 68% |
| delegator | 24% | 20% | 0.25 | 1.16 | 2.65 | 1.95 | 0.08 | 0.34 | 0.11 | 60 | 100% |
| planner | 16% | 20% | 0.62 | 2.23 | 4.65 | 0.85 | 0.28 | 0.10 | 0.27 | 42 | 71% |
| preserver | 12% | 15% | 0.78 | 1.00 | 2.72 | 0.05 | 0.08 | 0.19 | 0.13 | 59 | 10% |
| trader | 21% | 21% | 0.93 | 20.03 | 12.95 | 0.14 | 0.03 | 0.01 | 0.52 | 34 | 68% |
| All | 100% | 100% | 0.66 | 6.28 | 6.41 | 0.74 | 0.11 | 0.14 | 0.30 | 46 | 69% |

### Covariance and inputs (label-free choices)

| Covariance | Silhouette | BIC | Smallest segment |
|---|---|---|---|
| full | 0.082 | 179,129 | 3% |
| tied (chosen) | 0.282 | 302,684 | 12% |
| diag | 0.083 | 215,435 | 6% |
| spherical | 0.279 | 309,383 | 12% |

Full and diagonal covariance win on BIC but put whole components on the spikes at zero in the count features (no trades, no RM contact), so their segments do not separate (silhouette below 0.1). Tied covariance was chosen on silhouette, without looking at the truth.

| Inputs | Silhouette | Smallest segment | ARI vs truth (sim only) |
|---|---|---|---|
| chosen inputs | 0.282 | 12% | 0.696 |
| without product mix | 0.336 | 11% | 0.610 |
| with tenure | 0.226 | 12% | 0.696 |

### Rule-based segment

Life stage, first match wins: Retired (age 65+); Pre-retirement (age 55+); Family (1+ dependants); Young professional (up to 34); Established. Main holding: the largest L1 class at 40% or more of holdings, otherwise Diversified. Example: “Premier · Family · Equities”.

Simulation only: 104 distinct rule-based segments; adjusted Rand vs the true behavioural segment 0.108 (life stage alone 0.211). Tier and life stage describe the customer but not how they behave; that is what the AI-based segment adds.

### AI-based vs true segment (simulation only)

| AI-based \ true | accumulator | delegator | planner | preserver | trader |
|---|---|---|---|---|---|
| accumulator | 4,809 | 32 | 378 | 4 | 57 |
| delegator | 9 | 2,696 | 183 | 1,990 | 0 |
| planner | 62 | 16 | 3,196 | 0 | 0 |
| preserver | 60 | 1,230 | 194 | 947 | 0 |
| trader | 82 | 0 | 0 | 0 | 4,055 |

## Step 2, What matters to you

**Rule-based:** the concern rules in `taxonomy.yaml`, evaluated on `concerns_rule`. **AI-based:** LightGBM, one per goal and concern (multi-label, one-vs-rest), on 72 inputs per customer: who they are, 90-day behaviour, what the rules read and the rule results, holdings (L1 mix, a retirement plan held, age over 50 with no pension), app events by type, and keyword text features from avatar asks and RM notes over 365 days.

Goal models learn from stated goals: 6,448 fact-finds train them (scores out of fold), 1,634 are held out for the checks, and 11,918 customers have no fact-find. Inputs that only a fact-find fills are left out (planned_cash_share, stated_income_need): with them the model would learn “has a fact-find” and fail on everyone else.

### Goals on held-out fact-finds (threshold 0.5)

| Goal | Stated | Precision | Recall | AUC | Calibration error | Precision without text | Recall without text |
|---|---|---|---|---|---|---|---|
| wealth_accumulation | 75% | 0.993 | 0.967 | 0.992 | 0.009 | 0.872 | 0.914 |
| regular_income | 53% | 0.969 | 0.958 | 0.991 | 0.011 | 0.878 | 0.691 |
| capital_preservation | 69% | 0.997 | 0.993 | 0.999 | 0.004 | 0.912 | 0.889 |
| retirement | 67% | 0.989 | 0.962 | 0.995 | 0.013 | 0.860 | 0.911 |
| education_milestones | 33% | 0.998 | 0.924 | 0.982 | 0.018 | 0.960 | 0.672 |
| life_protection | 64% | 0.988 | 0.983 | 0.998 | 0.007 | 0.937 | 0.902 |
| legacy | 28% | 1.000 | 0.938 | 0.987 | 0.009 | 0.908 | 0.546 |

Calibration error pooled over goals: 0.006 (without text 0.016). Coverage, at least one goal shown (stated or AI-based): 100.0% of customers; 100.0% of customers without a fact-find, where only the AI-based model can show goals.

### Goals for customers without a fact-find (simulation only)

The models never saw these customers' goals. Baseline: a goal shown when one of its rule-based concerns fires (rules see concerns, never goals).

| Goal | True share | AI-based precision | AI-based recall | AI-based calibration error | Rule-implied precision | Rule-implied recall |
|---|---|---|---|---|---|---|
| wealth_accumulation | 77% | 0.992 | 0.972 | 0.008 | – | 0.000 |
| regular_income | 51% | 0.973 | 0.950 | 0.012 | 0.757 | 0.220 |
| capital_preservation | 68% | 0.998 | 0.988 | 0.004 | 0.891 | 0.458 |
| retirement | 66% | 0.983 | 0.955 | 0.011 | – | 0.000 |
| education_milestones | 34% | 0.997 | 0.943 | 0.011 | – | 0.000 |
| life_protection | 65% | 0.984 | 0.985 | 0.004 | 1.000 | 0.103 |
| legacy | 28% | 0.994 | 0.928 | 0.010 | 0.678 | 0.142 |

### E5: goals visible only in behaviour (simulation only)

Customers without a fact-find who hold the goal only because of a behavioural signal (no linked concern present).

| Goal | Signal | Customers | Found by the AI-based model | Found by rules |
|---|---|---|---|---|
| life_protection | family_spend_share, new_dependant | 126 | 96% | 0% |
| education_milestones | foreign_tuition_payments | 150 | 100% | 0% |
| retirement | age_over_50_no_pension | 849 | 86% | 0% |

E5 status: **recovered** (target: AI-based recall >= 0.50 for every E5 goal, and above the rules).

### Concerns

Concerns have no labels. Each concern model learns from a weak label: the rule's result where all its inputs are on file, or, for the three concerns with no rule, a keyword mention (its own mention count is left out of its inputs). “Judged” is the share of customers whose weak label is known.

| Concern | Weak label | Judged | Rule-based shows | AI-based shows | Mentioned | AUC vs weak label |
|---|---|---|---|---|---|---|
| idle_cash | rule | 40% | 7% | 20% | 57% | 0.975 |
| concentration | rule | 100% | 29% | 29% | 52% | 1.000 |
| risk_above_profile | rule | 100% | 15% | 15% | 41% | 1.000 |
| income_shortfall | rule | 40% | 14% | 32% | 35% | 0.947 |
| maturity_coming | rule | 100% | 15% | 15% | 28% | 1.000 |
| retirement_short | keyword mention | 100% | – | 60% | 52% | 0.862 |
| protection_short | rule | 100% | 8% | 8% | 57% | 1.000 |
| currency_mismatch | keyword mention | 100% | – | 21% | 28% | 0.882 |
| legacy_unplanned | rule | 100% | 6% | 6% | 23% | 1.000 |
| spread_across_banks | keyword mention | 100% | – | 17% | 22% | 0.894 |

### Concerns against the truth at 2026-12-31 (simulation only)

| Concern | True share | Rule precision | Rule recall | AI precision | AI recall | AI or text precision | AI or text recall | AI AUC |
|---|---|---|---|---|---|---|---|---|
| idle_cash | 32% | 0.625 | 0.130 | 0.684 | 0.429 | 0.500 | 0.958 | 0.755 |
| concentration | 51% | 0.775 | 0.437 | 0.775 | 0.436 | 0.871 | 0.988 | 0.797 |
| risk_above_profile | 37% | 0.841 | 0.348 | 0.842 | 0.348 | 0.850 | 0.981 | 0.868 |
| income_shortfall | 36% | 0.823 | 0.307 | 0.854 | 0.754 | 0.835 | 0.907 | 0.936 |
| maturity_coming | 27% | 0.480 | 0.259 | 0.479 | 0.259 | 0.673 | 0.895 | 0.633 |
| retirement_short | 54% | – | – | 0.771 | 0.849 | 0.783 | 0.963 | 0.849 |
| protection_short | 34% | 0.999 | 0.227 | 0.999 | 0.226 | 0.531 | 0.888 | 0.837 |
| currency_mismatch | 29% | – | – | 0.884 | 0.650 | 0.864 | 0.923 | 0.866 |
| legacy_unplanned | 20% | 0.689 | 0.211 | 0.689 | 0.211 | 0.662 | 0.855 | 0.712 |
| spread_across_banks | 25% | – | – | 0.873 | 0.579 | 0.857 | 0.881 | 0.899 |

Rule-based concerns at 2026-06-30 (before the logged months) and at 2026-12-31:

| Concern | Precision before | Recall before | Precision 2026-12-31 | Recall 2026-12-31 |
|---|---|---|---|---|
| idle_cash | 0.842 | 0.238 | 0.625 | 0.130 |
| concentration | 0.841 | 0.508 | 0.775 | 0.437 |
| risk_above_profile | 0.867 | 0.356 | 0.841 | 0.348 |
| income_shortfall | 0.842 | 0.243 | 0.823 | 0.307 |
| maturity_coming | 0.504 | 0.272 | 0.480 | 0.259 |
| protection_short | 1.000 | 0.453 | 0.999 | 0.227 |
| legacy_unplanned | 0.796 | 0.311 | 0.689 | 0.211 |

## Choices made in M3

1. **Model outputs are contract tables.** New schemas in `contracts/outputs.py` for `segments`, `goal_scores` and `concern_scores` (`data/models/`), validated on write like every other table. No existing contract changed.
2. **Inputs to the segment model.** As listed in `who.features`; counts as log(1 + x), the product mix as 2 principal components, all standardized. Tenure was in the list at first and was dropped after the first M3 run (open item 1).
3. **Covariance: tied**, chosen on silhouette among full, tied, diag, spherical (table above). The truth was not used to choose.
4. **Naming without labels.** `who.names` writes each segment's business description in observable terms (higher or lower than other segments); age is used for naming only, never as an input.
5. **Rule-based segment** = tier · life stage · main holding (`who.rule_based`).
6. **Fact-find-only inputs are left out** of the goal and concern models, found from the data (columns never filled without a fact-find).
7. **Concern models learn from weak labels**: the rule where it can be judged, keyword mentions where there is no rule. A concern model never sees its own weak label as an input.
8. **Keyword fallback** (`matters.keywords`), over 365 days of avatar asks and RM notes. Written as a bank analyst would, but knowing the synthetic phrasing.
9. **Held-out fact-finds**: 20%, seeded; training fact-finds get out-of-fold scores (5 folds), so no stored score comes from a model that saw its label.
10. **One threshold** (0.5) for showing a goal or concern; calibration error in 10 equal-width bins.
11. **Settings added to `models.yaml`** (model settings, not truth): covariance, naming, rule-based segment, split, folds, threshold, text window, pension definition, LightGBM settings, keywords, and the E5 recall target (simulation only).

## Findings and surprises

- **RM coverage splits the RM-led customers.** The segment named preserver has an RM for 10% of customers, against 100% in the best-covered segment. Without an RM, delegators and preservers look alike in behaviour (low app use, few trades, no RM contact), so the mixture separates RM coverage rather than the two true segments. The confusion table shows the effect.
- **Silhouette 0.28.** Refits on other inputs: without product mix 0.34; with tenure 0.23. The product mix stays although it lowers silhouette: what customers choose to hold is behaviour. Behaviour is continuous and segments overlap at the edges, so a silhouette of 0.35 may be out of reach; stability is high and so is agreement with the truth.
- **Goal models are near perfect because the synthetic text is clean.** Avatar asks and RM notes name true concerns, and every goal follows from a concern or a behavioural signal. Without text, the lowest recall is 0.55 (legacy); real text will sit in between.
- **AI-based concerns add value only where the rule cannot judge.** Where every rule input is on file, the concern model reproduces the rule (AUC vs the rule 1.0). The gain is for customers without a fact-find (idle cash, income shortfall) and for the three concerns with no rule.
- **Old mentions go stale.** For idle_cash, protection_short, adding text mentions to the AI-based flag raises recall but cuts precision: customers said it when they had the concern, then a take-up resolved it (the text uses the starting concerns, as agreed in M2).

## Open items

1. **Silhouette below target (decided after M3).** Tenure was dropped from `who.features`: it is not behaviour and carries no segment structure. The 0.35 target stays and is reported as not met. RM coverage was not added as an input: it would segment by service model, not behaviour.
2. **The language-model text path** (`genai.yaml`) is not built; the keyword fallback runs. The keywords were written knowing the synthetic phrasing, so text results here are an upper bound.
3. **Dashboard fields (M8).** For goals, `value` = AI-based score and `conf` = the same probability; stated goals show value 1 with their priority. For concerns, a rule that fires is shown as rule-based; otherwise the AI-based score, with the latest matching text as evidence. Agreed; built at M8.

