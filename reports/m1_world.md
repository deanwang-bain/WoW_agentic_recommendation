# M1: world (customers, products, holdings)

*Illustrative, synthetic data.* Simulation only: this report reads the planted truth.

## Run
- Seed 20261203; 20,000 customers; history 2024-01-01 to 2026-12-31 (36 month ends).
- Shelf: 9 L1, 19 L2, 24 standing L3 plus 942 launched notes (6 a week).
- Tables: holdings 6,115,693 rows, transactions 4,405,877, concerns_rule 720,000.

## Segments (truth)
| segment | planted | realised |
|---|---|---|
| accumulator | 0.25 | 0.251 |
| delegator | 0.2 | 0.199 |
| planner | 0.2 | 0.198 |
| preserver | 0.15 | 0.147 |
| trader | 0.2 | 0.206 |

Trait means, realised (planted in brackets). Scores are clipped to [0, 1] and rates at 0, which moves a few means slightly.

| segment | self_direction | trades_per_month | app_sessions_week | rm_contacts_month | family_spend_share | yield_taste | anxiety_baseline |
|---|---|---|---|---|---|---|---|
| accumulator | 0.721 (0.72) | 4.996 (5.0) | 6.938 (7.0) | 0.504 (0.5) | 0.12 (0.12) | 0.346 (0.35) | 0.197 (0.2) |
| delegator | 0.2 (0.2) | 1.007 (1.0) | 3.007 (3.0) | 1.99 (2.0) | 0.081 (0.08) | 0.3 (0.3) | 0.4 (0.4) |
| planner | 0.5 (0.5) | 2.013 (2.0) | 3.999 (4.0) | 1.192 (1.2) | 0.251 (0.25) | 0.25 (0.25) | 0.301 (0.3) |
| preserver | 0.119 (0.12) | 0.607 (0.6) | 1.007 (1.0) | 1.808 (1.8) | 0.07 (0.07) | 0.449 (0.45) | 0.448 (0.45) |
| trader | 0.919 (0.92) | 19.942 (20.0) | 12.093 (12.0) | 0.202 (0.2) | 0.031 (0.03) | 0.599 (0.6) | 0.15 (0.15) |

## Observable profile by segment
| segment | age | dependants | CKA passed | has RM | consent | fact-find | risk profile |
|---|---|---|---|---|---|---|---|
| accumulator | 38.09 | 0.857 | 0.565 | 0.691 | 0.545 | 0.402 | 3.438 |
| delegator | 56.88 | 0.72 | 0.155 | 0.703 | 0.553 | 0.404 | 1.835 |
| planner | 42.00 | 2.002 | 0.361 | 0.684 | 0.561 | 0.392 | 2.946 |
| preserver | 66.13 | 0.407 | 0.105 | 0.7 | 0.535 | 0.409 | 2.324 |
| trader | 34.02 | 0.363 | 0.899 | 0.687 | 0.535 | 0.415 | 2.442 |

| tier | share | planted | median AUM (SGD) | median income (SGD) | has RM |
|---|---|---|---|---|---|
| premier_private_client | 0.149 | 0.15 | 3,947,906 | 989,792 | 1 |
| premier | 0.554 | 0.55 | 797,131 | 199,844 | 0.848 |
| emerging_affluent | 0.298 | 0.3 | 199,511 | 50,489 | 0.25 |

## True concerns by segment
Share of customers with the concern present (intensity above 0.15). Planted mean intensities are in `world.yaml: concern_means`; unlisted concerns have mean 0, so noise alone gives a small base rate.

| concern | accumulator | delegator | planner | preserver | trader |
|---|---|---|---|---|---|
| idle_cash | 0.998 | 0.167 | 0.848 | 0.168 | 0.623 |
| concentration | 0.949 | 0.164 | 0.151 | 0.153 | 1 |
| risk_above_profile | 0.158 | 0.627 | 0.159 | 0.164 | 0.996 |
| income_shortfall | 0.161 | 0.998 | 0.15 | 0.84 | 0.159 |
| maturity_coming | 0.168 | 0.996 | 0.156 | 0.172 | 0.153 |
| retirement_short | 0.626 | 0.99 | 0.913 | 0.15 | 0.158 |
| protection_short | 0.989 | 0.161 | 0.998 | 0.836 | 0.165 |
| currency_mismatch | 0.153 | 0.16 | 0.996 | 0.149 | 0.16 |
| legacy_unplanned | 0.157 | 0.158 | 0.158 | 0.999 | 0.149 |
| spread_across_banks | 0.154 | 0.161 | 0.153 | 0.991 | 0.163 |

## What the rules can measure
Each rule in `taxonomy.yaml` evaluated on `concerns_rule` as written, against the true concern. This is a check that the measurable inputs carry the planted signal, not the rule-based step itself (M3).

**2024-01-31**

| concern | rule fires | truly present | precision | recall |
|---|---|---|---|---|
| idle_cash | 0 | 0.604 | 0 | 0 |
| concentration | 0.347 | 0.529 | 0.918 | 0.601 |
| risk_above_profile | 0.135 | 0.424 | 0.98 | 0.312 |
| income_shortfall | 0 | 0.425 | 0 | 0 |
| maturity_coming | 0.126 | 0.121 | 0.544 | 0.566 |
| protection_short | 0.29 | 0.634 | 1 | 0.457 |
| legacy_unplanned | 0.095 | 0.28 | 0.853 | 0.29 |

**2026-12-31**

| concern | rule fires | truly present | precision | recall |
|---|---|---|---|---|
| idle_cash | 0.234 | 0.604 | 0.855 | 0.331 |
| concentration | 0.304 | 0.529 | 0.879 | 0.505 |
| risk_above_profile | 0.162 | 0.424 | 0.936 | 0.357 |
| income_shortfall | 0.151 | 0.425 | 0.916 | 0.326 |
| maturity_coming | 0.142 | 0.108 | 0.548 | 0.722 |
| protection_short | 0.29 | 0.634 | 1 | 0.457 |
| legacy_unplanned | 0.111 | 0.28 | 0.826 | 0.328 |

- **Idle cash and income shortfall** need the plan and the income need from the fact-find, so they are visible only for the 40% with one, and only after its date (all fact-finds fall in the last 24 months). Hence no firing at the start.
- **Risk above profile, protection and legacy** are measured with noise; mild true concerns stay below the rule thresholds, so recall is lower than precision.
- **Maturity coming** is time-bound: it counts as present when the customer cares and a maturity falls within 90 days. The rule also fires for large maturities of customers who do not care.
- **Three concerns have no rule** (retirement_short, currency_mismatch, spread_across_banks); only the AI-based model can infer them, from the E5 signals, RM notes and held-away data (M2–M3).

## Goals (truth) and stated goals
Share of customers holding each goal:

| goal | accumulator | delegator | planner | preserver | trader |
|---|---|---|---|---|---|
| wealth_accumulation | 0.998 | 0.3 | 0.874 | 0.992 | 0.683 |
| regular_income | 0.299 | 1 | 0.284 | 0.867 | 0.286 |
| capital_preservation | 0.956 | 0.689 | 0.287 | 0.294 | 1 |
| retirement | 0.634 | 0.994 | 0.916 | 0.623 | 0.161 |
| education_milestones | 0.171 | 0.176 | 0.996 | 0.164 | 0.177 |
| life_protection | 0.991 | 0.179 | 0.999 | 0.838 | 0.199 |
| legacy | 0.157 | 0.158 | 0.158 | 0.999 | 0.149 |

Goals that only an E5 signal reveals (no concern behind them), and stated goals on file:

| goal | held by | signal only | stated rows |
|---|---|---|---|
| wealth_accumulation | 0.769 | 0 | 6,186 |
| regular_income | 0.516 | 0 | 4,213 |
| capital_preservation | 0.683 | 0 | 5,532 |
| retirement | 0.662 | 0.111 | 5,337 |
| education_milestones | 0.335 | 0.04 | 2,714 |
| life_protection | 0.646 | 0.018 | 5,213 |
| legacy | 0.28 | 0 | 2,255 |

E5 signals by segment (observable; written to `profile_features` in M2):

| segment | new dependant | foreign tuition | family spend > 0.2 | over 50, no retirement plan |
|---|---|---|---|---|
| accumulator | 0.06 | 0.042 | 0.05 | 0.023 |
| delegator | 0.02 | 0.046 | 0.001 | 0.586 |
| planner | 0.146 | 0.341 | 0.743 | 0.049 |
| preserver | 0.009 | 0.04 | 0 | 0.57 |
| trader | 0.04 | 0.038 | 0 | 0.004 |

## Holdings
Share of AUM by L1, 2024-01-31:

| segment | bonds | deposits | equities | fx | insurance | metals | multi_asset | structured | cash |
|---|---|---|---|---|---|---|---|---|---|
| accumulator | 0.056 | 0.074 | 0.374 | 0.017 | 0.027 | 0.065 | 0.106 | 0.029 | 0.253 |
| delegator | 0.212 | 0.384 | 0.04 | 0.02 | 0.025 | 0.02 | 0.095 | 0.073 | 0.131 |
| planner | 0.114 | 0.144 | 0.196 | 0.106 | 0.028 | 0.03 | 0.179 | 0.009 | 0.193 |
| preserver | 0.214 | 0.349 | 0.061 | 0.024 | 0.043 | 0.091 | 0.086 | 0.01 | 0.123 |
| trader | 0.009 | 0.034 | 0.519 | 0.055 | 0.019 | 0.069 | 0.028 | 0.122 | 0.147 |

Share of AUM by L1, 2026-12-31:

| segment | bonds | deposits | equities | fx | insurance | metals | multi_asset | structured | cash |
|---|---|---|---|---|---|---|---|---|---|
| accumulator | 0.06 | 0.054 | 0.373 | 0.011 | 0.026 | 0.079 | 0.132 | 0.017 | 0.249 |
| delegator | 0.205 | 0.32 | 0.044 | 0.008 | 0.025 | 0.024 | 0.111 | 0.031 | 0.234 |
| planner | 0.115 | 0.143 | 0.207 | 0.065 | 0.027 | 0.035 | 0.204 | 0.002 | 0.202 |
| preserver | 0.207 | 0.254 | 0.065 | 0.015 | 0.042 | 0.105 | 0.099 | 0.002 | 0.21 |
| trader | 0.012 | 0.012 | 0.518 | 0.031 | 0.018 | 0.113 | 0.051 | 0.099 | 0.147 |

- **Cash builds up for customers who rarely invest themselves** (delegators, preservers, planners): 40% of maturities are paid to cash, and only self-directed customers put it back to work quickly. M1 has no RM or WoW contact; M2's RM-led history and logged decisions act on it.
- Products held at the end: median 8 per customer.
- Fixed-term share of AUM by true maturity intensity (end): 0: 0.10; 0–0.4: 0.19; above 0.4: 0.40.
- Largest market position / AUM by true concentration intensity (end): 0: 0.16; 0–0.4: 0.21; above 0.4: 0.29.

## Transactions
| side | channel | rows |
|---|---|---|
| buy | app | 1,850,606 |
| buy | auto | 65,336 |
| buy | rm | 283,999 |
| maturity | auto | 108,739 |
| sell | app | 1,826,394 |
| sell | rm | 270,803 |

| segment | trait trades/month | observed trades/month | trait self-direction | observed app share |
|---|---|---|---|---|
| accumulator | 4.996 | 4.944 | 0.721 | 0.808 |
| delegator | 1.007 | 1.03 | 0.2 | 0.435 |
| planner | 2.013 | 2.075 | 0.5 | 0.659 |
| preserver | 0.607 | 0.622 | 0.119 | 0.383 |
| trader | 19.94 | 19.11 | 0.919 | 0.944 |

- Each switch is two trades (a sale and a purchase), and customers with fewer than two tradable positions do not trade. Customers without an RM trade in the app, which lifts the app share above the self-direction trait for RM-reliant segments.

## Market path
| L1 | cumulative return | worst drawdown |
|---|---|---|
| fx | -0.053 | 0.058 |
| metals | 0.309 | 0.159 |
| bonds | 0.181 | 0.032 |
| equities | 0.208 | 0.189 |
| multi_asset | 0.264 | 0.117 |
| insurance | 0.114 | 0 |

- Months with equities more than 10% below their peak: 9. E8 uses these from M2. Fixed-term products accrue their yield and do not follow the path.

## Choices made in M1
These fill gaps the design leaves open. All values are in `configs/world.yaml`.

1. **Measurable inputs follow true intensity:** each is `a + b x intensity + noise` (`measurement`). Idle cash, concentration, risk above profile and maturities are built into the starting holdings, then move with the market and the customer's own trades.
2. **Concentration** (`max_exposure_share`) is the largest single market position or theme (products sharing an `adds_to`) over total AUM including cash. Product types deposit and insurance are excluded, as they carry no market exposure.
3. **Fixed-term products** (fd_ladder, dci, bond_ladder, single_bonds, cp_note, autocall_note) accrue their yield and do not follow the market path. At maturity 60% roll into a fresh term (for notes, the latest launch); the rest is paid to cash.
4. **Idle cash is put back to work** each month with probability 0.05 + 0.5 x self-direction, towards the customer's own target mix.
5. **Trades are switches** between two different tradable positions, value-weighted on both legs with a symmetric cap, so trading reshuffles a portfolio without pulling it towards equal weights.
6. **Fact-find visibility:** `planned_cash_share` and `stated_income_need` appear in `concerns_rule` only from the fact-find date. Fact-finds fall in the last 24 months.
7. **Maturity coming is time-bound in the truth:** the concern matters only when a maturity falls within 90 days. True intensities are otherwise fixed over the three years in M1.
8. **Goals:** a goal is held when a linked concern is present or an E5 signal implies it. Stated goals are the true goals of customers with a fact-find, in order of strength.
9. **Noise:** concern intensity has noise sd 0.15 and counts as present above 0.15. Protection cover noise sd is 0.8 years of income.

## Open items for M2
- **Write `profile_features`** with the E5 signals. They are held in memory in M1. M2 also writes take-up, app events, RM notes, decisions, outcomes and the stage and effect truth.
- **RM-led sales over the three years, with the logged policy in the last six months.** These act on the cash that builds up for RM-reliant customers (see Holdings).
- **E8 uses the equity drawdown months** shown above.
- **For review: concern prevalence.** Within a segment, a planted concern is present for nearly everyone. Noise alone gives about 15% of other customers each concern. This is realistic for mild concerns, but it caps precision for any model. A higher `concern_floor` would lower the base rate. Not changed without sign-off.
