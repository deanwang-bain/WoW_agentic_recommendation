# M2: take-up, events, decisions and the planted effects

*Illustrative, synthetic data.* Simulation only: this report reads the planted truth.

## What was generated
- Take-up over three years: 80,277 rows app 26,288, wow 24,225, rm 21,448, push 8,316 (source is simulation only: RM-led, self-directed in the app, pushed by the RM, after a WoW decision).
- App and avatar events: 13,176,825 over 12 months; 733,721 said to the avatar with text. RM notes: 266,672.
- Logged decisions (logging_v1): 1,086,240 from 2026-07-01 to 2026-12-31; 15.0% explored, 10.0% in the holdout, 83.5% delivered.
- Holdout customers: 9.7% (planted 10%). Every decision has a tracking ID, a propensity in (0, 1] and a holdout flag.

Decisions by trigger and action:

| trigger | nudge_to_execute | planning_help | portfolio_update | quiet | rm_handoff | show_products |
|---|---|---|---|---|---|---|
| execution | 79,246 | 958 | 1,019 | 1,069 | 262 | 9,488 |
| in_app (session) | 0 | 6,801 | 232,274 | 7,164 | 1,264 | 320,724 |
| life_and_calendar | 0 | 2,305 | 31 | 31 | 4 | 287 |
| market_moving | 0 | 3,216 | 227,681 | 3,156 | 587 | 29,194 |
| money_moving | 15,307 | 213 | 1,050 | 203 | 30 | 16,657 |
| portfolio_health | 0 | 1,675 | 30,213 | 1,750 | 251 | 92,130 |

## L2 take-up, raw and resolved (World tab)
| L2 | take-ups | resolved share | held 90 days |
|---|---|---|---|
| fd_ladder | 3,268 | 0.547 | 0.834 |
| mca | 2,776 | 0.696 | 0.874 |
| dci | 4,251 | 0.204 | 0.761 |
| gold_account | 1,723 | 0.459 | 0.808 |
| gold_etf | 4,457 | 0.527 | 0.839 |
| sd_bond_fund | 10,709 | 0.684 | 0.866 |
| bond_ladder | 4,088 | 0.754 | 0.886 |
| single_bonds | 336 | 0.193 | 0.739 |
| global_eq_fund | 4,738 | 0.51 | 0.825 |
| asia_income_eq | 4,153 | 0.643 | 0.86 |
| income_multi | 5,935 | 0.715 | 0.885 |
| balanced_fund | 8,649 | 0.756 | 0.886 |
| cp_note | 1,132 | 0.518 | 0.827 |
| autocall_note | 4,629 | 0.162 | 0.746 |
| term_life | 9,347 | 0.687 | 0.867 |
| retirement_plan | 3,152 | 0.791 | 0.893 |
| whole_life_legacy | 1,919 | 0.767 | 0.888 |
| estate_referral | 2,982 | 0.59 | 0.843 |
| consolidation | 2,033 | 0.526 | 0.832 |

Resolved and held are known 90 days after the take-up, so the last three months are open.

## Planted effects in the data
### E1 True fit beyond the expert model
Explored product decisions (the product is drawn at random from what passes the rules). Booking rate by the strongest true link between the product and the customer's concerns; undelivered rows are the holdout and pushes over the cap.

| link | mean (not delivered) | mean (delivered) | size (not delivered) | size (delivered) |
|---|---|---|---|---|
| expert | 0.004 | 0.071 | 6,271 | 32,716 |
| secondary | 0.002 | 0.047 | 4,067 | 21,328 |
| background | 0 | 0.011 | 7,817 | 45,135 |

Secondary links the expert model does not know: idle_cash → gold_account (0.43); idle_cash → gold_etf (0.36); concentration → bond_ladder (0.33); concentration → asia_income_eq (0.47); risk_above_profile → gold_etf (0.50); risk_above_profile → term_life (0.44); income_shortfall → global_eq_fund (0.39); income_shortfall → term_life (0.44); maturity_coming → cp_note (0.30); maturity_coming → whole_life_legacy (0.33); retirement_short → gold_etf (0.34); retirement_short → global_eq_fund (0.40); protection_short → fd_ladder (0.31); protection_short → global_eq_fund (0.41); currency_mismatch → income_multi (0.40); currency_mismatch → cp_note (0.50); legacy_unplanned → cp_note (0.35); legacy_unplanned → retirement_plan (0.49); spread_across_banks → bond_ladder (0.46); spread_across_banks → retirement_plan (0.35).

### E2 Concern combinations
Delivered shows of the combination product (all decisions, not only explored ones), and resolved share of its take-ups when both concerns are present.

| combination | lift | booked, both | booked, one | shows, both | resolved, both |
|---|---|---|---|---|---|
| maturity_coming + income_shortfall → bond_ladder | 0.3 | 0.094 | 0.053 | 6,097 | 0.968 |
| retirement_short + income_shortfall → retirement_plan | 0.3 | 0.076 | 0.054 | 1,099 | 1 |
| concentration + risk_above_profile → cp_note | 0.25 | 0.059 | 0.019 | 320 | 0.557 |
| legacy_unplanned + protection_short → whole_life_legacy | 0.3 | 0.079 | 0.05 | 5,369 | 1 |
| idle_cash + currency_mismatch → mca | 0.2 | 0.091 | 0.032 | 942 | 0.936 |

### E3 Products pushed without resolving concerns
Sales history outside WoW (first four columns), and explored WoW shows of the product (last two).

| product | share of take-ups, customers it is pushed to | share of take-ups, others | resolved | planted resolve rate | explored WoW shows: booked | shows |
|---|---|---|---|---|---|---|
| dci | 0.106 | 0.006 | 0.204 | 0.2 | 0.027 | 1,195 |
| autocall_note | 0.113 | 0.001 | 0.162 | 0.15 | 0.125 | 8 |

Other products in the history resolve 0.64 of the time, and explored shows of other products book 0.039. Raw take-up favours the pushed products; outcomes do not.

### E4 Type preference
| customers | account | bond | deposit | etf | fund | insurance | service | structured |
|---|---|---|---|---|---|---|---|---|
| others | 0.019 | 0.065 | 0.069 | 0.092 | 0.42 | 0.19 | 0.047 | 0.097 |
| yield seekers | 0.023 | 0.045 | 0.082 | 0.058 | 0.393 | 0.169 | 0.078 | 0.152 |

deposit, structured make up 23.4% of yield seekers' take-ups and 16.6% of others'; bond, etf, fund 57.8% of others' and 49.6% of yield seekers'.

### E5 Unstated goals visible in behaviour
| goal | held, signal on | held, signal off | signal only (no concern) |
|---|---|---|---|
| life_protection | 0.995 | 0.578 | 0.018 |
| education_milestones | 1 | 0.261 | 0.04 |

The rules see concerns, never goals; these goals show up in `profile_features` and the customer table.

### E6 Stage dynamics
Daily transitions over the event months, from the true stages: largest gap to the planted matrix 0.0011.

| stage | planted long-run share | realised share of days | sessions per customer-day |
|---|---|---|---|
| monitor_review | 0.591 | 0.591 | 0.569 |
| plan | 0.106 | 0.106 | 1.14 |
| understand | 0.127 | 0.127 | 1.228 |
| optimize | 0.115 | 0.115 | 1.422 |
| transact | 0.062 | 0.062 | 1.894 |

Events by true stage (share of each stage's events):

| event | monitor_review | plan | understand | optimize | transact |
|---|---|---|---|---|---|
| ask_cash | 0.035 | 0.077 | 0.036 | 0.145 | 0.029 |
| ask_education_ret | 0.018 | 0.193 | 0.009 | 0.019 | 0.01 |
| ask_why_moved | 0.058 | 0.027 | 0.256 | 0.041 | 0.014 |
| compare_products | 0.027 | 0.048 | 0.036 | 0.29 | 0.078 |
| idle_7d | 0.02 | 0.007 | 0.007 | 0.005 | 0.003 |
| open_alert | 0.23 | 0.041 | 0.116 | 0.027 | 0.028 |
| open_order_ticket | 0.027 | 0.019 | 0.018 | 0.097 | 0.294 |
| open_overview | 0.381 | 0.106 | 0.145 | 0.085 | 0.054 |
| read_house_view | 0.107 | 0.048 | 0.179 | 0.116 | 0.029 |
| request_rm | 0.027 | 0.087 | 0.018 | 0.048 | 0.078 |
| submit_order | 0.009 | 0.01 | 0.009 | 0.01 | 0.343 |
| use_goal_planner | 0.018 | 0.289 | 0.009 | 0.019 | 0.01 |
| view_exposure | 0.044 | 0.048 | 0.162 | 0.097 | 0.029 |

### E7 Maturity timing
Maturities inside the logged months with a reminder. Lead times other than the default (5 days) come from exploration. Planted: base 0.35, +0.2 at 25–35 days, +0.03 under 7 days.

| lead days | reinvested | maturities |
|---|---|---|
| 1–6 | 0.387 | 10,442 |
| 7–14 | 0.385 | 322 |
| 15–24 | 0.475 | 326 |
| 25–35 | 0.524 | 347 |
| 36–45 | 0.517 | 259 |
| not contacted (holdout, over cap) | 0.353 | 2,999 |

### E8 Anxiety after a drawdown
Anxious months (equities fell while beyond the drawdown threshold the month before): 2026-03, 2026-05, 2026-07, 2026-08, 2026-11, 2026-12.

Delivered product pushes, by the customer's true E8 state that day. Early redemption is read from the booking that carries the push's tracking ID where there is one; bookings in the last three months are still open.

| state | idea pushes | engaged | booked | bookings with a known 90 days | redeemed within 90 days |
|---|---|---|---|---|---|
| calm | 79,192 | 0.17 | 0.032 | 1,481 | 0.129 |
| anxious | 31,201 | 0.101 | 0.026 | 537 | 0.209 |

Planted: engagement -0.05 and early redemption +0.10 for product pushes to anxious customers. Anxious customers also differ in segment, so the calm row is a comparison, not a control.

### E9 Bookings through the RM
| segment | bookings | rm_share | lag_days_rm | lag_days_app | share with an RM |
|---|---|---|---|---|---|
| accumulator | 8,558 | 0 | – | 2 | 0.691 |
| delegator | 2,307 | 0.659 | 8 | 1 | 0.703 |
| planner | 4,564 | 0 | – | 1 | 0.684 |
| preserver | 3,079 | 0.652 | 8 | 1 | 0.7 |
| trader | 5,717 | 0 | – | 2 | 0.687 |

Bookings that follow a WoW decision. Planted: delegator, preserver book through the RM 2–14 days later; every one carries the decision's tracking ID, so attribution does not depend on the channel.

### E10 Push fatigue
Opt-outs per customer-week by delivered pushes that week (6 = six or more):

| pushes | opt-out rate | customer-weeks |
|---|---|---|
| 1 | 0.001 | 198,895 |
| 2 | 0.001 | 68,308 |
| 3 | 0.011 | 15,756 |
| 4 | 0.019 | 1,885 |
| 5 | 0.03 | 500 |
| 6 | 0.067 | 105 |

By the randomized weekly cap:

| policy | customers | opt-outs per customer |
|---|---|---|
| logging_v1:cap1 | 5,048 | 0.016 |
| logging_v1:cap2 | 5,085 | 0.013 |
| logging_v1:cap3 | 4,967 | 0.035 |
| logging_v1:cap6 | 4,900 | 0.039 |

Planted: +0.01 opt-out per push beyond 2 a week, on a base of 0.001 a week.

### E11 Consolidation, held-away wealth and consent
Booking rate of delivered consolidation decisions by consent and the true held-away share at the month end before the decision (consolidation is offered when the visible share is above 0.3, otherwise only by exploration):

| held-away share | booked, no consent | booked, consent | decisions, no consent | decisions, consent |
|---|---|---|---|---|
| 0–0.20 | 0.009 | 0.023 | 4,268 | 5,339 |
| 0.20–0.35 | 0.016 | 0.08 | 501 | 1,867 |
| 0.35–0.50 | 0.021 | 0.087 | 141 | 1,720 |
| above 0.50 | 0 | 0.125 | 23 | 160 |

Planted: +0.2 per unit of held-away share, consent required; base 0.01.

## Responses by true stage
Delivered product decisions by the customer's true stage on the day (logging_v1 does not gate by stage):

| true stage | decisions | engaged | booked |
|---|---|---|---|
| monitor_review | 215,325 | 0.199 | 0.026 |
| plan | 45,474 | 0.342 | 0.058 |
| understand | 56,252 | 0.308 | 0.048 |
| optimize | 52,017 | 0.485 | 0.125 |
| transact | 29,993 | 0.556 | 0.192 |

Rule-based stage logged with each decision against the true stage (row shares):

| rule-based stage | monitor_review | plan | understand | optimize | transact |
|---|---|---|---|---|---|
| monitor_review | 0.572 | 0.086 | 0.141 | 0.138 | 0.064 |
| plan | 0.477 | 0.192 | 0.142 | 0.136 | 0.052 |
| transact | 0.535 | 0.081 | 0.11 | 0.12 | 0.154 |

## Choices made in M2
These fill gaps the design leaves open. Values are in `configs/world.yaml` (world) and `configs/policies.yaml: logged_policy` (the logged policy).

1. **True fit (E1):** each expert link draws a fit in [0.55, 0.75]; each concern gets 2 secondary links in [0.3, 0.5], never to a pushed product or a service; every other pair is 0.02.
2. **Sales outside WoW:** RM-led sales at RM contacts (5% of contacts) and self-directed take-up in the app (8% a month times self-direction), pulled by the customer's concerns times the true fit, with E4 weights of 1.8. Pushed products (E3) are sold by RMs to customers with the listed concerns at the listed yearly rates.
3. **Resolved and held:** resolved with probability 0.15 + 0.9 × fit (pushed sales use their planted resolve rate); redeemed within 90 days with probability 0.05 if resolved, 0.3 if not. Early redemptions show up as sales. Term life adds cover (no money moves), consolidation moves held-away wealth in, the estate referral records nominations.
4. **E7 throughout:** M1's fixed rollover share is gone. Every maturity is reinvested with the planted base rate plus the E7 uplift of a contact. Before the logged months 50% of customers with an RM get an RM call at a random lead; inside them only a delivered WoW reminder counts. The uplift is linear between the planted points and fades back by 60 days.
5. **Stages and events:** one true stage per customer per day (E6); session rates by stage are scaled so the app-session trait holds on average; events in a session come from the stage's emission table. Events are not tied one-to-one to transactions: app trades in the history are not replayed as order events.
6. **Anxiety (E8):** after a month in which equities fell while more than 10% below their peak, each customer is anxious for the next month with probability anxiety_baseline × 1.5; anxious customers open the app more and check alerts and ask why things moved.
7. **logging_v1:** triggers as in `logged_policy`; the rule-based stage is the latest anchor in 7 days; products from the expert model that pass suitability, CKA and ticket size; exploration over every passing option (maturities: over the lead, [1, 45] days); customer-level holdout; a weekly push cap randomized over [1, 2, 3, 6] (in the policy name). It does not gate by stage, cool off or apply materiality: those are step 6 rules to evaluate in M7.
8. **Responses:** opens by channel; engagement and bookings scale with the true stage (world.yaml: response_process); bookings by true fit and E4. A decision's outcome is the booking that carries its tracking ID, or else an organic booking (no tracking ID) of the same product in its window, so delivered minus holdout is WoW's effect and no booking counts for two decisions. Windows running past the end of the history are censored.
9. **Text:** avatar asks name a fitting true concern most of the time; RM notes name a true concern more often than not. These are the only text sources for the three concerns without a rule.
10. **Held-away wealth (E11):** a true share driven by spread_across_banks; visible in `profile_features` with consent only, with noise. Consolidation moves part of it in.
11. **Cash is refilled from income** towards each customer's cash target (plan plus the idle-cash measurement), so take-ups paid from cash do not wipe out the idle-cash signal.
12. **Concerns change over time:** kept take-ups lower true concerns (see Concerns over time), and the customer's pull towards products, E3 pushes and cash target follow from that day.

## Concerns over time
Kept take-ups lower true concerns from their date (`truth_concerns` holds the starting rows plus a dated row for each change, so the rules can be compared with the truth on the same date):

- A take-up that resolves a concern lowers the best-fitting concern the customer has (both for a combination product, E2): a position by its share of AUM over the concern's `resolve_full_share`, matched to how fast that concern's measured input moves; an estate referral fully.
- The protection gap and wealth held elsewhere are states: any kept cover lowers the first by the years of income it adds, and any kept consolidation lowers the second by the share of wealth moved in, each over its measurement slope.
- Idle cash is a tendency: purchases spend the cash and income rebuilds it, 50% of the shortfall below the cash target a month, at most 100% of the month's income. Only a take-up that resolves idle cash lowers the tendency.
- Below the concern floor (0.15) a concern is gone.

| concern | present at the start | lowered by a take-up | gone | present at the end | mean intensity, start | mean intensity, end |
|---|---|---|---|---|---|---|
| idle_cash | 12,081 | 7,645 | 5,598 | 6,483 | 0.428 | 0.365 |
| concentration | 10,579 | 5,197 | 366 | 10,213 | 0.477 | 0.449 |
| risk_above_profile | 8,489 | 4,203 | 1,141 | 7,348 | 0.403 | 0.381 |
| income_shortfall | 8,492 | 4,258 | 1,222 | 7,270 | 0.434 | 0.411 |
| maturity_coming | 6,557 | 2,393 | 1,182 | 5,375 | 0.423 | 0.399 |
| retirement_short | 11,779 | 2,608 | 945 | 10,834 | 0.383 | 0.367 |
| protection_short | 12,687 | 7,362 | 5,822 | 6,865 | 0.476 | 0.407 |
| currency_mismatch | 6,436 | 1,954 | 644 | 5,792 | 0.428 | 0.411 |
| legacy_unplanned | 5,593 | 2,388 | 1,630 | 3,963 | 0.448 | 0.401 |
| spread_across_banks | 5,601 | 1,292 | 617 | 4,984 | 0.37 | 0.341 |

Rules against the truth on the same date:

| concern | rule fires (2026-06-30) | truly present (2026-06-30) | precision (2026-06-30) | recall (2026-06-30) | rule fires (2026-12-31) | truly present (2026-12-31) | precision (2026-12-31) | recall (2026-12-31) |
|---|---|---|---|---|---|---|---|---|
| idle_cash | 0.117 | 0.414 | 0.842 | 0.238 | 0.068 | 0.324 | 0.625 | 0.13 |
| concentration | 0.315 | 0.521 | 0.841 | 0.508 | 0.288 | 0.511 | 0.775 | 0.437 |
| risk_above_profile | 0.161 | 0.392 | 0.867 | 0.356 | 0.152 | 0.367 | 0.841 | 0.348 |
| income_shortfall | 0.11 | 0.382 | 0.842 | 0.243 | 0.136 | 0.363 | 0.823 | 0.307 |
| maturity_coming | 0.156 | 0.113 | 0.504 | 0.698 | 0.145 | 0.101 | 0.48 | 0.689 |
| protection_short | 0.235 | 0.519 | 1 | 0.453 | 0.078 | 0.343 | 0.999 | 0.227 |
| legacy_unplanned | 0.094 | 0.24 | 0.796 | 0.311 | 0.061 | 0.198 | 0.689 | 0.211 |

Cash above plan, customers with a fact-find: on 2026-06-30 a median +0.086 of AUM for those who truly have idle cash (the truth implies +0.088), +0.001 for the others; at the end +0.039 (truth +0.073) and -0.000. During the logged months WoW bookings spend cash faster than income rebuilds it, so the idle-cash rule finds fewer of them by the end. The customers who still have a concern at the end are those with milder gaps (the larger ones were closed), which also lowers recall for protection and legacy.


## Open items
1. **Text and events use the starting concerns.** App events, avatar asks and RM notes are drawn before the history, so a customer can still ask about a concern a take-up resolved. Fine for M3 weak labels; worth knowing when reading text features against `truth_concerns` late in the history.
2. **Target mixes do not change.** Redeploys still head for the starting mix, so a lowered concentration can drift back a little in the measured inputs.
3. **When to evaluate the rules in M3.** At the month before the logged months the measured inputs track the truth best; at the end WoW has just spent idle cash. Report both.
4. **Sample sizes for M7.** Exploration gives about 250 maturity reminders per lead band and a few hundred customer-weeks above three pushes: enough to see E7 and E10, noisy for fine-grained curves.
