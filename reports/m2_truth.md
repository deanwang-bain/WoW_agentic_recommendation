# M2: take-up, events, decisions and the planted effects

*Illustrative, synthetic data.* Simulation only: this report reads the planted truth.

## What was generated
- Take-up over three years: 71,223 rows app 23,314, wow 20,176, rm 19,651, push 8,082 (source is simulation only: RM-led, self-directed in the app, pushed by the RM, after a WoW decision).
- App and avatar events: 13,176,825 over 12 months; 733,721 said to the avatar with text. RM notes: 266,672.
- Logged decisions (logging_v1): 1,093,543 from 2026-07-01 to 2026-12-31; 15.0% explored, 9.9% in the holdout, 83.4% delivered.
- Holdout customers: 9.7% (planted 10%). Every decision has a tracking ID, a propensity in (0, 1] and a holdout flag.

Decisions by trigger and action:

| trigger | nudge_to_execute | planning_help | portfolio_update | quiet | rm_handoff | show_products |
|---|---|---|---|---|---|---|
| execution | 79,221 | 1,135 | 1,084 | 1,073 | 180 | 9,349 |
| in_app (session) | 0 | 7,346 | 221,105 | 7,486 | 991 | 331,299 |
| life_and_calendar | 0 | 2,303 | 37 | 29 | 3 | 286 |
| market_moving | 0 | 3,465 | 227,505 | 3,343 | 463 | 28,851 |
| money_moving | 12,409 | 157 | 850 | 177 | 35 | 14,039 |
| portfolio_health | 0 | 1,919 | 35,040 | 1,846 | 201 | 100,316 |

## L2 take-up, raw and resolved (World tab)
| L2 | take-ups | resolved share | held 90 days |
|---|---|---|---|
| fd_ladder | 2,818 | 0.572 | 0.847 |
| mca | 2,535 | 0.728 | 0.881 |
| dci | 4,351 | 0.205 | 0.76 |
| gold_account | 1,656 | 0.516 | 0.83 |
| gold_etf | 3,785 | 0.529 | 0.837 |
| sd_bond_fund | 8,541 | 0.695 | 0.872 |
| bond_ladder | 3,293 | 0.776 | 0.893 |
| single_bonds | 271 | 0.167 | 0.683 |
| global_eq_fund | 4,080 | 0.508 | 0.829 |
| asia_income_eq | 3,401 | 0.662 | 0.866 |
| income_multi | 5,292 | 0.752 | 0.885 |
| balanced_fund | 6,862 | 0.756 | 0.885 |
| cp_note | 849 | 0.529 | 0.819 |
| autocall_note | 4,145 | 0.145 | 0.732 |
| term_life | 9,776 | 0.687 | 0.871 |
| retirement_plan | 2,550 | 0.805 | 0.904 |
| whole_life_legacy | 1,693 | 0.792 | 0.884 |
| estate_referral | 3,264 | 0.609 | 0.849 |
| consolidation | 2,061 | 0.524 | 0.827 |

Resolved and held are known 90 days after the take-up, so the last three months are open.

## Planted effects in the data
### E1 True fit beyond the expert model
Explored product decisions (the product is drawn at random from what passes the rules). Booking rate by the strongest true link between the product and the customer's concerns; undelivered rows are the holdout and pushes over the cap.

| link | mean (not delivered) | mean (delivered) | size (not delivered) | size (delivered) |
|---|---|---|---|---|
| expert | 0.004 | 0.06 | 7,435 | 41,231 |
| secondary | 0.002 | 0.036 | 4,146 | 22,923 |
| background | 0.001 | 0.009 | 6,362 | 34,824 |

Secondary links the expert model does not know: idle_cash → gold_account (0.43); idle_cash → gold_etf (0.36); concentration → bond_ladder (0.33); concentration → asia_income_eq (0.47); risk_above_profile → gold_etf (0.50); risk_above_profile → term_life (0.44); income_shortfall → global_eq_fund (0.39); income_shortfall → term_life (0.44); maturity_coming → cp_note (0.30); maturity_coming → whole_life_legacy (0.33); retirement_short → gold_etf (0.34); retirement_short → global_eq_fund (0.40); protection_short → fd_ladder (0.31); protection_short → global_eq_fund (0.41); currency_mismatch → income_multi (0.40); currency_mismatch → cp_note (0.50); legacy_unplanned → cp_note (0.35); legacy_unplanned → retirement_plan (0.49); spread_across_banks → bond_ladder (0.46); spread_across_banks → retirement_plan (0.35).

### E2 Concern combinations
Delivered shows of the combination product (all decisions, not only explored ones), and resolved share of its take-ups when both concerns are present.

| combination | lift | booked, both | booked, one | shows, both | resolved, both |
|---|---|---|---|---|---|
| maturity_coming + income_shortfall → bond_ladder | 0.3 | 0.086 | 0.06 | 5,968 | 0.971 |
| retirement_short + income_shortfall → retirement_plan | 0.3 | 0.084 | 0.055 | 1,125 | 1 |
| concentration + risk_above_profile → cp_note | 0.25 | 0.061 | 0.042 | 228 | 0.529 |
| legacy_unplanned + protection_short → whole_life_legacy | 0.3 | 0.073 | 0.036 | 6,320 | 1 |
| idle_cash + currency_mismatch → mca | 0.2 | 0.061 | 0.013 | 2,300 | 0.932 |

### E3 Products pushed without resolving concerns
Sales history outside WoW (first four columns), and explored WoW shows of the product (last two).

| product | share of take-ups, customers it is pushed to | share of take-ups, others | resolved | planted resolve rate | explored WoW shows: booked | shows |
|---|---|---|---|---|---|---|
| dci | 0.111 | 0.003 | 0.205 | 0.2 | 0.03 | 999 |
| autocall_note | 0.103 | 0.001 | 0.145 | 0.15 | – | 0 |

Other products in the history resolve 0.65 of the time, and explored shows of other products book 0.037. Raw take-up favours the pushed products; outcomes do not.

### E4 Type preference
| customers | account | bond | deposit | etf | fund | insurance | service | structured |
|---|---|---|---|---|---|---|---|---|
| others | 0.023 | 0.058 | 0.068 | 0.084 | 0.405 | 0.204 | 0.051 | 0.107 |
| yield seekers | 0.024 | 0.041 | 0.083 | 0.059 | 0.348 | 0.189 | 0.1 | 0.156 |

deposit, structured make up 23.9% of yield seekers' take-ups and 17.5% of others'; bond, etf, fund 54.7% of others' and 44.8% of yield seekers'.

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
| 1–6 | 0.373 | 8,501 |
| 7–14 | 0.405 | 247 |
| 15–24 | 0.431 | 281 |
| 25–35 | 0.559 | 256 |
| 36–45 | 0.532 | 220 |
| not contacted (holdout, over cap) | 0.329 | 2,446 |

### E8 Anxiety after a drawdown
Anxious months (equities fell while beyond the drawdown threshold the month before): 2026-03, 2026-05, 2026-07, 2026-08, 2026-11, 2026-12.

Delivered product pushes, by the customer's true E8 state that day. Early redemption is read from the booking that carries the push's tracking ID where there is one; bookings in the last three months are still open.

| state | idea pushes | engaged | booked | bookings with a known 90 days | redeemed within 90 days |
|---|---|---|---|---|---|
| calm | 82,966 | 0.17 | 0.027 | 1,355 | 0.131 |
| anxious | 31,996 | 0.101 | 0.023 | 498 | 0.201 |

Planted: engagement -0.05 and early redemption +0.10 for product pushes to anxious customers. Anxious customers also differ in segment, so the calm row is a comparison, not a control.

### E9 Bookings through the RM
| segment | bookings | rm_share | lag_days_rm | lag_days_app | share with an RM |
|---|---|---|---|---|---|
| accumulator | 6,875 | 0 | – | 2 | 0.691 |
| delegator | 2,115 | 0.655 | 8 | 2 | 0.703 |
| planner | 4,513 | 0 | – | 1 | 0.684 |
| preserver | 3,046 | 0.677 | 8 | 2 | 0.7 |
| trader | 3,627 | 0 | – | 1 | 0.687 |

Bookings that follow a WoW decision. Planted: delegator, preserver book through the RM 2–14 days later; every one carries the decision's tracking ID, so attribution does not depend on the channel.

### E10 Push fatigue
Opt-outs per customer-week by delivered pushes that week (6 = six or more):

| pushes | opt-out rate | customer-weeks |
|---|---|---|
| 1 | 0.001 | 199,842 |
| 2 | 0.001 | 69,396 |
| 3 | 0.01 | 16,308 |
| 4 | 0.024 | 2,003 |
| 5 | 0.025 | 483 |
| 6 | 0.039 | 128 |

By the randomized weekly cap:

| policy | customers | opt-outs per customer |
|---|---|---|
| logging_v1:cap1 | 5,048 | 0.016 |
| logging_v1:cap2 | 5,085 | 0.014 |
| logging_v1:cap3 | 4,967 | 0.034 |
| logging_v1:cap6 | 4,900 | 0.041 |

Planted: +0.01 opt-out per push beyond 2 a week, on a base of 0.001 a week.

### E11 Consolidation, held-away wealth and consent
Booking rate of delivered consolidation decisions by consent and the true held-away share at the month end before the decision (consolidation is offered when the visible share is above 0.3, otherwise only by exploration):

| held-away share | booked, no consent | booked, consent | decisions, no consent | decisions, consent |
|---|---|---|---|---|
| 0–0.20 | 0.007 | 0.019 | 4,626 | 5,638 |
| 0.20–0.35 | 0.011 | 0.078 | 559 | 2,192 |
| 0.35–0.50 | 0.005 | 0.093 | 200 | 1,966 |
| above 0.50 | 0.043 | 0.134 | 23 | 246 |

Planted: +0.2 per unit of held-away share, consent required; base 0.01.

## Responses by true stage
Delivered product decisions by the customer's true stage on the day (logging_v1 does not gate by stage):

| true stage | decisions | engaged | booked |
|---|---|---|---|
| monitor_review | 223,616 | 0.199 | 0.02 |
| plan | 47,512 | 0.346 | 0.047 |
| understand | 58,365 | 0.311 | 0.038 |
| optimize | 53,460 | 0.485 | 0.102 |
| transact | 30,980 | 0.553 | 0.156 |

Rule-based stage logged with each decision against the true stage (row shares):

| rule-based stage | monitor_review | plan | understand | optimize | transact |
|---|---|---|---|---|---|
| monitor_review | 0.572 | 0.086 | 0.141 | 0.137 | 0.064 |
| plan | 0.478 | 0.193 | 0.142 | 0.135 | 0.051 |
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

## Open items for M3
1. **Idle cash drains.** At the end, customers with a fact-find and a true idle-cash concern hold a median -0.038 of AUM in cash above plan (planted target +0.099); others -0.010. Take-ups are paid from cash and nothing refills it, so the rule (`cash_share - planned_cash_share > 0.05`) catches 5.4% of true cases. Proposal: a monthly top-up from income towards each customer's cash target (a new world.yaml setting). Not changed without approval.
2. **Take-ups close measurable gaps, the truth does not move.** 9,776 protection take-ups added cover and estate referrals recorded nominations, so the protection and legacy rules fire less by the end (recall 14.1% and 14.2%), while `truth_concerns` is fixed at the start of the history. Proposal: add `truth_concerns` rows over time (the contract has `as_of`) when a resolved take-up lowers a concern, so M3 compares like with like. Not changed without approval: it changes what the truth table means.
3. **Sample sizes for M7.** Exploration gives about 250 maturity reminders per lead band and a few hundred customer-weeks above three pushes: enough to see E7 and E10, noisy for fine-grained curves.
