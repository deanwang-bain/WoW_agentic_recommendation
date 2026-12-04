# M7 Step 6: Next best action

*Illustrative, synthetic data.* Sections marked **simulation only** read the planted truth (`evaluation/truth_check.py`); everything else runs the same on a bank's decision log. Delays are **simulated** from `world.yaml: latency`: this kit has no live system to time.

1,086,240 logged decisions (six months, policy logging_v1); 4,060 customers held out from the uplift model for the checks. Next best actions decided at the start of 2027-01-01 for 20,000 customers. Seed 20261203. Numbers come from `data/eval/metrics.json` (`uv run wow evaluate`).

## Summary

| Check | Value | Target | Status |
|---|---|---|---|
| trigger_to_message_p95_min | 14.2699 | <= 15 | met |
| reply_p95_s | 2.8976 | <= 3 | met |
| grounded_share | 1.0000 | >= 0.99 | met |
| compliance_pass | 1.0000 | >= 0.97 | met |
| opt_out_monthly_max | 0.0025 | <= 0.02 | met |
| push uplift vs holdout, pushes the model sends (pts) | 2.92 |  |  |
| anxiety_auc (simulation only) | 0.767 | >= 0.70 | met |
| E7 (simulation only) |  |  | recovered |
| E8 (simulation only) |  |  | recovered |
| E10 (simulation only) |  |  | recovered |

Pushes to held-out customers lift bookings by +1.74 pts against the holdout; the pushes the T-learner would send (63% of them) lift them by +2.92 pts, the rest by -0.41. Maturity reminders work best 25–35 days ahead (the model on training and on held-out customers, and the direct randomized estimate, agree). Against calm customers, product pushes above the cooling-off score change engagement by -1.6 pts and early redemption by +7.8 pts. Opt-outs stay flat up to 2 pushes a week and rise +0.98 pts per push beyond. Every message passes the checks. Against the planted effects: **E7 recovered, E8 recovered, E10 recovered.**

## How step 6 decides

**Rule-based**, available immediately and the same every time:

| Stage | WoW does | With a material trigger | Shows products | Promise |
|---|---|---|---|---|
| Monitor and review | `quiet` | `portfolio_update` | no | Personalized triggers: quiet unless something matters |
| Plan | `planning_help` | same | inside the plan | Planning made easy: answers planning questions, simulates scenarios |
| Understand | `portfolio_update` | same | no | Timely portfolio updates: what is happening and why |
| Optimize | `show_products` | same | yes | Ideas that fit me: L3 products with reasons; RM brief behind the scenes |
| Transact | `nudge_to_execute` | same | yes | A nudge to execute: reminders; RM hand-off for complex products |

- **Triggers** at the decision time, most urgent first: an order ticket opened and not submitted in the last 7 days (execution); a holding maturing within 60 days, idle cash, held-away wealth shared with consent (money moving); a new dependant or the fact-find anniversary (life and calendar); a concern rule that fired at the last month end and not the one before (portfolio health). A money-moving trigger is **material** when the money at stake reaches a share of the portfolio set by AI-based segment (accumulator 1.0%, delegator 2.5%, planner 0.8%, preserver 1.0%, trader 1.0%); the others are material when live.
- **Push limits:** at most 2 pushes a week (Monday to Sunday, counting pushes already delivered); none in quiet hours (22:00–08:00: a push waits until they end); none to customers who opted out.
- **Cooling-off:** above an anxiety score of 0.70 WoW names no products. Showing products becomes a portfolio update; a reminder about the customer's own money (a maturity, an unfinished order) still goes out, without the product idea. The score is the chance the customer is worried, from alerts opened and questions about why a holding moved in the last 14 days against their own usual rate over the 90 days before (two Poisson rates, worried = 2 times usual, prior 20%). Its settings were fixed before looking at outcomes; no label is used.
- **Consent:** consolidation only with data-sharing consent. **Holdout:** the logged global holdout (10% of customers) is decided for and logged, never sent.

**AI-based**, alongside: the stage gate reads the **AI-based stage** (step 5) at the decision time; the rule-based stage's action is kept beside it (`rule_action`). Products are step 4's picks; a complex product that step 3 matched in its top 3 but step 4 routed (no CKA on file) goes to the RM as a brief instead. Whether to push is a **T-learner**: two LightGBM classifiers on the randomized logged pushes, one on pushes sent and one on the holdout's pushes that were decided but never sent, predicting a booking in the decision's window from what WoW knew at the time (`action`, `trigger_type`, `product_type`, `complex`, `house_view_uw`, `lead_days`, `pushes_before_in_week`, `rule_stage`, `p_monitor_review`, `p_plan`, `p_understand`, `p_optimize`, `p_transact`, `anxiety`, `self_direction_share`, `trades_per_month`, `app_sessions_week`, `rm_contacts_month`, `held_away_share`, `tier`, `age`, `has_rm`, `cka_passed`, `risk_profile`, `consent_data_sharing`). Uplift = the difference. A material trigger makes a push a candidate; it goes out when the rules allow it and the uplift is positive, otherwise the message waits in the app. 15% of the decisions where a push is allowed pick push or in-app at random, with the propensity logged. A maturity reminder due later than the best lead band is scheduled for the middle of it.

**Wording** (`decision/wording.py`): templates per action in the customer's tone (by AI-based segment), filled only from a context that holds the stage, segment, risk profile, CKA, top concerns, goal, the trigger's facts, the products to mention, the customer's own holdings to mention and what the message must carry. The optional language-model path would get the same context and the same checks; it is off (`genai.enabled: false`).

| Segment (AI-based) | Tone | Opens | Closes |
|---|---|---|---|
| accumulator | Direct, data first | – | – |
| delegator | Reassuring, plain language | – | “Your RM is happy to talk it through.” |
| planner | Explains trade-offs, invites questions | – | “Ask me about the trade-offs.” |
| preserver | Calm and careful, long view | “No rush.” | – |
| trader | Brief, numbers first | – | – |

## The next best action now

Decided at the start of 2027-01-01, one per customer (`data/models/next_actions.parquet`).

| AI-based stage | `portfolio_update` | `quiet` | `planning_help` | `show_products` | `nudge_to_execute` |
|---|---|---|---|---|---|
| Monitor and review | 51% | 49% | 0% | 0% | 0% |
| Plan | 0% | 0% | 100% | 0% | 0% |
| Understand | 100% | 0% | 0% | 0% | 0% |
| Optimize | 15% | 0% | 0% | 85% | 0% |
| Transact | 7% | 0% | 0% | 0% | 93% |
| **All** | 46% | 37% | 7% | 7% | 4% |

- Channel: in_app 67%, push 33%; 6,673 pushes, of which 18 maturity reminders are scheduled for later and 1,487 decisions explored push against in-app. 9,771 customers had a material trigger that made a push a candidate; the uplift was positive for 71% of those the rules allowed.
- Triggers: none 46.9%, execution 28.8%, maturity 15.6%, idle_cash 4.2%, consolidation 1.4%, fact_find 1.3%, concentration 0.7%, income_shortfall 0.3%, new_dependant 0.2%, risk_above_profile 0.2%, protection_short 0.1%; 53% material.
- Cooling-off held back products for 480 customers (2.4%); 1,943 customers are in the holdout.
- The rule-based stage would lead to the same action for 57% of customers.
- RM hand-offs: 0.0%. Step 4 orders complex products below the ones the app can show, so a routed product rarely sits in step 3's top matches (see findings).

### Examples

**`nudge_to_execute`** (push, customer C00032, Transact)

> No rush. Cash is 32% of your portfolio against the 14% you planned: about SGD 368,396 is sitting idle. Ready when you are: Term life, 20 years is one tap away. Investments involve risk: their value can go down as well as up, and past returns are not a guide to future returns.

Then: Sent as a push. Tapping opens the order ticket; the booking carries tracking ID W20270101-C00032.  
Why: Stage Transact (AI-based, 1.00; rule-based Transact). Trigger: too much idle cash (money moving, 17.9% of the portfolio), material. Push (uplift +1.1 pts; 0 of 2 this week before it).  
Context: `{"stage": "transact", "rule_stage": "transact", "segment": "preserver", "tone": "Calm and careful, long view", "risk_profile": 2, "cka_passed": false, "concerns": ["idle_cash", "income_shortfall"], "trigger": "idle_cash", "products_to_mention": ["tl_20y"], "holdings_to_mention": [], "must": ["risk_statement"]}`

**`planning_help`** (in_app, customer C00014, Plan)

> Planning for capital preservation? The goal planner shows how you could get there under a few scenarios. One option inside the plan: Transfer-in from other banks. Investments involve risk: their value can go down as well as up, and past returns are not a guide to future returns.

Then: Shown in the app at the next visit. Tapping opens the goal planner with the goal filled in.  
Why: Stage Plan (AI-based, 0.98; rule-based Plan). No live trigger.  
Context: `{"stage": "plan", "rule_stage": "plan", "segment": "trader", "tone": "Brief, numbers first", "risk_profile": 2, "cka_passed": true, "concerns": ["risk_above_profile", "spread_across_banks"], "trigger": null, "products_to_mention": ["transfer_in"], "holdings_to_mention": [], "must": ["risk_statement"]}`

**`portfolio_update`** (in_app, customer C00002, Understand)

> What may matter to you now: too concentrated. We keep an eye on it and will tell you if anything changes.

Then: Shown in the app at the next visit. Tapping opens the holdings it is about.  
Why: Stage Understand (AI-based, 0.98; rule-based Monitor and review). No live trigger.  
Context: `{"stage": "understand", "rule_stage": "monitor_review", "segment": "trader", "tone": "Brief, numbers first", "risk_profile": 3, "cka_passed": true, "concerns": ["concentration", "risk_above_profile"], "trigger": null, "products_to_mention": [], "holdings_to_mention": [], "must": []}`

**`quiet`** (in_app, customer C00001, Monitor and review)

> All is in order: nothing in your portfolio needs you today.

Then: Nothing is sent; WoW keeps watching and steps in when a trigger matters.  
Why: Stage Monitor and review (AI-based, 0.44; rule-based Monitor and review). No live trigger.  
Context: `{"stage": "monitor_review", "rule_stage": "monitor_review", "segment": "planner", "tone": "Explains trade-offs, invites questions", "risk_profile": 3, "cka_passed": true, "concerns": ["currency_mismatch", "retirement_short"], "trigger": null, "products_to_mention": [], "holdings_to_mention": [], "must": []}`

**`show_products`** (push, customer C00017, Optimize)

> You opened an order ticket on 30 Dec 2026 and did not submit it. Ideas that fit you, given retirement may be underfunded: Term life, 20 years, Global balanced fund and Global gold ETF. Each passed our checks for your risk profile. Investments involve risk: their value can go down as well as up, and past returns are not a guide to future returns.

Then: Sent as a push. Tapping opens the product pages; a booking carries tracking ID W20270101-C00017 to the RM and the order.  
Why: Stage Optimize (AI-based, 1.00; rule-based Monitor and review). Trigger: order not submitted (execution), material. Push (uplift +3.8 pts; 0 of 2 this week before it).  
Context: `{"stage": "optimize", "rule_stage": "monitor_review", "segment": "accumulator", "tone": "Direct, data first", "risk_profile": 3, "cka_passed": false, "concerns": ["retirement_short"], "trigger": "execution", "products_to_mention": ["tl_20y", "glb_balanced", "gold_etf_glb"], "holdings_to_mention": [], "must": ["risk_statement"]}`

## Message checks

| Check | Pass |
|---|---|
| only_listed_products | 100.0% |
| risk_statement | 100.0% |
| no_return_promises | 100.0% |
| quiet_hours_consent_limits | 100.0% |
| grounded (every number in the context) | 100.0% |
| compliant (all four checks) | 100.0% |

Templates are built from the context, so they pass by construction. To show the checks themselves work, each runs on seeded copies of real messages with one known fault:

| Fault | Check | Copies | Caught | Clean messages flagged |
|---|---|---|---|---|
| unlisted_product | `check_only_listed_products` | 200 | 100% | 0.0% |
| no_risk_statement | `check_risk_statement` | 200 | 100% | 0.0% |
| return_promise | `check_no_return_promises` | 200 | 100% | 0.0% |
| quiet_hours_push | `check_quiet_hours_consent_limits` | 200 | 100% | 0.0% |
| ungrounded_number | `grounded` | 200 | 100% | 0.0% |

## Delays (simulated)

| Delay | Median | 95th percentile | Assumed (median / p95) |
|---|---|---|---|
| Trigger to message, minutes | 4.0 | 14.3 | 4 / 14 |
| Avatar reply, seconds | 1.80 | 2.90 | 1.8 / 2.9 |

Log-normal draws with the assumed median and 95th percentile, seeded. They test the targets against the assumptions only; with a live system the same columns come from logged timestamps.

## Push uplift on held-out customers

91,260 logged pushes to held-out customers: 79,317 sent, 11,943 decided for the holdout and not sent. Booked 4.8% against 3.1%: +1.74 pts; the model predicts +1.02 on average.

| Quintile of predicted uplift | Predicted (pts) | Realized (pts) | Pushes |
|---|---|---|---|
| 1 | -2.80 | -0.84 | 18,252 |
| 2 | -0.32 | +0.12 | 18,252 |
| 3 | +0.87 | +1.06 | 18,252 |
| 4 | +2.24 | +2.50 | 18,252 |
| 5 | +5.12 | +5.82 | 18,252 |

## Maturity reminder timing (E7)

12,965 maturity reminders sent as pushes or held out, 1,647 with an explored lead (uniform over the bands; the default lead is 5 days). The model column is the T-learner's mean uplift on held-out customers' reminders with the lead set to each day of the band; the direct column compares reminders sent with holdout reminders in the band (all customers), with a bootstrap 90% interval.

| Lead (days) | Model (pts) | Direct (pts) | 90% interval | Sent / holdout | Planted (pts, simulation only) |
|---|---|---|---|---|---|
| 1–6 | +1.1 | +1.9 | -0.5 to +4.2 | 10,308 / 1,255 | +3.0 |
| 7–14 | +2.9 | +7.4 | -4.5 to +20.3 | 325 / 39 | +6.3 |
| 15–24 | +10.4 | +17.1 | +4.7 to +29.2 | 326 / 46 | +14.8 |
| 25–35 | +16.2 | +26.8 | +13.4 to +39.5 | 341 / 35 | +20.0 |
| 36–45 | +10.4 | +12.2 | -2.5 to +28.2 | 244 / 33 | +16.3 |

Best band: 25–35 days (training customers, what WoW uses), 25–35 on held-out customers, 25–35 directly.

## Anxiety and product pushes (E8)

Product pushes (`show_products`) sent, by the anxiety score at the start of the decision's day.

| Anxiety score | Sent | Engaged | Booked (sent) | Booked (holdout) | Uplift (pts) | Early redemption | Bookings |
|---|---|---|---|---|---|---|---|
| Calm (below 0.30) | 87,396 | 15.4% | 3.1% | 0.5% | +2.5 | 14.2% | 1,637 |
| Between (0.30–0.70) | 11,895 | 13.6% | 2.8% | 0.4% | +2.4 | 15.3% | 190 |
| Flagged (above 0.70) | 11,102 | 13.9% | 2.8% | 0.7% | +2.1 | 22.0% | 191 |

Share of customer-days above the cooling-off score, by month: 2026-01 3%, 2026-02 5%, 2026-03 15%, 2026-04 6%, 2026-05 13%, 2026-06 5%, 2026-07 12%, 2026-08 13%, 2026-09 4%, 2026-10 2%, 2026-11 13%, 2026-12 16%, 2027-01 14%.

**Simulation only.** The score separates truly anxious customer-days from calm ones with AUC 0.767 (target >= 0.70). Of product pushes sent above the cooling-off score, 69% went to truly anxious customers; of those to anxious customers, 25% were flagged. By the true state: engaged 10.1% anxious against 17.0% calm (planted -5.0 pts), early redemption 20.9% against 12.9% (planted +10.0 pts).

## Push fatigue (E10)

Customer-weeks with at least one push delivered, up to the week the customer opted out (at least 30 weeks a row):

| Pushes that week | Customer-weeks | Opt-out |
|---|---|---|
| 1 | 198,895 | 0.11% |
| 2 | 68,308 | 0.10% |
| 3 | 15,756 | 1.07% |
| 4 | 1,885 | 1.86% |
| 5 | 500 | 3.00% |
| 6 | 105 | 6.67% |

A hinge fit, opt-out = base + slope × max(0, pushes − free), weighted by customer-weeks, tried for 0, 1, 2, 3, 4, 5 free pushes: the best is 2 free pushes, slope +0.98 pts per extra push, base 0.10% a week.
**Simulation only:** planted 2 free pushes and +1.00 pts per extra push (fitted slope 0.98 times the planted one).

The randomized weekly cap arms (customers outside the holdout, months up to their opt-out):

| Weekly cap | Customer-months | Pushes a month | Opt-out a month | Booked a month |
|---|---|---|---|---|
| 1 | 26,928 | 2.67 | 0.29% | 29.2% |
| 2 | 27,336 | 3.75 | 0.25% | 30.1% |
| 3 | 26,561 | 4.09 | 0.65% | 30.0% |
| 6 | 26,047 | 4.23 | 0.73% | 30.2% |

At WoW's cap of 2 a week, 0.25% of customers opt out in a month.

## Does the stage gate hold up?

Product pushes sent and held out in the logs (logging_v1 showed products in every stage), by the stage at the decision time:

| Stage | AI-based: sent | booked | uplift (pts) | Rule-based: sent | booked | uplift (pts) |
|---|---|---|---|---|---|---|
| Monitor and review | 93,601 | 2.9% | +2.3 | 57,262 | 2.8% | +2.2 |
| Plan | 5,270 | 3.0% | +1.8 | 29,428 | 2.9% | +2.4 |
| Understand | 3,905 | 3.0% | +2.6 | 0 | – | – |
| Optimize | 7,617 | 5.2% | +4.6 | 0 | – | – |
| Transact | 0 | – | – | 23,703 | 3.8% | +3.2 |

Product pushes book +2.3 pts more in the stages that show products (Optimize and Transact) than in the others by the AI-based stage, +0.9 pts by the rule-based stage.

## Planted vs recovered (simulation only)

| Effect | Planted | Recovered | Status |
|---|---|---|---|
| E7 maturity timing | best lead 25–35 days | T-learner best band 25–35 (held out 25–35, direct 25–35); band error 3.9 pts (direct 3.1) | recovered |
| E8 anxiety backfire | engagement -5.0 pts, early redemption +10.0 pts when anxious | score AUC 0.767; flagged vs calm: engagement -1.6 pts, early redemption +7.8 pts | recovered |
| E10 push fatigue | 2 free pushes, +1.00 pts per extra push | 2 free pushes, +0.98 pts per extra push | recovered |

## Findings and surprises

- **The uplift ranking holds on held-out customers**: realized uplift rises from -0.84 pts in the lowest predicted quintile to +5.82 in the highest. Pushing only where the predicted uplift is positive keeps 63% of the pushes and raises their uplift from +1.74 to +2.92 pts.
- **Timing is the biggest lever.** A maturity reminder 25–35 days ahead adds about +16.2 pts of reinvestment (model) against +1.1 under a week. The logged default lead (5 days) sits in the weakest band. The direct estimates agree on the best band but are wide (about 35 holdout reminders a band: +13.4 to +39.5 pts), so the model's curve, which pools all pushes, is what WoW uses.
- **The anxiety score is a blunt instrument.** Above the cooling-off score, early redemption is clearly higher (+7.8 pts) but engagement moves only -1.6 pts, and booking uplift barely changes: the flag mixes anxious and calm customers (69% of flagged pushes reach truly anxious customers). Cooling-off still cuts early redemptions of what anxious customers book.
- **Fatigue has a sharp knee.** Opt-outs are 0.11% and 0.10% a week at one and two pushes, 1.07% at three. The cap arms show the cost: 0.25% a month at a cap of 2 against 0.73% at 6, while bookings a month are 30.1% against 30.2%.
- **The stage gate is supported by the logs.** Product pushes book +2.3 pts more in the stages that show products, by the AI-based stage; by the rule-based stage the gap is +0.9 pts: its 7-day Transact window holds customers past the moment (M6).
- **Unfinished orders are the most common trigger** (29% of customers opened an order ticket without submitting it in the last week). That is a lot for one trigger; on real event streams a tighter definition (an amount entered, say) may be needed.
- **RM hand-offs are rare.** Step 4 orders complex products below the ones the app can show, so for almost no customer is a routed product among step 3's top matches. The rule works; the shelf order seldom calls it.
- **Rule-based and AI-based stages lead to the same action for 57% of customers.** The largest differences, as shares of all customers: rule-based Plan, AI-based Monitor and review: 15.8%; rule-based Transact, AI-based Monitor and review: 13.4%; rule-based Monitor and review, AI-based Optimize: 3.5%.

## Decisions taken (your call to change)

1. **Materiality.** `materiality_threshold` has no unit in the configs. Read here as the money at stake (the maturing holding, the idle cash, the held-away share) as a share of the portfolio, for money-moving triggers only; execution, life and calendar and portfolio health triggers count as material when live.
2. **Portfolio health triggers fire on change**: a concern rule that fired at the last month end and not the one before. Standing concerns stay in the context, not as triggers, so Monitor and review stays quiet for customers whose situation has not changed.
3. **Cooling-off holds back product ideas only**; reminders about the customer's own money still go out.
4. **Exploration** randomizes push against in-app where the rules allow a push; actions follow the rules and the stage, so they are not explored.
5. **The next best action uses the uplift model fitted on training customers**, the same one the checks evaluate, rather than a refit on everyone.
6. **Maturity timing applies to maturity reminders** (`nudge_to_execute`, which the stage gate allows in Transact): one due later than the best band is scheduled for its middle. In the other stages a live maturity shows now as a portfolio update; 18 reminders are scheduled in this run.

## Open items

1. **Market-moving triggers** need market data, which is not among the contracts, so none is live at the decision time. Adding a market data table is a contract change: ask first.
2. **Dashboard fields (M8).** `evaluation.action` = model, trigger_to_message_median_min, trigger_to_message_p95_min, reply_median_s, reply_p95_s, grounded, compliance, push_uplift_pts, opt_out_monthly; per customer, `nba` = stage, action, message, then and context from `next_actions`.

