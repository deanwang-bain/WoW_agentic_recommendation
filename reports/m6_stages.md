# M6 Step 5: When to engage

*Illustrative, synthetic data.* Sections marked **simulation only** read the planted truth (`evaluation/truth_check.py`); everything else runs the same on real data.

Event store 2026-01-01 to 2026-12-31 (365 days). Seed 20261203. Numbers come from `data/eval/metrics.json` (`uv run wow evaluate`).

## Summary

| Check | Value | Target | Status |
|---|---|---|---|
| loglik_gain | 0.237 | >= 0.02 | met |
| next_action_lift | 1.256 | >= 1.10 | met |
| switches_per_session | 0.245 | <= 0.5 | met |
| transition_mae (simulation only) | 0.0020 | <= 0.05 | met |
| states_named_right (simulation only) | 1.0000 | == 1.0 | met |
| E6 true stage dynamics (simulation only) |  |  | recovered |

On 4,023 held-out customers, the stage model explains their events better than no stage (0.237 nats per event), names the next event 1.26 times as often as always naming the most common one (26.3% against 21.0%), and before 65% of orders already had the customer in Optimize or Transact (23% over all events). The fitted transitions are within 0.002 of the planted ones on average (largest gap 0.005), every state carries the right name, and the stage is right on 75% of days in real time, against 59% for always saying Monitor and review and 46% for the rule-based stage. **E6 recovered.**

## How step 5 decides

**Rule-based:** the latest anchor event within 7 days (`logged_policy.anchor_days`) sets the stage; otherwise Monitor and review. The anchors: `use_goal_planner` → Plan; `submit_order` → Transact; `idle_7d` → Monitor and review. No event is unambiguous for Understand or Optimize, so the rules never say them.

**AI-based:** a hidden Markov model with 5 states, fitted by Baum–Welch (hmmlearn) on unlabelled event streams. One step per customer and day. Each state has its own mix of in-session events and its own session level: the day's session count is Poisson around the customer's own sessions per day times the state's multiplier, so heavy app users do not all look like Transact. Events logged without a session (`idle_7d`) are left out of the day's events, since the session counts already show the quiet days.

Anchor events are never training labels. They **seed** the states (the event mix and session level on days with each rule-based stage; the states without an anchor start from the overall event mix, jittered with a fixed seed) and **name** them after fitting: each anchor names the state that holds the most posterior, relative to its usual share, on the days the anchor happened (Hungarian assignment). Stages without an anchor are named from the stage cycle (Plan → Understand → Optimize → Transact) by the fitted transitions from the stage before and into the stage after.

WoW runs the model **forward in time**: the stage at any moment uses the events up to then only (forward filtering). After each event, the probabilities include the day's events so far; the day's session count enters at the end of the day.

## The fitted model

Baum–Welch on 5,000 training customers x 365 days: 41 iterations, converged: yes; log-likelihood -5.004 per customer-day.

| State | Named by | Lift on `use_goal_planner` days | Lift on `submit_order` days | Lift on `idle_7d` days | Seeded as |
|---|---|---|---|---|---|
| Monitor and review | anchor idle_7d | 0.31 | 0.21 | 1.16 | Optimize |
| Plan | anchor use_goal_planner | 5.98 | 0.45 | 0.83 | Plan |
| Understand | stage cycle | 0.34 | 0.47 | 0.81 | Monitor and review |
| Optimize | stage cycle | 0.83 | 0.55 | 0.74 | Understand |
| Transact | anchor submit_order | 0.60 | 11.56 | 0.65 | Transact |

The seeds did not all hold: Baum–Welch moved some states away from the stage they were seeded as, and the naming after fitting put the names back on the right states. Naming after fitting, not the seed, decides which state is which.

Transitions per day (rows: from, columns: to):

| From \ to | Monitor and review | Plan | Understand | Optimize | Transact |
|---|---|---|---|---|---|
| Monitor and review | 0.800 | 0.051 | 0.067 | 0.053 | 0.030 |
| Plan | 0.254 | 0.560 | 0.116 | 0.051 | 0.019 |
| Understand | 0.304 | 0.040 | 0.498 | 0.148 | 0.011 |
| Optimize | 0.203 | 0.050 | 0.066 | 0.505 | 0.175 |
| Transact | 0.502 | 0.099 | 0.021 | 0.061 | 0.317 |

| Stage | Long-run share of days | Sessions x own rate | Most frequent events |
|---|---|---|---|
| Monitor and review | 59% | 0.64 | open_overview 39%, open_alert 23%, read_house_view 11%, ask_why_moved 6% |
| Plan | 11% | 1.26 | use_goal_planner 29%, ask_education_ret 19%, open_overview 11%, request_rm 9% |
| Understand | 12% | 1.43 | ask_why_moved 26%, read_house_view 18%, view_exposure 16%, open_overview 14% |
| Optimize | 12% | 1.56 | compare_products 29%, ask_cash 15%, read_house_view 12%, view_exposure 10% |
| Transact | 6% | 2.12 | submit_order 34%, open_order_ticket 30%, request_rm 8%, compare_products 8% |

## Checks on held-out customers

4,023 customers held out from Baum–Welch, 2,565,873 in-session events, 136,038 orders (`submit_order`). Everything uses events up to the moment only.

| Check | AI-based | Rule-based | Baseline |
|---|---|---|---|
| Log-likelihood gain over no stage, nats per event | 0.237 | – | 0 (one state) |
| Next event named right (top 1) | 26.3% | 21.0% | 21.0% (always `open_overview`) |
| Next-action lift (top 1 / always the most common) | 1.26 | 1.00 | 1.00 |
| Mean log probability of the next event | -2.160 | -2.327 | -2.365 |
| Before an order: in Optimize or Transact | 65% | 64% | 23% (all events) |
| Before a first order (none in the 7 days before): in Optimize or Transact | 33% | 0% | 48,321 orders |
| Stage switches per session (two or more events) | 0.25 | 0.05 | 811,520 sessions |
| Stage changes per customer per 30 days | 8.2 | 3.1 | – |

The rule-based stage predicts the next event from the event mix after each rule-based stage on training customers. A session sits in one stage, so switches within a session are the model changing its mind as the session's events come in.

| Stage | AI-based, share of days | Rule-based | True (simulation only) |
|---|---|---|---|
| Monitor and review | 76% | 55% | 59% |
| Plan | 7% | 25% | 11% |
| Understand | 6% | 0% | 13% |
| Optimize | 8% | 0% | 12% |
| Transact | 4% | 20% | 6% |

### Example: customer C00076, latest events

The first held-out customer whose latest events include an order and pass through three or more AI-based stages. Probabilities are after each event, from the events up to then.

| Time | Event | Rule-based | AI-based | Probability | Probabilities (Monitor and review · Plan · Understand · Optimize · Transact) |
|---|---|---|---|---|---|
| 2026-12-15 11:22 | `use_goal_planner` | Plan | Plan | 100% | 0.00 · 1.00 · 0.00 · 0.00 · 0.00 |
| 2026-12-15 11:23 | `ask_education_ret` | Plan | Plan | 100% | 0.00 · 1.00 · 0.00 · 0.00 · 0.00 |
| 2026-12-16 10:41 | `open_overview` | Plan | Monitor and review | 55% | 0.55 · 0.33 · 0.09 · 0.02 · 0.01 |
| 2026-12-17 09:05 | `open_overview` | Plan | Monitor and review | 78% | 0.78 · 0.11 · 0.08 · 0.03 · 0.01 |
| 2026-12-17 09:06 | `open_overview` | Plan | Monitor and review | 92% | 0.92 · 0.04 · 0.03 · 0.01 · 0.00 |
| 2026-12-17 09:07 | `ask_education_ret` | Plan | Monitor and review | 70% | 0.70 · 0.29 · 0.01 · 0.01 · 0.00 |
| 2026-12-20 11:08 | `ask_cash` | Plan | Monitor and review | 47% | 0.47 · 0.18 · 0.08 · 0.25 · 0.02 |
| 2026-12-20 11:09 | `open_order_ticket` | Plan | Optimize | 50% | 0.26 · 0.07 · 0.03 · 0.50 · 0.15 |
| 2026-12-20 11:10 | `open_overview` | Plan | Monitor and review | 62% | 0.62 · 0.05 · 0.02 · 0.26 · 0.05 |
| 2026-12-27 16:40 | `submit_order` | Transact | Transact | 63% | 0.26 · 0.04 · 0.04 · 0.04 · 0.63 |
| 2026-12-28 11:59 | `open_order_ticket` | Transact | Transact | 74% | 0.15 · 0.02 · 0.01 · 0.08 · 0.74 |
| 2026-12-28 12:00 | `open_order_ticket` | Transact | Transact | 94% | 0.02 · 0.00 · 0.00 · 0.03 · 0.94 |

## Planted vs recovered (simulation only)

### E6: true stage dynamics

Planted: one true stage per customer per day, moving by the E6 transition matrix; session rates and in-session events depend on the stage. Fitted against planted, per day (fitted / planted):

| From \ to | Monitor and review | Plan | Understand | Optimize | Transact |
|---|---|---|---|---|---|
| Monitor and review | 0.800 / 0.80 | 0.051 / 0.05 | 0.067 / 0.07 | 0.053 / 0.05 | 0.030 / 0.03 |
| Plan | 0.254 / 0.25 | 0.560 / 0.56 | 0.116 / 0.12 | 0.051 / 0.05 | 0.019 / 0.02 |
| Understand | 0.304 / 0.30 | 0.040 / 0.04 | 0.498 / 0.50 | 0.148 / 0.15 | 0.011 / 0.01 |
| Optimize | 0.203 / 0.20 | 0.050 / 0.05 | 0.066 / 0.07 | 0.505 / 0.50 | 0.175 / 0.18 |
| Transact | 0.502 / 0.50 | 0.099 / 0.10 | 0.021 / 0.02 | 0.061 / 0.06 | 0.317 / 0.32 |

| Stage | Long-run share | Session level | Event mix, total variation distance |
|---|---|---|---|
| Monitor and review | 0.593 / 0.591 | 0.64 / 0.64 | 0.042 |
| Plan | 0.107 / 0.106 | 1.26 / 1.27 | 0.025 |
| Understand | 0.121 / 0.127 | 1.43 / 1.38 | 0.069 |
| Optimize | 0.118 / 0.115 | 1.56 / 1.59 | 0.024 |
| Transact | 0.061 / 0.062 | 2.12 / 2.12 | 0.016 |

Mean absolute error over the 25 transitions 0.0020 (target <= 0.05), largest 0.0052. The assignment of states to true stages that best matches the truth is the anchors' one for 100% of states. Event mixes differ a little from the planted ones because anxious months tilt sessions towards alerts and asking why a holding moved (E8). **E6 recovered.**

### Stage against the true stage

Held-out customers, every day; the model's stage at the end of each day, forward-filtered as WoW would have it then. Rows: true stage; columns: the model's stage; each row sums to 100%.

| True \ model | Monitor and review | Plan | Understand | Optimize | Transact |
|---|---|---|---|---|---|
| Monitor and review | 95% | 1% | 2% | 1% | 0% |
| Plan | 47% | 48% | 1% | 3% | 1% |
| Understand | 59% | 2% | 34% | 4% | 0% |
| Optimize | 43% | 3% | 4% | 49% | 2% |
| Transact | 32% | 1% | 0% | 6% | 59% |

| Stage | Right, all days | Right, days with a session (48%) |
|---|---|---|
| AI-based, in real time (forward-filtered) | 74.9% | 79.8% |
| AI-based, in hindsight (the whole year, for reference) | 76.5% | – |
| Rule-based | 45.6% | 40.4% |
| Always Monitor and review | 59.0% | – |

| True stage | Found by the AI-based stage | Found by the rule-based stage |
|---|---|---|
| Monitor and review | 95% | 60% |
| Plan | 48% | 58% |
| Understand | 34% | 0% |
| Optimize | 49% | 0% |
| Transact | 59% | 64% |

On days in an anxious month (E8, 21.6% of days) the stage is right 75.0% of the time, against 74.9% on other days.

## Choices made

- **One step per day, not per event.** The stage process runs by the day, so a day-level model gives transitions per day that can be read (and checked against the planted ones). A day holds several events and a session count, which hmmlearn's `CategoricalHMM` (one symbol per step) cannot take, so the model subclasses hmmlearn's `BaseHMM` with categorical event counts and a Poisson session count; Baum–Welch and the forward–backward passes are hmmlearn's (`models/stage.py`).
- **The customer's own session rate.** Without it, customers who use the app a lot would sit in the busiest states all year.
- **`idle_7d` out of the day's events** (`when.outside_sessions`, new): it follows from a week of no sessions, which the session counts already show. It still names a state and sets the rule-based stage.
- **Baum–Welch on a sample** of 5,000 training customers (`when.train_customers`), to keep the run short; every customer is filtered with the fitted model.
- **Stage before an order** counts Optimize or Transact as order-ready (`when.order_ready`, new).
- **Targets for the label-free checks** (`when.targets`, new) and the simulation-only targets (`when.sim_only`, now with thresholds), set in M6 before the first run: log-likelihood gain >= 0.02 nats per event, next-action lift >= 1.10, at most 0.5 switches per session; transition error <= 0.05 and every state named right.
- **New output contracts** (`contracts/outputs.py`): `stages` (per customer at the as-of date: rule-based stage, AI-based stage, confidence and the probability of each stage) and `stage_events` (each customer's latest 20 events with both stages and the probabilities after each event).

## Findings and surprises

- **The planted dynamics come back closely** (transition error 0.002). This world is kind to the model: the simulator's stages are a daily Markov chain with events drawn independently within a day, which is the model's own form. Real event streams will be less tidy (events in a session depend on each other; stages need not be Markov), so expect a weaker fit there; the label-free checks are the ones that carry over.
- **In real time the model leans on Monitor and review on quiet days.** It says Monitor and review on 76% of days against a true 59%: with no events, it has nothing to move it. Plan 48%, Understand 34%, Optimize 49%, Transact 59% of true days are found. With the whole year in hindsight it is right on 76.5% of days, against 74.9% in real time.
- **The rule-based stage is right on 46% of days, below always saying Monitor and review (59%).** Its window holds Plan and Transact for 7 days, while those stages last a few days on average (planted: Plan 2.3, Transact 1.5 days); and it never says Understand or Optimize.
- **Before orders, the rule-based stage does as well as the model** (64% against 65%): orders come in runs, and an order puts the rule-based stage in Transact. Before a first order the model is ahead: 33% against 0%.
- **One stage per day.** The model gives a customer one stage for the whole day, so several monitoring events earlier in the day can outweigh a single order: the order stays in Monitor and review. The fitted model expects such orders (0.9% of events on a Monitor and review day); the rule-based stage puts every order in Transact for the days after.
- **The next-action lift is modest (1.26)**: in most stages the most likely next event is still opening the portfolio overview. The log probability of the next event shows the gain more fully.
- **The seeds moved**: Monitor and review came from the Optimize seed; Understand came from the Monitor and review seed; Optimize came from the Understand seed. The rule-based seed for Monitor and review (every day without a live anchor) mixes all the stages without an anchor, so it settled elsewhere.

## Open items

1. **Dashboard fields (M8).** `evaluation.when` = model, stage_before_order, next_action_lift, switches_per_session, loglik_gain, transitions (fitted, taxonomy order) and sim_confusion (real-time stage against the true stage, all days); per customer, `events` from `stage_events` and `stage_now` from `stages`. `world.stage_occupancy` could show the AI-based share of days or the true one; the plan is the AI-based share, with the true share in planted vs recovered.
2. **Step 6 (M7) uses the stage at each decision time**: the same forward filter, read on the decision's day, so the stage gate never sees later events.
3. **The rule-based anchor window** (7 days, `logged_policy.anchor_days`) holds Plan and Transact well past the point most customers have moved on. It is the logged policy's setting, so the six logged months depend on it; nothing was changed. A shorter window for WoW's own rule-based stage is an option for later; your call.

