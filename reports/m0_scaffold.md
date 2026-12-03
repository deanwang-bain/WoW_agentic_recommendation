# M0: scaffold and contracts

*Illustrative, synthetic data.*

## What was built
- **`src/wow_hp/config.py`:** pydantic loaders for all six files in `configs/`. Unknown keys fail, so a typo
  cannot silently change the world.
  - **Cross-file checks:**
    - every concern in an expert link, every id in E2, E3, E5 and E9, every stage in E6 and the stage
      gate, and every segment in the segment mix, traits, concern means and materiality thresholds is
      defined in `taxonomy.yaml` or `products.yaml`;
    - each E6 row sums to 1;
    - every trigger type has a window.
  - All problems are reported at once.
- **`src/wow_hp/contracts/`:** pandera schemas, strict (no unexpected columns) and coerced. Category
  columns take their ids from the configs.
  - **`io.py`:** validated `write`, `read`, `exists` and `validate` for observable tables. It refuses any
    `truth_*` name.
  - **`truth.py`:** truth schemas with `write_truth` and `read_truth`. A runtime guard checks which module
    is asking:
    - writes: `simulator/` only;
    - reads: `simulator/`, `evaluation/truth_check.py` and `export/dashboard.py`.
  - The static `tests/test_truth_isolation.py` fails if any other module imports it.
- **CLI:** `uv run wow validate-configs` loads and checks the configs and lists the tables. The other
  commands still exit with "not built yet".

## The contract (for review)
Design section 4 names the tables; these are the columns M0 fixes. Changing any of them later is a
contract change.

### Observable tables
| table | columns | notes |
|---|---|---|
| customers | customer_id, tier, birth_year, dependants, risk_profile, cka_passed, consent_data_sharing, rm_id, customer_since, fact_find_date | `fact_find_date` is null when no fact-find is on file, so "no stated goals" and "no fact-find" stay distinct |
| profile_features | customer_id, as_of, self_direction_share, trades_per_month, app_sessions_week, rm_contacts_month, family_spend_share, held_away_share, new_dependant, foreign_tuition_payments | 90-day aggregates at each month end. `held_away_share` is null without data-sharing consent |
| stated_goals | customer_id, goal, priority | the 40% with a fact-find |
| concerns_rule | customer_id, as_of, age, annual_income, aum, cash_share, planned_cash_share, max_exposure_share, max_exposure, portfolio_risk, risk_profile, portfolio_yield, stated_income_need, maturing_90d, sum_assured, no_nominee_or_trust | the inputs the concern rules read, at each month end. A test checks that every variable named in a rule is a column, and that every rule evaluates on the table as written |
| holdings | customer_id, as_of, l3, l2, value_sgd, maturity_date | month-end snapshots |
| transactions | txn_id, customer_id, ts, l3, l2, side, amount_sgd, channel, tracking_id | side: buy, sell, maturity, transfer_in, transfer_out. Channel: app, rm, branch, auto |
| products_l1 | l1, name | |
| products_l2 | l2, l1, name, risk, complex, house_view, type, adds_to | |
| products_l3 | l3, l2, name, type, house_preferred, min_ticket, launch_date, tenor_months | `type` is resolved: the L3's own type, otherwise its L2's. Launch date and tenor are set for the weekly note launches |
| takeup | takeup_id, customer_id, ts, l2, l3, channel, tracking_id, amount_sgd, resolved, held_90d | outcomes are null until their window closes |
| app_events | customer_id, ts, session_id, event, channel, text | channel: app or avatar. `text` holds what the customer typed or said |
| decisions | tracking_id, customer_id, ts, policy, trigger_type, stage, action, channel, l2, l3, explored, propensity, holdout, delivered | `tracking_id` is the decision id. A check refuses a holdout decision marked delivered |
| outcomes | tracking_id, customer_id, window_days, opened, engaged, booked, booked_channel, days_to_booking, opted_out, early_redemption | one row per decision. Covers E7 (booking), E8 (engagement, early redemption), E9 (RM channel and lag), E10 (opt-out) |

**Actions** (`decisions.action`): quiet, planning_help, portfolio_update, show_products, nudge_to_execute,
rm_handoff. There is one per stage-gate behaviour, plus the RM hand-off for complex products.

### Truth tables (simulation only)
| table | columns |
|---|---|
| truth_customers | customer_id, segment, then one column per trait in `world.yaml: segment_traits` |
| truth_concerns | customer_id, as_of, concern, intensity |
| truth_goals | customer_id, goal, has_goal, priority |
| truth_stages | customer_id, date, stage, anxious_after_drawdown (the E8 state) |
| truth_effects | effect, key_1, key_2, key_3, value, note: one row per planted parameter, e.g. (E1, concern, l2) gives the true fit |

### Beyond design section 4
- **One added table, `rm_notes`** (customer_id, ts, rm_id, text). `models.yaml` names RM notes as a text
  source. They are the only weak labels for the three concerns that have no rule.
- **The E5 signals are observable.** `new_dependant` and `foreign_tuition_payments` are columns of
  `profile_features`. `age_over_50_no_pension` is derived from `customers.birth_year` and holdings.
- **Two step 1 features are derived, not stored.** `product_mix` comes from holdings (L1 shares) and
  `tenure` from `customers.customer_since`.
- **No segment label on any observable table.** A test writes `customers` with a `segment` column and
  checks that it is refused.

## Config fixes
- **Product names in `products.yaml` (YAML bug).** Four L3 names contained a comma inside a flow mapping,
  so YAML cut them short and turned the rest into a stray key. "Term life, 20 years" was read as "Term
  life". The strict loader caught it. The names are now quoted, and a regression test covers them.
- **ETF type.** "World index ETF" (`geq_index_etf`) now has `type: etf`. This is the approved M0 default:
  an L3 takes its L2's type unless it sets its own.
- **Ruff.** `ruff check` failed out of the box on `demo/load_run.py` and `tests/test_demo_contract.py`
  (`re.S` aliases flagged by ruff 0.17's default rules). Both now use `re.DOTALL`. The demo page itself is
  untouched.

## Wording
- **New check.** `tests/test_wording.py` scans src, configs, docs, reports, exports (JSON), tests, prompts,
  README, CLAUDE.md, `dashboard/build_dashboard.py` and `demo/load_run.py`.
  - It skips `docs/wording.md` and lines that cite it.
  - It allows "Premier Private Client" as a tier name.
- **Fixed in the kit.** The M5 item in `docs/build-plan.md` now reads "Rule-based checks with reasons".
- **Not scanned, waiting for your decision.**
  - `dashboard/template.html`, `dashboard/preview.html` and `demo/wow-goals-demo.html` still use a
    banned name for the two tracks in CSS comments.
  - The demo also uses it in visible text: the "Switched off" note shown when the AI-based track is off,
    and the Next best action line saying the outcome feeds back.
  - One demo CSS comment uses the banned word for customer.
  - Proposed: "AI-based model" in the visible text, with the comments cleaned at the same time. Both
    files are ask-first.

## Tests
`uv run pytest`: 45 passed. `uv run ruff check .`: clean.

| test | covers |
|---|---|
| `test_config.py` | all configs load with the expected counts (7 goals, 10 concerns, 5 segments, 5 stages, 13 events; 9 L1, 19 L2, 24 L3); anchors and hub; the three concerns without a rule; quoted names; type fallback; E6 rows; failures for a mistyped key, an unknown concern, a broken transition row and a renamed segment; target parsing |
| `test_contracts.py` | every table round-trips through validated parquet; failures for an unknown category, an extra column, a missing propensity, a delivered holdout and a duplicate snapshot; rule variables and step 1 features are contract fields; observable IO refuses truth names; only `simulator/` writes truth, and only the three allowed modules read it |
| `test_truth_isolation.py` | unchanged from the kit, green |
| `test_config_isolation.py` | only the modules allowed to see truth read the truth sections of `world.yaml` (segment mix, traits, concern means, planted effects) |
| `test_wording.py` | the wording rules above |
| `test_dashboard_contract.py`, `test_demo_contract.py` | unchanged from the kit, green |

## Planted, recovered, surprises
- **Planted and recovered:** nothing yet. M0 has no simulator and no models.
- **Surprise 1: the YAML comma bug.** It would have shipped truncated product names into every export.
- **Surprise 2: dependency versions.** uv resolved pandas 3.1, pandera 0.36 and ruff 0.17. Pandas 3 stores
  text as a string dtype; the contracts handle it, and parquet round-trips keep the dtypes.

## Still open: needed by M1 and M2
- **E1:** no `true_fit_matrix` exists. Proposed: built in the simulator from the expert links (strong)
  plus seeded secondary links, and stored in `truth_effects`.
- **E3:** proposed reading of `push_from`: the rate at which an RM pushes the product to a customer with
  that concern, in the 3-year RM-led history.
- **E4:** "yield seeker" needs a definition. Proposed: `yield_taste` above the median. Account,
  insurance and service types are neutral.
- **E6:** the time unit. Proposed: one transition per day.
- **E8:** needs a drawdown process. Proposed: a seeded monthly return path per L1, plus a new
  `drawdown_threshold` in `world.yaml`.
- **E11:** plant as configured and report honestly.
- **Concentration:** the concern fires at 0.25 but the block is at 0.20. Is that intended?
- **Calendar:** proposed to align the 12 months of events and the 6 months of decisions to the end of
  the history.
- **Who decided in the history:** proposed RM-led sales (with E3) for 3 years, then the logged policy
  (ε 0.15, 10% holdout) for the last 6 months.
- **New: materiality thresholds are keyed by the true segment ids.** At decision time WoW only knows the
  AI-based segment, so its clusters need names. Proposed: name each cluster after the segment whose
  profile it matches (e.g. the cluster with the most trades is "trader"), and flag it as a naming step,
  not a label.
- **New: the `_min` suffix means two things in `models.yaml`.** `precision_min` is a minimum, while
  `trigger_to_message_p95_min` is in minutes. Each target needs an explicit direction before the Models
  tab can mark pass or fail. Proposed: a direction per target in `models.yaml` (a config change, so
  asking).

## Proposed metric definitions (for your OK before M3)
| metric | proposed definition |
|---|---|
| who.separation | smallest distance between segment centres divided by the mean distance to own centre, on standardised features; above 1 means separated |
| who.stability (month on month) | share of customers in the same segment in consecutive monthly snapshots, after matching segments across months |
| matters.calibration_error | expected calibration error, 10 bins, on held-out fact-finds |
| matters.coverage | share of customers with at least one goal or concern shown with confidence of 0.5 or more |
| product.pref_top1 | share of held-out take-ups whose type is the model's top type; the baseline is the most popular type |
| product.routed_share | share of picks routed to the RM (complex product without CKA) |
| when.stage_before_order | share of submitted orders whose filtered stage just before was optimize or transact |
| when.next_action_lift | relative fall in held-out next-event log loss with the stage posterior, against event base rates |
| when.switches_per_session | changes in the filtered stage per session; this is the "stability" check in `models.yaml` |
| when.loglik_gain | held-out log-likelihood per event, the stage model minus a no-stage baseline, in nats |
| action.grounded | share of messages whose every product and fact was in the inputs given |
| action.compliance | share of messages passing all `models.yaml: action.checks` |
| action.push_uplift_pts | booking rate of delivered pushes minus the holdout, in percentage points |
| action.opt_out_monthly | opt-outs per pushed customer per month |
| action delays | labelled "simulated": they replay `world.yaml: latency` and pass by construction |
