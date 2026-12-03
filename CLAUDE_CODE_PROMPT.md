# Prompt for Claude Code: WoW hyper-personalization model (kit v0.3)

Paste everything below the line into Claude Code, in the root of the unzipped `wow-hp` folder, after `git init`.
Use plan mode for the first message. Illustrative, synthetic data only.

---

You are building a synthetic customer world and real models for OCBC WoW's hyper-personalization approach, then loading
the results into a dashboard and into the published demo page. The data is synthetic; the models are real. The simulator
plants known effects, the models never see the truth, and the evaluation checks what they recover.

## 0. Read first, then play back
Read `CLAUDE.md`, `docs/design.md`, `docs/wording.md`, `docs/dashboard-spec.md`, `docs/build-plan.md`, every file in
`configs/`, `dashboard/template.html` (skim), `dashboard/sample_data.json`, `demo/load_run.py` and the `run-data` block
near the end of `demo/wow-goals-demo.html`. Then reply with:
1. Ten bullets on the approach: the six steps, what is rule-based vs AI-based in each, the planted effects, and how the
   dashboard and the demo get their numbers.
2. Anything ambiguous or inconsistent across configs and docs.
3. A file-level plan for M0 only.
Do not write code until I confirm.

## 1. The approach you are simulating
Rule-based logic and AI-based models run in parallel at every step. Rule-based logic is available immediately; AI-based
models need historical data to collect and train on.

| Step | Rule-based | AI-based | Output |
|---|---|---|---|
| 1 Who you are | Tier, age, life stage, products held | Gaussian mixture on 90 days of behavior (k-means baseline) | Profile and behavioral segment |
| 2 What matters to you | Measurable concerns (`taxonomy.yaml: concerns.rule`) | Multi-label gradient boosting trained on stated goals (40% of customers); rule concerns as weak labels; keyword text features (LLM optional) | Goals and concerns with priority |
| 3 What may interest you | Expert model (`products.yaml: l2.expert`) | Neighbourhood collaborative filtering on concern profiles, outcome-weighted, plus a concern-combination signal | Ranked L2 products |
| 4 Which product fits | Suitability, CKA, house view, concentration, diversity, ticket size | Product-type preference (multiclass gradient boosting) orders what passes; never decides pass or block | Up to three L3 products |
| 5 When to engage | Unambiguous anchor events set the stage | Hidden Markov model (hmmlearn CategoricalHMM, 5 states, Baum–Welch), fitted on unlabelled events; anchors only seed and name states | Current stage |
| 6 Next best action | Stage gate, quiet hours, consent, push limits, cooling-off | Templated wording (LLM optional, `genai.yaml`); T-learner uplift on randomized pushes | Message and what happens next |

Stages: Monitor and review (always on, the hub), Plan, Understand, Optimize, Transact. Product levels: L1 asset class,
L2 product, L3 product (SKU).

## 2. Non-negotiable rules
- **Truth isolation.** Only `simulator/` writes truth tables to `data/truth/`. Only `evaluation/truth_check.py` and
  `export/dashboard.py` read them, and only for fields marked simulation only. `tests/test_truth_isolation.py` must stay green.
- **Contracts.** Every table has a pandera schema in `contracts/` and is validated on write. Real data must slot in by
  replacing `simulator/` with loaders and nothing else.
- **Config-driven, seeded, reproducible.** Same seed, same outputs. No magic numbers in code.
- **No labels the bank won't have.** The stage model never trains on stage labels. The goal model trains only on stated goals.
- **Logged exploration.** Decisions keep policy, propensity, holdout flag and tracking ID.
- **Display, never compute.** The dashboard and the demo show only what `exports/dashboard_data.json` contains.
- **Wording, everywhere (code, logs, reports, exports, dashboard):** customer, not client ("Premier Private Client" is a tier
  name); rule-based and AI-based, never "engine", no separate GenAI label; never "recommend" or "recommendation" (use match,
  matching, show); "expert model", not expert map; no "phase 1/phase 2". Step names exactly: Who you are · What matters to
  you · What may interest you · Which product fits · When to engage · Next best action.
- **Synthetic only.** No real customer data, product names or tickers. Every output says "Illustrative, synthetic data".
- **Ask first** before changing a contract, a planted effect, the taxonomy, `dashboard/template.html`, or anything in
  `demo/wow-goals-demo.html` outside the `run-data` block.

## 3. How to work
- One milestone per session, in order (`docs/build-plan.md`). Start each in plan mode; small commits; tests green.
- End each milestone with its report in `reports/`, the checklist ticked, and a short summary to me of what was planted,
  what was recovered, and anything that surprised you.
- Prefer clarity over cleverness: pandas and duckdb, sklearn, lightgbm, hmmlearn, scikit-uplift. Use `uv`.
- If a model can't recover a planted effect, report it honestly and propose a fix; never tune the simulator to make a
  model look good without asking.

## 4. Milestones
- **M0 Scaffold and contracts.** Config loaders (pydantic), schemas (pandera), CLI commands wired, truth-isolation test green.
- **M1 World: customers, products, holdings.** 20,000 customers, segment traits, tiers, consent, stated goals for 40%,
  concern intensities (truth), rule inputs; L1/L2/L3 shelf with weekly note launches; 3 years of holdings and transactions.
- **M2 World: take-up, outcomes, events, decisions.** Take-up from true fit (E1, E2), push bias (E3), type preference (E4),
  resolved and held-90-day outcomes; 12 months of app events from the true stage process (E6); 6 months of decisions with
  exploration, holdout and tracking IDs, responding per E7–E11. Report shows each effect in the randomized data.
- **M3 Steps 1–2.** Segmentation and goal models; metrics in `configs/models.yaml`; E5 check.
- **M4 Step 3.** Expert model baseline; collaborative filtering raw and outcome-weighted; combination signal. Hold-out
  evaluation on 20% of customers: hit rate and precision in the top 3, pushed share, lift heatmap. E1–E3 checks.
- **M5 Step 4.** Rules with reasons; L3 selection; type preference. Zero breaches, identical replay, E4 check.
- **M6 Step 5.** HMM fitted unsupervised; forward filtering per customer; label-free checks (stage just before an order,
  next-action lift, switches per session, held-out log-likelihood gain); simulation-only confusion and transition recovery.
- **M7 Step 6.** Stage gate, push limits, cooling-off, templated wording with rule checks, uplift; delays from
  `world.yaml: latency`; E7, E8, E10 checks.
- **M8 Dashboard export.** `wow export-dashboard` writes `exports/dashboard_data.json` exactly to `docs/dashboard-spec.md`
  (50 showcase customers in full, every evaluation block, targets from `configs/models.yaml`, planted vs recovered), then runs
  `python dashboard/build_dashboard.py exports/dashboard_data.json exports/dashboard.html`. `tests/test_dashboard_contract.py` green.
- **M9 Planted vs recovered.** One row per effect E1–E11: planted, recovered (with the number), status recovered, partial or missed.
- **M10 Load the run into the demo.** See section 5.

## 5. The demo page (M10)
`demo/wow-goals-demo.html` is the published demo (v1.5). Its tabs are: Approach, Building blocks and data, World, Model
performance (top row) and steps 1–6 (second row). The step pages run their own small in-browser examples; leave them alone.
The World and Model performance tabs read one block:
`<script type="application/json" id="run-data"> … </script>`. It currently holds sample numbers (`meta.run_id = "sample"`),
and the page shows a "Sample numbers" notice until a real run is loaded.

Do this:
1. `uv run wow run-all` (or the milestone commands) so `exports/dashboard_data.json` exists for a real run with a run ID
   that is not "sample".
2. `python demo/load_run.py exports/dashboard_data.json exports/wow-goals-demo.html`. It validates the fields the demo needs,
   drops `customers`, and replaces only the `run-data` block.
3. Verify headless with Playwright: open `exports/wow-goals-demo.html#world` and `#perf`; no console errors; the notice shows
   the run ID, not "Sample numbers"; spot-check five numbers against `exports/dashboard_data.json`; check the width at 390 px
   has no sideways scroll.
4. `uv run pytest` (includes `tests/test_demo_contract.py`).
5. Tell me the file is ready. I will upload `exports/wow-goals-demo.html` to claude.ai to republish the demo, and
   `exports/dashboard.html` if I want the full dashboard.

Fields the demo reads: `meta` (run_id, seed, generated_at, counts: customers, l1, l2, l3, app_events, decisions);
`taxonomy` (segments, concerns, stages, l2 with id and name); `world` (segment_share, concern_prevalence,
l2_takeup with raw and resolved, stage_occupancy); `evaluation` (who, matters, interest, product, when, action, targets,
planted_vs_recovered) with the fields listed in `docs/dashboard-spec.md`. The step 3 methods must be in this order:
most popular, expert model (rule-based), filtering on raw sales, filtering weighted by outcome.

## 6. Definition of done
- `uv run wow run-all` runs end to end from a clean checkout with the default seed.
- `uv run pytest` and `uv run ruff check .` pass.
- `reports/` has one report per milestone plus `planted_vs_recovered.md`.
- `exports/dashboard.html` and `exports/wow-goals-demo.html` open offline and show the same run ID.
