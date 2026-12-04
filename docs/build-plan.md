# Build plan (v0.3)

One milestone per session. Each ends with tests green, a report in `reports/`, and this checklist updated.
Ask before changing a contract, a planted effect or the taxonomy.

## Kick-off prompt
See `prompts/00-kickoff.md`.

## Milestones
### M0 Scaffold and contracts
- [x] `uv sync --extra dev` works; `uv run wow --help` lists commands
- [x] Pydantic loaders for every YAML in `configs/`
- [x] Pandera schemas for every table in design section 4, plus truth tables; validate on write
- [x] `tests/test_truth_isolation.py` green
- Done: `reports/m0_scaffold.md`
### M1 World: customers, products, holdings
- [x] Customers with segment traits, tiers, consent, stated goals for 40%
- [x] Concern intensities (truth) and rule-measurable inputs (cash share, concentration, maturities…)
- [x] L1/L2/L3 shelf with weekly note launches; holdings and transactions over 3 years
- Accept: `reports/m1_world.md` with distributions by segment
### M2 World: take-up, outcomes, events, decisions
- [x] Take-up from true fit (E1, E2), push bias (E3), type preference (E4); resolved and held-90d outcomes
- [x] App and avatar event streams from the true stage process (E6)
- [x] Six months of decisions with exploration, holdout, tracking IDs; responses with E7–E11
- Accept: `reports/m2_truth.md` showing each planted effect in the randomized data
### M3 Steps 1–2: segmentation and goals
- [x] Gaussian mixture segmentation (k-means baseline); metrics and ARI vs truth
- [x] Rule-based concerns; multi-label gradient boosting on stated goals; keyword text features (LLM optional)
- Accept: precision, recall and calibration per goal; E5 recovered
- Done: `reports/m3_models.md` (silhouette below target; see its open items)
### M4 Step 3: matching
- [x] Expert model baseline; neighbourhood CF on concern profiles, raw and outcome-weighted; combination signal
- [x] Hold-out evaluation: hit rate and precision in top 3, pushed share; lift heatmap
- Accept: E1, E2, E3 recovered
- Done: `reports/m4_matching.md` (E1 and E3 recovered; E2 partial, 3 of 5 planted pairs; see its open items)
### M5 Step 4: rules and preference
- [x] Rule-based checks with reasons; L3 selection; type-preference model
- Accept: zero breaches, identical replay, preference beats most popular; E4 recovered
- Done: `reports/m5_product.md` (0 breaches, replay 100%; preference +8 pts, below the +15 target, ceiling +9; E4 partial)
### M6 Step 5: stage model
- [x] hmmlearn CategoricalHMM, Baum–Welch, rule anchors name states; forward filtering per customer
- Accept: label-free checks; transition recovery and confusion (sim only); E6 recovered
- Done: `reports/m6_stages.md` (E6 recovered, transition error 0.002; label-free targets met; one step per customer-day
  on hmmlearn's `BaseHMM`, since a day holds several events and a session count; see its choices)
### M7 Step 6: next best action
- [x] Stage gate, push limits, cooling-off; templated wording (LLM optional) with checks; T-learner uplift
- [x] Simulated delays from `world.yaml: latency`
- Accept: E7, E8, E10 recovered; delay and quality measures computed
- Done: `reports/m7_actions.md` (E7, E8, E10 recovered; step 6 targets met; new output table `next_actions`, one
  next best action per customer with its context, checks and simulated delays; see its decisions and open items)
### M8 Dashboard
- [ ] `wow export-dashboard` writes `exports/dashboard_data.json` matching `docs/dashboard-spec.md`
- [ ] `dashboard/build_dashboard.py` embeds it into `dashboard/template.html` → `exports/dashboard.html`
- [ ] A contract test validates the export against the spec
- Accept: dashboard opens offline and every tab renders from real results
### M9 Planted vs recovered
- [ ] One table, every effect: planted, recovered, status; shown on the World tab and the demo's Model performance tab
### M10 Load the run into the demo
- [ ] `python demo/load_run.py exports/dashboard_data.json exports/wow-goals-demo.html`
- [ ] Open it headless (Playwright): no console errors; World and Model performance tabs show the run ID, not "Sample numbers"
- [ ] Every number on those two tabs matches `exports/dashboard_data.json`
- Accept: `exports/wow-goals-demo.html` ready to upload to claude.ai to republish the demo
