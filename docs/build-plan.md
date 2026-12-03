# Build plan (v0.1)

Work one milestone at a time. Each ends with tests green, a report in `reports/`, and the
checklist below updated. Ask before changing contracts, planted effects or the exposure list.

## First prompt to paste into Claude Code
> Read CLAUDE.md, docs/design.md, this build plan and configs/. Summarise the design back to me
> in 10 bullets, list anything ambiguous, then propose the file-level plan for M0 only.
> Don't write code until I confirm.

## Milestones

### M0 Scaffold and contracts
- [x] `pyproject.toml` installs; `uv run wow --help` lists commands.
- [x] Config loaders with pydantic validation for all four YAML files.
- [x] Pandera schemas for every table in design section 5, plus truth tables.
- [x] `contracts.write()` validates before writing parquet; `contracts.read()` refuses truth paths
      unless called from `evaluation/truth_check.py`.
- Accept: `uv run pytest` green, including `test_truth_isolation.py`.

### M1 Synthetic world, no treatments
- [ ] Clients with latent traits per segment; observable attributes derived with noise.
- [ ] Exposure taxonomy; product shelf with look-through weights and weekly note churn.
- [ ] Market events, house-view changes, client events (maturities, inflows, quarter ends).
- [ ] Holdings evolve with market moves; organic trades from latent affinity.
- Accept: `reports/m1_world.md` with distributions by segment, shelf churn, events per week.

### M2 Treatments and responses
- [ ] Logging policy P0 with epsilon exploration; global and local holdouts; `logging_propensity`.
- [ ] Sessions and utterances (template paraphrases per intent and segment style, with noise).
- [ ] Response model implementing P1-P10 from `world.yaml`; RM channel with booking lag.
- [ ] `decisions` and `outcomes` tables; truth tables with true CATE per decision.
- Accept: `reports/m2_truth.md` shows each planted effect visible in the randomised arm.

### M3 Features, needs, segmentation
- [ ] Feature builders read contracts only.
- [ ] Need detector with unit tests for each need.
- [ ] Gaussian-mixture segmentation with confidence; ARI vs truth in report.

### M4 Understanding and moments
- [ ] Intent and sentiment fallback classifier (TF-IDF + logistic regression).
- [ ] Optional Claude API path in `genai/understand.py`, cached, off by default.
- [ ] LightGBM moment detector; macro-F1 and confusion matrix vs truth.

### M5 Propensity, uplift, wrapper, share-of-wallet
- [ ] Propensity model (AUC, calibration).
- [ ] T-learner and X-learner on the random arm; Qini/AUUC; correlation with true CATE.
- [ ] Naive (non-random) uplift estimate to show P10 bias.
- [ ] Wrapper preference and share-of-wallet models.
- Accept: `reports/truth_check.md` covers all models.

### M6 Decision engine
- [ ] Ranker: expected incremental value = uplift x value x fit.
- [ ] Rules gate (suitability, CKA, concentration, cooling-off, consent, fatigue) with reasons.
- [ ] Exposure to product mapping (eligible, live, house-preferred first).
- [ ] Batch, event and conversation modes; snapshots with `rec_id` and hash.

### M7 Measurement and policy comparison
- [ ] Hit ladder with configured windows; attribution with and without `rec_id`.
- [ ] Global and local holdout lift.
- [ ] Off-policy evaluation (IPS, SNIPS, DR) of P1-P3 from the P0 log.
- [ ] Forward simulation, 12 weeks, for P0-P3; bandit learns online in P3.
- [ ] Bootstrap confidence intervals at n = 50 vs n = 20,000.
- Accept: `reports/results.md` answers: which policy wins on incremental hits, value,
  quality and opt-outs, and why (linked to planted effects).

### M8 GenAI speak and artifact export
- [ ] `genai/speak.py`: segment tone, channel, grounded in house view; deterministic templates
      as fallback.
- [ ] `exports/artifact_data.json` per design section 9.
