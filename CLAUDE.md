# CLAUDE.md: WoW NBA mock-up

## What this repo is
A working mock-up of a moment-based next-best-action (NBA) engine for OCBC WoW.
The data is synthetic; the models are real. A simulator generates a client world with
**planted ground truth**, real models learn only from the observable data, and an
evaluation harness checks how much of the planted truth they recover.

Read before writing code: `docs/design.md`, then `docs/build-plan.md`, then `configs/*.yaml`.
Work milestone by milestone (M0 to M8). Do not start a milestone until the previous one passes.

## Golden rules
1. **Truth isolation.** Only `simulator/` writes truth tables (`data/truth/`). Only
   `evaluation/truth_check.py` reads them. Models, features, rules and decisions never see
   truth. `tests/test_truth_isolation.py` enforces this; keep it passing.
2. **Contracts are the seam.** Every table matches a schema in `contracts/` and is validated on
   write. Swapping synthetic for real data later must be a loader change, not a model change.
3. **Config-driven and seeded.** All sizes, effects, thresholds and windows live in `configs/`.
   Same seed gives byte-identical outputs.
4. **Randomised, logged exploration.** The logging policy explores (epsilon) and every decision
   row stores `logging_propensity`. Never drop it: uplift and off-policy evaluation depend on it.
5. **Real models only in the decision path.** No hand-set scores. Deterministic logic is allowed
   only in `needs/`, `rules/` and `mapping/`, and is labelled as such.
6. **GenAI behind interfaces.** `genai/understand.py` and `genai/speak.py` call the Claude API
   only when `configs/genai.yaml: enabled: true`; otherwise they use deterministic fallbacks.
   Tests never call the API. Key comes from `ANTHROPIC_API_KEY`. Cache all responses.
7. **GenAI never picks a product.** It extracts intent and sentiment, and it phrases a decision
   that ML and rules have already made.
8. **Synthetic only.** No real client data, no real tickers or product names. Every report and
   export carries "Illustrative, synthetic data".
9. **Ask before changing** a contract, a planted effect, or the exposure taxonomy.

## Commands
```
uv sync --extra dev            # add --extra genai for the Claude API path
uv run wow make-world          # M1-M2: simulate history with the logging policy
uv run wow train               # M3-M5: fit all models, write truth-check report
uv run wow simulate --policy P2_uplift_rules --weeks 12   # M7: forward simulation
uv run wow evaluate            # M7: hit ladder, holdout lift, off-policy evaluation
uv run wow export-artifact     # M8: JSON for the HTML artifact
uv run pytest
uv run ruff check .
```

## Layout
```
configs/            world.yaml, exposures.yaml, policies.yaml, genai.yaml
docs/               design.md, build-plan.md
src/wow_nba/
  contracts/        pandera schemas + read/write helpers (validate on write)
  simulator/        latent traits, shelf, market, behaviour/response model, RM channel
  features/         client, portfolio, session and exposure features (from contracts only)
  needs/            deterministic need detection (drift, concentration, idle cash, maturity...)
  models/           segmentation, intent fallback, moment, propensity, uplift, wrapper, sow, bandit
  rules/            suitability, CKA, concentration, cooling-off, consent, fatigue
  mapping/          exposure -> eligible shelf products
  genai/            understand (intent, sentiment) and speak (message), with fallbacks
  decision/         batch, event and conversation modes; snapshots with rec_id
  evaluation/       hit ladder, holdouts, off-policy evaluation, truth_check
  export/           artifact JSON
data/  reports/  exports/   (git-ignored outputs)
tests/
```

## Conventions
- Python 3.11+, pandas + pyarrow, parquet files under `data/`, DuckDB for ad-hoc queries.
- LightGBM for supervised models; T-/X-learner, IPS/SNIPS/DR and linear Thompson sampling are
  implemented in-repo (small, readable, testable) rather than pulled from heavy libraries.
- Type hints everywhere; docstrings say *why*, not just what. Ruff clean.
- No notebooks in `src/`. Exploratory notebooks go in `notebooks/` and are not imported.
- Each milestone ends with: tests green, a short report in `reports/mX_*.md`, and an update
  to the milestone checklist in `docs/build-plan.md`.
