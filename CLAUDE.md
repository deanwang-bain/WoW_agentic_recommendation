# CLAUDE.md: WoW hyper-personalization model

## What this repo is
A synthetic customer world built around the current WoW approach, with real models for each of the six steps,
a dashboard that shows the results, and the run loaded into the WoW demo page (World and Model performance tabs). The data is synthetic; the models are real. The simulator plants
known effects; models never see the truth; the evaluation checks what they recover.

Read before writing code: `docs/design.md`, `docs/wording.md`, `docs/dashboard-spec.md`, `docs/build-plan.md`,
then every file in `configs/`. Work one milestone at a time.

## Golden rules
1. **Truth isolation.** Only `simulator/` writes truth tables (`data/truth/`). Only `evaluation/truth_check.py`
   and the dashboard export's "simulation only" fields read them. `tests/test_truth_isolation.py` enforces this.
2. **Contracts are the seam.** Every table matches a schema in `contracts/` and is validated on write.
   Real data must slot in by replacing `simulator/` with loaders, nothing else.
3. **Config-driven and seeded.** Sizes, effects, thresholds and model settings live in `configs/`.
   The same seed gives identical outputs.
4. **Rule-based and AI-based run in parallel** at every step. Rule-based outputs are always produced; AI-based
   outputs sit alongside them, never replace them silently.
5. **Logged exploration.** Decisions store policy, propensity, holdout flag and tracking ID. Never drop them.
6. **Unsupervised where labels don't exist.** The stage model never trains on stage labels; anchor events only
   seed and name states. The goal model trains only on stated goals and weak labels from rules.
7. **Wording** follows `docs/wording.md` everywhere, including logs and the dashboard.
8. **Synthetic only.** No real customer data, tickers or product names. Outputs say "Illustrative, synthetic data".
9. **Dashboard and demo display, never compute.** All numbers come from `exports/dashboard_data.json`.
   In `demo/wow-goals-demo.html` change only the `run-data` block, and only through `demo/load_run.py`.
10. **Ask before changing** a contract, a planted effect or the taxonomy.

## Commands
```
uv sync --extra dev                       # add --extra genai for the optional language-model path
uv run wow make-world                     # M1–M2
uv run wow train                          # M3–M7
uv run wow evaluate                       # all data-science checks + planted vs recovered
uv run wow export-dashboard               # M8: JSON + self-contained HTML in exports/
uv run wow run-all                        # everything, end to end
python dashboard/build_dashboard.py dashboard/sample_data.json dashboard/preview.html   # template preview
python demo/load_run.py exports/dashboard_data.json exports/wow-goals-demo.html          # M10: run into the demo
uv run pytest && uv run ruff check .
```

## Layout
```
configs/      taxonomy, products, world, policies, models, genai
docs/         design, wording, dashboard spec, build plan
prompts/      kick-off and milestone prompts
src/wow_hp/
  contracts/  pandera schemas + validated read/write
  simulator/  customers, shelf, holdings, take-up, events, decisions; the only writer of truth
  features/   features from contracts only
  models/     segmentation, goals, matching, preference, stage, uplift
  rules/      concerns, suitability, guardrails, stage gate, push limits
  decision/   six-step pipeline per customer; decision log with tracking IDs
  evaluation/ per-step checks, label-free stage checks, planted vs recovered, truth_check
  export/     dashboard_data.json
dashboard/    template.html, build_dashboard.py, sample_data.json, preview.html
demo/         wow-goals-demo.html (published demo, v1.5) and load_run.py
tests/
```
If you use another coding agent, copy this file to AGENTS.md.
