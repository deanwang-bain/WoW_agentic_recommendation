# wow-nba

Moment-based next-best-action mock-up for OCBC WoW. **Synthetic data, real models.**
Illustrative only: no real client data, products or tickers.

A simulator generates a client world with planted ground truth (effects P1-P10 in
`configs/world.yaml`). Real models learn from the observable data only: segmentation, intent and
sentiment, moment detection, propensity, T/X-learner uplift, wrapper preference, share-of-wallet
and a linear Thompson-sampling bandit. The evaluation harness measures hit rate the way it would be
measured live (hit ladder, global and local holdouts, off-policy evaluation, forward simulation of
policies P0-P3) and checks how much of the planted truth the models recover.

- Design: `docs/design.md`
- Build plan and milestone checklist: `docs/build-plan.md`
- Working rules for Claude Code: `CLAUDE.md`

## Run it

```
uv sync --extra dev                 # add --extra genai for the optional Claude API path
uv run wow run-all                  # world -> models -> 12-week forward runs -> results -> export
uv run pytest
uv run ruff check .
```

Or step by step:

```
uv run wow make-world               # history under the P0 logging policy (M1-M2 reports)
uv run wow train                    # all models + reports/truth_check.md (M3-M5)
uv run wow simulate --policy P2_uplift_rules               # forward run (M6-M7)
uv run wow simulate --policy P2_uplift_rules --ablate cooling_off,fatigue
uv run wow evaluate                 # reports/results.md
uv run wow export-artifact          # exports/artifact_data.json (M8)
```

`--clients` and `--weeks` on `make-world` / `run-all` override the world size (default 20,000
clients x 52 weeks, about 45 minutes end to end on 4 cores). Same seed, same bytes.

## What to read
| File | What it answers |
|---|---|
| `reports/m1_world.md` | Does the synthetic world look plausible by segment? |
| `reports/m2_truth.md` | Is each planted effect visible in the randomised arm of the log? |
| `reports/truth_check.md` | How much planted truth does each model recover? |
| `reports/results.md` | Which policy wins on incremental hits, value, quality and opt-outs, and why? |
| `reports/m*_*.md` | Per-milestone notes, including the defaults chosen where the design was open |
| `exports/artifact_data.json` | 20 moments, simulator presets and policy headline for the HTML artifact |

## Layout
```
configs/            world, exposures, policies, genai
src/wow_nba/
  contracts/        pandera schemas; validate on write; truth guard
  simulator/        latent traits, shelf, market, behaviour/response model, RM channel (writes truth)
  features/         client, session, decision-context features (contracts only)
  needs/ rules/ mapping/   deterministic need detection, rules gate, exposure -> products
  models/           segmentation, intent, moment, propensity, uplift, wrapper, sow, bandit
  genai/            understand / speak behind interfaces (Claude only when enabled)
  decision/         engine (event and conversation modes, snapshots), P0 and learned P1-P3
  evaluation/       hit ladder, OPE, policy comparison, truth_check (the only truth reader)
  export/           artifact JSON
```
