# wow-nba

Moment-based next-best-action mock-up for OCBC WoW. **Synthetic data, real models.**
Illustrative only: no real client data, products or tickers.

A simulator generates a client world with planted ground truth. Real models (segmentation,
moment detection, propensity, uplift, wrapper preference, share-of-wallet, a contextual bandit)
learn from the observable data only. The evaluation harness measures hit rate the way it would be
measured live (hit ladder, holdouts, off-policy evaluation) and checks how much planted truth the
models recover.

- Design: `docs/design.md`
- Build plan: `docs/build-plan.md`
- Working rules for Claude Code: `CLAUDE.md`

```
uv sync --extra dev
uv run wow --help
uv run pytest
```
