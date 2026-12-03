# M6: decision engine

*Illustrative, synthetic data.*

## What was built
- `decision/engine.py` is shared by every policy. It builds candidates (need -> eligible action
  families -> exposures), runs the rules gate, selects with exploration and local holdouts, applies
  the daily push budget, maps exposures to products, phrases the message, and freezes a snapshot
  (`rec_id`, context, scores, rule outcomes, message, hash). Event and conversation modes. The
  overnight batch is each policy's weekly `refresh`.
- `decision/learned.py`:
  - **P1 propensity:** WoW-today action families. Exposures and the push budget are ranked by
    P(hit). Maturity timing picks the lead with the highest P(hit). Quality rules are off, as for P0.
  - **P2 uplift + rules:** expected incremental value =
    uplift(action, exposure | client, moment) x expected ticket x margin(likely wrapper) x
    (1 + 0.1 x stance).
    - Pushes only if the value exceeds the push cost (S$2).
    - Quality rules on (concentration, cooling-off, fatigue).
    - Segment-specific materiality from the predicted segment.
    - Held-away band from the share-of-wallet model.
    - Maturity lead chosen by predicted reinvest uplift at each lead.
    - Conversation recommendations only from the Consider stage on (moment detector).
  - **P3 bandit:** P2's scaffolding, with uplift from linear Thompson sampling
    (`models/bandit.py`).
    - One Bayesian linear arm per action plus a control arm fitted on the global holdout. The
      score is the sampled arm minus the sampled control, so it explores on incremental effect,
      not raw hit rate.
    - Warm-started on the P0 log, down-weighted to 20%, then updated every week from decisions
      whose outcome windows have closed.
    - Logged propensity is the Monte Carlo share of posterior draws that pick the logged candidate.
- `models/bandit.py` builds the context vector with explicit segment interactions (stance, lead,
  anxiety, held-away, late moment, house-view delta). Linear arms cannot find those
  interactions on their own.

## Choices made (defaults to review)
- **P1's action logic.** "Ranks by P(hit)" is read as the classic propensity NBA: the model ranks
  exposures and decides who gets the push budget, while action families follow WoW-today order.
  The exposure propensity model has no action input, so it cannot choose among actions.
- **Exploration in forward runs.** P1 and P2 exploit (epsilon 0); P3 explores through Thompson
  sampling. All policies keep the 10% local holdout and the 10% global holdout, so every run can
  measure its own lift.
- **The conversation gate for P3** is Explore and later (one stage wider than P2), so the bandit can
  learn where conversation pays rather than inheriting P2's rule.
- **Family-level propensities.** Every epsilon-greedy decision also logs the probability of each
  action family (`context.fam_p`), alongside the exact candidate propensity. Off-policy evaluation
  uses it (see M7). This is a field inside the free-form JSON context; the contract is unchanged.
- **The policy never sees the true stage.** The simulator now passes sessions to the policy with
  the true stage removed. P0 never used it; the change makes the guarantee explicit.

## Tests
`tests/test_decision.py`:
- logged propensities match empirical selection frequencies;
- family propensities sum to one;
- the global holdout is stable and the right size;
- the bandit posterior learns and concentrates;
- IPS, SNIPS and DR recover a known policy value even with a biased outcome model.

`tests/test_pipeline.py` runs simulate -> train -> forward P0/P2/P3 -> evaluate -> export on a tiny world.
