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
- **Ghost pushes for the global holdout.** A holdout client's would-have push counts towards the
  weekly push counter that the fatigue rule reads (and towards the `pushes_7d` context feature).
  Without this, holdout clients are never thinned by fatigue, so their would-have decision stream
  drifts away from the treated one, and delivered-vs-holdout comparisons understate any policy
  that runs the rule (P2 showed about half its true lift on the 5k dev world). Behaviour (P8
  fatigue) still responds only to pushes the client actually received.

## Config additions
`policies.yaml` adds a `bandit:` section for P3:
- `warm_weight`: how much the P0 log counts in the warm start (0.2);
- `noise_var` and `posterior_scale`: the Thompson-sampling noise and the posterior width;
- `propensity_draws`: the number of posterior draws for the Monte Carlo logging propensity (16).

Contracts are unchanged in M6-M8.

## Simulator fixes found while building M7
- **Buys could create money.** Buys are sized as a share of AUM, which includes illiquid holdings,
  and any cash shortfall used to be funded from outside the bank. Frequent traders compounded
  without limit (one client grew from S$1.7M to S$6.1B in a year). Now a buy is capped at
  cash plus older liquid holdings (never below the product's minimum ticket), and the gap is
  funded by switching out of those holdings, oldest first. Switches never touch lots bought in
  the last 90 days or the exposure being bought, so they cannot look like early redemptions.
  No random draws were added, so p0 stays exact and runs stay byte-identical for a seed. Switch
  sells are labelled `organic` in the truth table, as the client's own decision, so the truth
  contract is unchanged.
- **Early redemption counts only a reversal of the hit.** The quality check used to fail a hit on
  any sell in the exposure within 90 days, including a trim of an older holding. Now it fails
  when those sells exceed half of the inflow that made the hit.

## Tests
`tests/test_decision.py`:
- logged propensities match empirical selection frequencies;
- family propensities sum to one;
- the global holdout is stable and the right size;
- the bandit posterior learns and concentrates;
- IPS, SNIPS and DR recover a known policy value even with a biased outcome model.

`tests/test_pipeline.py` runs simulate -> train -> forward P0/P2/P3 -> evaluate -> export on a tiny world.
