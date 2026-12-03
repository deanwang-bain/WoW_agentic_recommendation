# M7: measurement and policy comparison

*Illustrative, synthetic data.*

Full scale: 20,000 clients, 52 weeks of P0 history, then 12 forward weeks per policy. Every
forward run starts from the same world state with the same random streams and the same daily
push budget. All numbers come from `reports/results.md`; `wow evaluate` regenerates it.

## The answer
| | P0 WoW today | P1 propensity | P2 uplift + rules | P3 bandit | P2 without cooling-off and fatigue |
|---|---|---|---|---|---|
| incremental hits / 1k clients (95% CI) | 78 [43, 111] | 74 [6, 138] | 186 [150, 219] | **214** [181, 247] | 213 [172, 246] |
| planted truth, incremental hits / 1k | 108 | 155 | 220 | 226 | 221 |
| incremental value, S$m / 1k clients | -3.8 | 0.9 | 14.7 | 16.0 | 16.3 |
| raw hit rate | 0.156 | **0.167** | 0.147 | 0.166 | 0.150 |
| quality of hits | **0.866** | 0.749 | 0.764 | 0.830 | 0.766 |
| opt-outs / 1k clients | 2.83 | 8.82 | 1.72 | **0.67** | 1.94 |
| complaints / 1k clients | 9.7 | 20.2 | 10.4 | 11.0 | 10.8 |

- **Incremental hits: P3 and P2 win, and P1 does not beat WoW today.**
  - P3, P2 and the ablation cannot be separated at this sample size, but all three clearly beat
    P0 and P1. Their CIs sit above P0's and P1's upper bounds.
  - The observable ranking matches the planted truth.
- **Raw hit rate points the wrong way.** P1 has the highest raw hit rate and the lowest
  incremental lift. It ranks exposures by P(hit), so it spends contacts on sure things: the mean
  true no-contact hit probability of its decisions is 0.238, against 0.18-0.19 for P2 and P3.
- **Incremental value** follows incremental hits: P2 and P3 at S$15-16m per 1,000 clients. P0
  and P1 are not distinguishable from zero.
- **Quality** is highest for P0. That is a composition effect, not better advice:
  - P0's hits are mostly maturity reinvestments, which are rarely reversed.
  - P2 and P3 add conversation-mode and RM-led hits, whose quality is lower in every policy
    (conversation 0.64-0.75).
  - On event pushes alone, P3 has the best quality (0.917, against P0's 0.888).
- **Opt-outs:** P3 is lowest. It sends the fewest pushes (197 per 1,000 clients a week) and
  targets them better. P1 is highest at 8.8, more than three times WoW today, with twice the
  complaints.

## Why (planted effects)
`results.md` breaks each policy's true incremental hits down by planted effect and true segment.
`evaluation/truth_check.py` produces that section, and it is the only module that reads truth.

- **P2 and P3 gain about 110-120 hits per 1,000 clients over P0.**
  - Most of the gain is **P3, delegators via RM**: +74 for P2 and +62 for P3. Uplift sees that
    Delegators respond to an RM handoff (planted 0.15) and barely to an app idea (0.01). It routes
    them to the RM, where WoW today pushes ideas.
  - The rest is the **moment** effect (+21 and +44): recommending in conversation only from the
    Consider stage on.
- **P1 gains on Validators** (P2, persuadable validators, +42) only because it contacts more.
  - Its effect per decision is the lowest of all policies (0.017).
  - It loses Delegators (-12), because propensity has no concept of the RM channel.
- **The bandit** ends close to P2. It explores towards the same RM routing and gets more from
  moments, because its conversation gate is one stage wider (Explore and later).
- **Rules ablation.** With cooling-off and fatigue on:
  - opt-outs fall 11% and complaints fall 4%;
  - observable incremental hits are 27 lower, which is within the noise;
  - the truth shows essentially no cost (220 vs 221).

  At this push budget the fatigue cap rarely binds. The rules' benefit is mostly protection
  against P5 (anxiety) and P8 (fatigue) events, which are rare.

## The observable estimate vs the truth
The observable lift runs below the planted truth: by 8-34 hits per 1,000 clients for P2, P3 and
the ablation, 30 for P0, and 81 for P1. P1's truth falls outside its CI, and P2's just outside.

The planted CATE of a decision ignores spill-overs between decisions, and a real holdout sees
them:
- **Cannibalisation:** a buy funded by switching out of another recommended exposure reverses that
  exposure's hit.
- **Push-opened sessions:** sessions that a push opened produce conversation recommendations
  with no holdout counterpart.

The more a policy contacts, the bigger the gap. P1 makes 527 conversation recommendations per
1,000 clients a week, against about 165-210 for P2 and P3. This is the realistic reading: per-decision uplift
overstates programme-level lift for contact-heavy policies.

## How each number is measured
- **Hit ladder** (`evaluation/hit_ladder.py`): engaged -> interested -> exposure hit -> quality.
  - **Exposure hit:** net look-through flow into the recommended exposure of at least S$1,000
    within the need's window (`configs/policies.yaml`).
  - **Tagged flows:** a flow carrying a `rec_id` belongs to that recommendation only. RM bookings
    count up to 14 days after a handoff.
  - **Quality:** no complaint within 90 days, and the hit is not reversed (sells of the exposure
    within 90 days exceed half the inflow).
- **Programme lift** (`evaluation/compare.py`): for every delivered decision, its outcome minus
  the mean outcome of the same policy's would-have decisions for global-holdout clients in the
  same cell.
  - The cell is mode x need x action x predicted segment. Sparse cells shrink towards their
    parent cell (20 pseudo-decisions).
  - The total is summed per 1,000 treated clients, with a client-cluster (Poisson) bootstrap CI.
  - It estimates the same quantity as the planted-truth table: the summed effect of the
    decisions a policy delivered.
  - It replaced a comparison of client totals, whose CIs were twice as wide (about +/-150 on the
    5k dev world).
- **Holdout symmetry.**
  - The push budget is applied before the holdout flag.
  - Ghost pushes count a holdout client's would-have pushes towards the fatigue counter.
  - Without these, holdout decisions would not be drawn like delivered ones: P2 showed about half
    its true lift.
- **Local holdout:** the greedy choice vs the next-best family, randomised per decision at 10%.
- **Off-policy evaluation** (`evaluation/ope.py`): IPS, SNIPS and DR of each target policy's
  incremental hits on P0's logged event opportunities.
  - The logged arm is (action family, delivered), with the logged `fam_p`. The holdout
    propensity is the realised holdout share (10.8%, not the nominal 10%).
  - It scores only the test clients, which the uplift models and the OPE copy of the bandit
    warm start never saw.
  - Maturities are excluded (see below).
- **Small-sample check:** a bootstrap of P0's push lift at n = 50 and n = 20,000 per arm.

## What else the measurement shows
- **Attribution needs the `rec_id`.**
  - In P0's history the hit rate is 0.149 with `rec_id` attribution and 0.053 with app last
    touch.
  - The RM handoff's lift is 0.051 with `rec_id` and 0.003 without it.
  - P2 gets 23% of its hits through the RM, and app-last-touch attribution would call that
    channel worthless.
- **Local holdouts expose where WoW today's family order is wrong.** In P0's history, the
  next-best family beats the greedy one:
  - for idle cash (-0.036 +/- 0.009);
  - for house-view changes on a holding (-0.051 +/- 0.015).

  The greedy choice wins clearly for maturities (+0.381) and held-away gaps (+0.143).
- **OPE vs forward.**
  - **The sanity check passes:** P0's on-policy IPS equals SNIPS exactly (39.5), and DR agrees
    (40.8).
  - **The ranking matches the forward runs:** P2 (DR 104) ≈ P3 (100) > P0 (41) ≈ P1 (38).
    Per push, OPE reads 1.4-1.9x the forward value, because the history period has higher push
    lift than the forward period.
  - **What OPE misses:**
    - OPE sees P1 as P0, because their action families are the same. P1's difference is
      exposure re-ranking and budget allocation, which OPE holds at the logged values.
    - Only the forward simulation shows that P1's re-ranking towards sure things erases its lift.
- **Small samples cannot prove incrementality.** At n = 50 per arm, P0's push lift (+0.036) has a
  95% interval of [-0.120, +0.180], and the estimate comes out zero or negative 36% of the time.
  At n = 20,000 it is [+0.028, +0.044].

## Choices made (defaults to review)
- **OPE leaves out maturities.**
  - A maturity is a sequential decision: the need recurs every day before maturity, and P0
    defers its reinvest push to the chosen lead.
  - So among logged maturity rows the family shares drift far from `fam_p`. Where P2 would pick
    reinvest, it was logged 41% of the time against 73% stated.
  - Single-row IPS then breaks (P2's IPS turned negative).
  - Calibrating `fam_p` by need and profile, or fitting a propensity model on the context, did
    not fix it.
  - Maturity timing is therefore judged by the forward simulation.
- **Bandit warm start for OPE.** A second warm start on training clients only (`bandit_ope`)
  lets OPE score P3 out of sample. The live P3 uses the full warm start.
- **"Incremental" means delivered decisions vs the same policy's holdout decisions**, not
  treated clients vs holdout clients overall. The client-level comparison answers a broader
  question (everything that happened to the client), but at this scale it is too noisy to rank
  policies.
- **Quality** counts complaints within 90 days and reversals of more than half the hit's inflow.
  A trim of an older holding in the same exposure does not count.

## Tests
- `tests/test_decision.py`:
  - IPS, SNIPS and DR recover a known value for a full and a partial target policy, with a
    realised holdout share different from the nominal one;
  - the on-policy identity holds exactly.
- `tests/test_pipeline.py`: on a tiny world, it runs simulate -> train -> forward P0/P2/P3 ->
  evaluate -> export, and checks that forward decisions validate and log propensities.
  RM-discretion contacts are the exception: by design they carry no logging propensity.
