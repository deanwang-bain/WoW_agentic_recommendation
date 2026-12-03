# Results: policy comparison

*Illustrative, synthetic data.*

## Answer
Forward simulation: 20,000 clients, 12 weeks, same world state and same random draws for every policy (common random numbers), same daily push budget.

- **incremental hits:** P3_bandit (214 [181, 247]); not separable at this sample size from P2_uplift_rules, P2 without cooling-off and fatigue
- **incremental value:** P2 without cooling-off and fatigue (S$16,304,026 [9,024,609, 22,655,458]); not separable at this sample size from P2_uplift_rules, P3_bandit
- **raw hit rate:** P1_propensity (0.167)
- **quality:** P0_wow_today_proxy (0.866)
- **fewest opt-outs:** P3_bandit (0.67 per 1k)

Incremental = each delivered decision's outcome minus the outcome of the same policy's would-have decisions for the 10% global holdout in the same cell (mode x need x action x predicted segment), summed per 1,000 treated clients, with a client-cluster bootstrap CI. Raw hit rate counts sure things too; incremental does not. The planted-truth section below explains *why* each policy lands where it does.

## Policy comparison (forward simulation)
| policy | pushes /1k clients/wk | conv. recs /1k clients/wk | raw hit rate | incr. hits /1k clients | 95% CI | incr. value S$ /1k clients | value CI | quality of hits | opt-outs /1k | complaints /1k |
|---|---|---|---|---|---|---|---|---|---|---|
| P0_wow_today_proxy | 215.071 | 148.892 | 0.156 | 77.651 | [43, 111] | -3,774,667 | [-17,131,318, 6,265,487] | 0.866 | 2.829 | 9.708 |
| P1_propensity | 236.571 | 527.260 | 0.167 | 74.289 | [6, 138] | 896,335 | [-17,880,234, 17,168,793] | 0.749 | 8.820 | 20.247 |
| P2_uplift_rules | 221.848 | 164.790 | 0.147 | 185.708 | [150, 219] | 14,655,699 | [8,797,988, 20,616,158] | 0.764 | 1.720 | 10.373 |
| P3_bandit | 196.580 | 212.015 | 0.166 | 213.751 | [181, 247] | 15,959,588 | [9,993,054, 22,121,317] | 0.830 | 0.666 | 11.039 |
| P2 without cooling-off and fatigue | 222.218 | 166.038 | 0.150 | 212.667 | [172, 246] | 16,304,026 | [9,024,609, 22,655,458] | 0.766 | 1.942 | 10.817 |

## Hit ladder by mode
Delivered decisions, windows from `configs/policies.yaml`. `holdout hit` is the same policy's would-have decisions for global-holdout clients.

| policy | mode | n delivered | engaged | interested | exposure hit | holdout hit | quality ok (hits) | opt-out 7d |
|---|---|---|---|---|---|---|---|---|
| P0_wow_today_proxy | event | 46525 | 0.346 | 0.100 | 0.220 | 0.191 | 0.888 | 0.002 |
| P0_wow_today_proxy | conversation | 32209 | 0.492 | 0.437 | 0.062 | 0.043 | 0.750 | 0.000 |
| P1_propensity | event | 51176 | 0.441 | 0.134 | 0.313 | 0.306 | 0.827 | 0.010 |
| P1_propensity | conversation | 114059 | 0.370 | 0.302 | 0.102 | 0.085 | 0.641 | 0.000 |
| P2_uplift_rules | event | 47991 | 0.168 | 0.045 | 0.133 | 0.074 | 0.843 | 0.001 |
| P2_uplift_rules | conversation | 35648 | 0.681 | 0.645 | 0.165 | 0.143 | 0.678 | 0.000 |
| P3_bandit | event | 42525 | 0.198 | 0.057 | 0.189 | 0.130 | 0.917 | 0.000 |
| P3_bandit | conversation | 45864 | 0.551 | 0.508 | 0.144 | 0.109 | 0.724 | 0.000 |
| P2 without cooling-off and fatigue | event | 48071 | 0.173 | 0.049 | 0.138 | 0.066 | 0.843 | 0.001 |
| P2 without cooling-off and fatigue | conversation | 35918 | 0.683 | 0.646 | 0.165 | 0.143 | 0.681 | 0.000 |

## Planted truth behind the results
True incremental hits of each policy's delivered decisions (sum of planted CATE), per 1,000 treated clients. The observable ranking above should match. The observable estimates run lower, because the planted CATE of a decision ignores spill-overs between decisions: a buy funded by switching out of another recommended exposure, or sessions opened by a push, whose recommendations have no holdout counterpart. The more a policy contacts, the larger that gap.

| policy | true incr. hits /1k clients | mean true CATE per decision | mean true p0 (sure-thing level) | share to AD (true) |
|---|---|---|---|---|
| P0_wow_today_proxy | 107.937 | 0.025 | 0.161 | 0.470 |
| P1_propensity | 155.393 | 0.017 | 0.238 | 0.555 |
| P2_uplift_rules | 220.230 | 0.047 | 0.179 | 0.499 |
| P3_bandit | 225.947 | 0.046 | 0.192 | 0.416 |
| P2 without cooling-off and fatigue | 221.413 | 0.048 | 0.179 | 0.500 |

Why, against WoW today (P0): the planted effects and true segments with the largest differences in true incremental hits per 1,000 clients.
- **P1_propensity** (+47 per 1k): effect moment (stage) uplift +66, effect P2 persuadable validators +42, effect P3 delegators via rm -11; by true segment VA +46, BD -12.
- **P2_uplift_rules** (+112 per 1k): effect P3 delegators via rm +74, effect moment (stage) uplift +21, effect P6 split wallet -2; by true segment BD +74.
- **P3_bandit** (+118 per 1k): effect P3 delegators via rm +62, effect moment (stage) uplift +44; by true segment BD +62.
- **P2 without cooling-off and fatigue** (+113 per 1k): effect P3 delegators via rm +75, effect moment (stage) uplift +21, effect P6 split wallet -2; by true segment BD +74.

By planted effect that applied (a decision can carry several):

| planted effect | P0_wow_today_proxy | P1_propensity | P2_uplift_rules | P3_bandit | P2 without cooling-off and fatigue |
|---|---|---|---|---|---|
| P2 persuadable validators | 39.9 | 81.9 | 53.0 | 47.3 | 54.1 |
| P3 delegators via rm | 27.0 | 15.9 | 101.3 | 89.5 | 102.0 |
| P4 maturity timing | 3.0 | 12.9 | 9.5 | 10.2 | 9.6 |
| P5 anxiety backfire | 2.9 | 2.1 | 13.9 | 13.0 | 13.9 |
| P6 split wallet | 3.3 | 6.6 | 1.2 | 2.8 | 1.2 |
| P8 fatigue | 0.2 | 1.0 | 0.2 | 0.0 | 0.8 |
| P9 house view tilt | 71.6 | 109.2 | 85.8 | 99.3 | 87.2 |
| moment (stage) uplift | 44.6 | 110.7 | 65.2 | 88.1 | 65.1 |
| none | 12.1 | 11.7 | 15.5 | 19.8 | 14.8 |

By true segment:

| segment | P0_wow_today_proxy | P1_propensity | P2_uplift_rules | P3_bandit | P2 without cooling-off and fatigue |
|---|---|---|---|---|---|
| AD | 0.5 | 4.4 | 0.3 | 0.7 | 0.3 |
| VA | 60.1 | 106.1 | 91.9 | 105.2 | 92.5 |
| BD | 27.9 | 16.2 | 101.4 | 89.7 | 102.1 |
| PR | 19.5 | 28.7 | 26.6 | 30.4 | 26.5 |

## Local holdouts: does each action beat the next best? (P0 history)
Greedy choice vs the next-best action family, randomised per decision (10%).

| need | n greedy | n local | greedy hit | next-best hit | lift | +/- |
|---|---|---|---|---|---|---|
| allocation_drift | 2289 | 251 | 0.111 | 0.088 | 0.023 | 0.037 |
| conversation | 82196 | 11067 | 0.064 | 0.055 | 0.009 | 0.005 |
| event_exposure | 21619 | 2384 | 0.045 | 0.052 | -0.008 | 0.009 |
| goal_gap | 10102 | 1123 | 0.103 | 0.123 | -0.020 | 0.020 |
| held_away_gap | 4049 | 444 | 0.258 | 0.115 | 0.143 | 0.033 |
| house_view_change_on_holding | 14194 | 1555 | 0.050 | 0.101 | -0.051 | 0.015 |
| idle_cash | 41672 | 4697 | 0.063 | 0.099 | -0.036 | 0.009 |
| maturity | 56907 | 6302 | 0.532 | 0.152 | 0.381 | 0.010 |

Forward runs, pooled over needs:

| policy | n greedy | n local | greedy hit | next-best hit | lift | +/- |
|---|---|---|---|---|---|---|
| P0_wow_today_proxy | 52682 | 6319 | 0.191 | 0.100 | 0.091 | 0.008 |
| P1_propensity | 148699 | 16536 | 0.168 | 0.163 | 0.004 | 0.006 |
| P2_uplift_rules | 75265 | 8374 | 0.150 | 0.117 | 0.034 | 0.007 |
| P3_bandit | 79447 | 8942 | 0.172 | 0.107 | 0.066 | 0.007 |
| P2 without cooling-off and fatigue | 75589 | 8400 | 0.153 | 0.122 | 0.031 | 0.007 |

## Attribution with and without `rec_id`
With `rec_id`, an RM booking that follows a handoff counts for that recommendation (up to 14 days); app-last-touch only sees app trades. Without the `rec_id` the RM channel's contribution disappears and the handoff looks worthless.

| run | hit rate (rec_id) | hit rate (app last touch) | share of hits via RM | rm_handoff lift (rec_id) | rm_handoff lift (last touch) |
|---|---|---|---|---|---|
| P0 history | 0.149 | 0.053 | 0.144 | 0.051 | 0.003 |
| P0_wow_today_proxy | 0.156 | 0.058 | 0.105 | 0.043 | 0.000 |
| P1_propensity | 0.167 | 0.098 | 0.072 | 0.117 | 0.027 |
| P2_uplift_rules | 0.147 | 0.091 | 0.233 | 0.072 | 0.001 |
| P3_bandit | 0.166 | 0.103 | 0.185 | 0.080 | 0.006 |
| P2 without cooling-off and fatigue | 0.150 | 0.093 | 0.237 | 0.076 | 0.003 |

## Off-policy evaluation from the P0 log
IPS, SNIPS and doubly robust estimates of each policy's incremental exposure hits per 1,000 event opportunities, from the history log alone, scored on the 20% test clients the models never trained on. The target picks an action family or `none` on each logged opportunity, with the exposure as logged; the holdout propensity is the realised holdout share of the log. Maturities are left out: they are a sequential decision (the need recurs daily and P0 defers its reinvest push to the chosen lead), which single-row importance weights cannot represent; the forward simulation evaluates them. The last column is the forward-simulated incremental hit rate per delivered non-maturity push in event mode, for comparison. The P0 row is the on-policy sanity check: IPS and SNIPS equal the plain delivered-minus-holdout difference exactly, and DR must agree within noise. OPE cannot see exposure re-ranking, budget re-allocation, the quality rules' effect on later decisions or online learning; the forward simulation can. Brackets are client-cluster bootstrap 95% CIs.

| policy | push share | IPS /1k opps | SNIPS /1k opps | DR /1k opps | OPE incr. per push (DR) | forward incr. per push |
|---|---|---|---|---|---|---|
| P0_wow_today_proxy (as logged) | 0.891 | 39.5 [30.2, 48.1] | 39.5 [30.7, 47.9] | 40.8 [33.1, 48.4] | 0.046 | 0.032 |
| P1_propensity | 1.000 | 40.2 [29.6, 49.6] | 40.0 [30.1, 48.9] | 37.5 [28.2, 46.1] | 0.037 | 0.019 |
| P2_uplift_rules | 0.972 | 75.9 [60.2, 88.6] | 85.1 [69.3, 99.4] | 104.4 [89.0, 117.2] | 0.107 | 0.072 |
| P3_bandit | 0.961 | 87.4 [71.0, 103.8] | 107.8 [91.4, 124.7] | 100.5 [85.4, 116.3] | 0.105 | 0.066 |

## Small-sample reality check
Bootstrap of P0's push lift (delivered vs global holdout, event mode; full-log estimate +0.036) with n decisions per arm.

| n per arm | mean lift | 95% interval | P(estimate <= 0) |
|---|---|---|---|
| 50 | 0.037 | [-0.120, +0.180] | 0.358 |
| 20000 | 0.036 | [+0.028, +0.044] | 0.000 |

At n = 50 the interval spans zero and the sign is wrong a large share of the time. A 50-client beta can show the experience works and collect qualitative feedback, but it cannot prove incrementality.

## Rules ablation (P2 with and without the quality rules)
| policy | incr. hits /1k clients | raw hit rate | quality of hits | opt-outs /1k | complaints /1k | pushes /1k clients/wk |
|---|---|---|---|---|---|---|
| P2_uplift_rules | 185.708 | 0.147 | 0.764 | 1.720 | 10.373 | 221.848 |
| P2 without cooling-off and fatigue | 212.667 | 0.150 | 0.766 | 1.942 | 10.817 | 222.218 |

With cooling-off and fatigue on, opt-outs change by -11% and complaints by -4%; incremental hits change by -27 per 1,000 clients, which is within the noise of the two estimates. The rules guard the relationship (P5 anxiety, P8 fatigue); whether they cost incremental hits is a question the sample size has to answer.
