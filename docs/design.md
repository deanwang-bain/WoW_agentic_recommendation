# WoW NBA mock-up: design (v0.1, draft)

Illustrative, synthetic data. Companion to the "OCBC WoW: from profiles to moments" artifact.

## 1. Purpose
Show, with real models, how a moment-based NBA engine for WoW would work and how its hit rate
would be measured. The data is synthetic, but generated from a known causal world, so we can
check what the models get right, and show why uplift and holdouts matter.

Three questions the mock-up must answer:
1. Does recommending at **exposure** level (one level above products), with products mapped
   by rules and the RM, produce a usable, learnable recommendation?
2. How do we measure **hit rate** credibly when the client may act in-app or through the RM?
3. What does each **timing** add: overnight batch, event trigger, in-conversation re-ranking?

## 2. Principles
- **Planted truth.** The simulator knows each client's true traits and true response to every
  action. Models never see it; the evaluation compares them against it.
- **Exposure, not product.** ML ranks ~30 stable exposures. Products churn; exposures don't.
- **Needs are facts, not predictions.** Drift, concentration, idle cash and maturities are
  computed deterministically.
- **Uplift over propensity.** Rank by incremental effect, not by who would act anyway.
- **Every recommendation is traceable.** A `rec_id` follows the client into the RM brief and the
  booking, so RM-executed trades are attributed.
- **Same contracts as real data.** The simulator writes the same tables OCBC data would fill.

## 3. Architecture
```mermaid
flowchart LR
  subgraph SIM[Simulator: hidden truth]
    LT[Latent client traits] --> BR[Behaviour and response model]
    MK[Market events and house views] --> BR
  end
  BR -->|observable tables| DC[(Data contracts)]
  BR -->|truth tables| TS[(Truth store)]
  DC --> FE[Features]
  FE --> ND[Needs: rules]
  FE --> SG[Segmentation]
  GU[GenAI understand] --> MD[Moment detector]
  FE --> MD
  FE --> UP[Propensity and uplift]
  FE --> WP[Wrapper preference]
  ND --> RK[Ranker / bandit]
  SG --> RK
  MD --> RK
  UP --> RK
  RK --> RG[Rules gate] --> MP[Exposure to product mapping] --> DL[(Decision log)]
  MP --> GS[GenAI speak]
  DL --> BR
  DL --> EV[Evaluation]
  TS --> EV
```
The decision log feeds back into the simulator: the forward simulation responds to the policy's
own decisions, so policies can be compared end to end.

## 4. The synthetic world
### 4.1 Entities and default scale (`configs/world.yaml`)
- 20,000 clients across three wealth tiers; a 50-client subsample mirrors the WoW beta.
- 29 exposures (`configs/exposures.yaml`): cash, FX, bonds by duration and credit, equities by
  region and style, gold, energy, multi-asset, private credit.
- ~250 live shelf products across wrappers: deposits, bonds, unit trusts, ETFs, listed stocks,
  structured notes, dual-currency investments (DCI), precious-metal account. Structured notes
  launch weekly and expire, so the product list churns while the exposure list does not.
- Each product carries look-through weights to exposures, a risk rating, a complexity flag
  (CKA required), tenor, currency, minimum ticket, margin and a house-preferred flag.
- 52 weeks of history, then a 12-week forward simulation per policy. Daily tick.

### 4.2 Latent traits (truth only)
Per client: true advice style (AD, VA, BD, PR), self-direction, risk appetite, digital affinity,
anxiety baseline, held-away share of wealth, yield-enhancement taste, and an affinity vector
over exposures. Observable behaviour (trades, sessions, RM contacts, questions) is generated
from these, with noise.

### 4.3 Planted effects
Each effect is named, sized in `world.yaml`, and has a model or rule expected to recover it.

| ID | Effect | What it should teach | Recovered by |
|---|---|---|---|
| P1 | Sure things: Directors trade a lot regardless; idea uplift ~0 | Propensity ranks them top, uplift should not | Uplift vs propensity comparison |
| P2 | Persuadable Validators: explaining a house-view change on a held exposure, with the counter-view, lifts action | Moment + action type matter, not just exposure | Uplift by action; moment detector |
| P3 | Delegators act through the RM: idea uplift ~0, RM-handoff uplift high, booked 2-14 days later | RM channel needs `rec_id` attribution | Hit ladder with and without `rec_id` |
| P4 | Maturity timing: Preserver reinvestment is 35% with no contact, +20 pts with a push 25-35 days before, +3 pts under 7 days | Event timing has value | Event engine; uplift by lead time |
| P5 | Anxiety backfire: ideas during anxiety reduce engagement and raise early redemptions and complaints | Cooling-off rule protects quality | Quality metric; rules gate ablation |
| P6 | Split wallet: account-linking invites work where held-away share and consent are high; consolidation follows within 60 days | Share-of-wallet is a separate need | SoW estimator; link action uplift |
| P7 | Wrapper taste: yield-seekers pick notes and DCIs, others funds, ETFs and bonds | Wrapper is learnable per client | Wrapper preference model |
| P8 | Fatigue: beyond 2 pushes a week, response decays and opt-outs rise | Fewer, better pushes | Fatigue rule; opt-out metric |
| P9 | House-view tilt: small lift on overweight exposures, small drag on underweight | Fit term belongs in the score | Ranker feature importance |
| P10 | Confounded history: RMs targeted the wealthiest decile outside the random arm | Naive estimates are biased | Naive vs randomised uplift |

### 4.4 How history is generated
History is produced by a **logging policy** that mimics WoW today (`P0_wow_today_proxy`: rank
ideas by risk profile and house view) with 20% epsilon exploration across eligible actions.
A 10% global holdout gets no proactive pushes and only generic house-view answers. Every
decision row stores the probability the logging policy assigned to the chosen action.

## 5. Data contracts (`src/wow_nba/contracts/`)
| Table | Grain | Key fields |
|---|---|---|
| clients | client | tier, age_band, risk_profile, cka_passed, consent_data_sharing, rm_id, language |
| exposures | exposure | asset_class, region, currency, duration, credit, risk_rating |
| products | product | wrapper, risk_rating, requires_cka, tenor, currency, min_ticket, margin_bps, house_preferred, launch, expiry |
| product_exposures | product x exposure | weight (look-through) |
| house_views | exposure x date | stance (UW, N, OW), conviction |
| market_events | event | type, exposures, magnitude, ts |
| client_events | client x event | type (maturity, inflow, goal_milestone, quarter_end), amount, ts |
| holdings | client x product x date | units, value_sgd |
| transactions | trade | client, product, side, amount, channel (app, rm), ts, rec_id (nullable) |
| sessions | session | client, channel (voice, text), triggered_by (push, organic), start, n_turns |
| utterances | session x turn | text |
| decisions | rec_id | client, ts, mode, moment_pred, need, action, exposure, wrapper, products_shown, scores, logging_propensity, policy, holdout_flag, rule_outcomes, message, snapshot_hash |
| outcomes | rec_id | engaged, interested, exposure_hit, hit_channel, hit_value, quality_ok, opt_out |

Truth tables (simulator only): `truth_clients`, `truth_utterances` (intent, sentiment),
`truth_sessions` (stage), `truth_effects` (true CATE per decision).

## 6. Models
| Model | Type | Inputs | Target | Algorithm | Truth check |
|---|---|---|---|---|---|
| Segmentation | Unsupervised | 8 behaviour features, 90 days | n/a | Gaussian mixture, k=4, with confidence | Adjusted Rand index vs true style |
| Intent and sentiment | NLP | Utterance text | 8 intents, 3 sentiments | TF-IDF + logistic regression (fallback); Claude API optional | Accuracy vs truth |
| Moment detector | Supervised | Session context, trigger, intent, segment | 5 stages | LightGBM multiclass | Macro-F1 vs true stage |
| Needs | Rules | Holdings, events, calendar | Need flags | Deterministic | Unit tests |
| Exposure propensity | Supervised | Client x exposure x context | Exposure hit in window | LightGBM binary | AUC, calibration |
| Uplift | Causal | Same + action, random arm only | Incremental hit | T-learner and X-learner, LightGBM bases | Qini/AUUC; correlation with true CATE |
| Wrapper preference | Supervised | Client x exposure | Wrapper chosen | LightGBM multiclass | Log-loss vs true taste |
| Share-of-wallet | Supervised | Transfers, inflows vs AUM, activity | Held-away band | LightGBM ordinal | MAE vs truth |
| Policy | Bandit | Context vector | Action x exposure | Linear Thompson sampling | Off-policy value (IPS, SNIPS, DR) |

**Score used by the ranker:** expected incremental value =
uplift(action, exposure | client, moment) x value(exposure, likely wrapper) x house-view fit,
then filtered by the rules gate. Value = expected ticket x margin, from config.

## 7. Decision flow
1. **Overnight batch.** For every client: needs, segment, top-10 candidate exposures with scores.
   Cached; no client contact.
2. **Event trigger.** For each market or client event: find affected clients via look-through
   exposure; apply segment materiality threshold and fatigue cap; decide whether to push.
   The push carries the **need**, never a product.
3. **Conversation.** Per turn: understand (intent, sentiment) -> moment detector -> re-rank the
   cached shortlist with session features -> rules gate -> map exposure to products -> speak.
   A recommendation is made only from the Consider stage onwards.
4. **Handoff.** On RM handoff or recommendation, freeze a snapshot (`rec_id`, inputs, scores,
   rule outcomes, message, hash). The RM brief and any booking carry the `rec_id`.

## 8. Measurement
### 8.1 Hit ladder (`configs/policies.yaml: windows_days`)
| Level | Definition | Window |
|---|---|---|
| Engagement | Push opened or follow-up asked | Same day |
| Interest | Asked for options or an RM call | Same session |
| Exposure hit (main KPI) | Net flow into the recommended exposure, any product, any channel | 7 days event; 30 days idle cash or maturity; 90 days allocation |
| Quality | Held 90 days, no early redemption or complaint, portfolio closer to target | 90 days |

A hit counts through any product whose look-through exposure matches, including RM bookings.
RM bookings are attributed by `rec_id`; a second report shows what is lost without it (P3).

### 8.2 Incrementality
- **Global holdout (10%)**: does the whole programme beat doing nothing?
- **Local holdouts (10% per action family)**: does each action beat the next best alternative?
- Report incremental exposure-hit rate, incremental value, quality rate, opt-out rate.

### 8.3 Policy comparison (forward simulation, 12 weeks)
| Policy | Ranks by | Expected lesson from planted truth |
|---|---|---|
| P0 WoW-today proxy | Risk profile + house view | Baseline |
| P1 Propensity | P(hit) | Best raw hit rate, weak incremental lift (P1 sure things) |
| P2 Uplift + rules | Incremental value, gated | Best incremental value and quality (P2, P4, P5) |
| P3 Bandit | Thompson sampling on context | Approaches P2 and keeps learning |

Also: off-policy estimates (IPS, SNIPS, DR) of P1-P3 from the P0 log, compared with their
forward-simulated value, to show OPE works before any live test.

### 8.4 Small-sample reality check
Bootstrap confidence intervals for incremental hit rate at n = 50 (beta) vs n = 20,000.
Shows why the beta can give qualitative signal but not statistical proof.

## 9. Outputs
- `reports/`: one markdown report per milestone, plus `truth_check.md` and `results.md`.
- `exports/artifact_data.json`: for the HTML artifact. Moments (20) with observed frequency,
  incremental value and P0-vs-P2 coverage proxy; simulator presets with real model scores
  replacing the hand-set weights.

## 10. Swapping in real data
Replace `simulator/` with loaders that fill the same contracts. Truth checks drop out; holdouts,
OPE and the hit ladder stay. Exposure taxonomy and product look-through tagging must come from
the bank's product and research teams.

## 11. Open questions
1. House-view granularity (asset class only, or region, duration, currency): sets the exposure list.
2. Product shelf data: is look-through exposure tagging available?
3. Can RM bookings carry a `rec_id`?
4. Compliance view on exposure-level recommendations (likely still advice under MAS guidance).
5. Target compute environment (laptop vs Databricks).
