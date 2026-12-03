# WoW hyper-personalization model: design (v0.2)

Illustrative, synthetic data. Companion to the demo artifact and the hyper-personalisation section of the deck.

## 1. Purpose
Rebuild the synthetic customer world around the current approach and run real models on it, so we can
show, with numbers, how each step works, what each model recovers, and what WoW would show each customer.
Results feed a dashboard (`docs/dashboard-spec.md`).

## 2. The approach being simulated
Rule-based logic and AI-based models run in parallel at every step. Rule-based logic is available immediately;
AI-based models need historical data to collect and train on.

| Step | Question | Rule-based | AI-based | Output |
|---|---|---|---|---|
| 1 Who you are | Who is the customer? | Tier, age, life stage, products held | Behavioral segment (Gaussian mixture) | Profile and behavioral segment |
| 2 What matters to you | Which goals, which concerns? | Measurable concerns (`taxonomy.yaml: rule`) | Multi-label gradient boosting on stated goals, plus text features | Goals and concerns with priority |
| 3 What may interest you | Which L1 and L2 products fit? | Expert model (`products.yaml: expert`) | Collaborative filtering on concern profiles, outcome-weighted | Ranked L2 products |
| 4 Which product fits | Which L3 products can be shown? | Suitability, CKA, house view, concentration, diversity, ticket size | Product-type preference orders what passes | Up to three L3 products |
| 5 When to engage | Which journey stage? | Unambiguous events set the stage | Hidden Markov model, unsupervised (Baum–Welch) | Current stage |
| 6 Next best action | What does WoW do and say? | Stage gate, quiet hours, consent, push limits | Wording in the customer's tone (templates or LLM); uplift for pushes | Message and what happens next |

Monitor and review is always on and is the hub; the outer loop is Plan → Understand → Optimize → Transact → Plan.

## 3. The synthetic world
### 3.1 Entities (`configs/`)
- 20,000 customers in three tiers; 50 showcase customers exported in full to the dashboard.
- Five behavioral segments (truth only) drive observable behavior: trading, app use, RM contact, spending mix,
  appetite for yield, anxiety.
- Seven goals and ten concerns (`taxonomy.yaml`). Each customer has a true intensity for each concern;
  40% have stated goals on file (the supervised labels for step 2).
- Product hierarchy (`products.yaml`): 9 L1 asset classes, 19 L2 products, 24 L3 SKUs, plus weekly note launches.
- Three years of holdings, transactions, take-up and outcomes (resolved and held 90 days, or not).
- Twelve months of app and avatar event streams, generated from a true hidden stage process.
- Six months of WoW decisions with exploration (10%–20%), a global holdout and tracking IDs.

### 3.2 Planted effects (`world.yaml: planted_effects`)
| ID | Effect | Should be recovered by | Shown in |
|---|---|---|---|
| E1 | True concern-to-product fit; the expert model knows only main links | Collaborative filtering beats the expert model | Step 3 DS view |
| E2 | Concern combinations lift specific products | Combination signal | Step 3 model view |
| E3 | Pushed products (DCI, autocallable) sold without resolving concerns | Outcome weighting drops them | Step 3 DS view |
| E4 | Yield-seekers prefer notes and deposits | Type-preference model | Step 4 model view |
| E5 | Unstated goals visible only in behavior | AI-based goal model, not rules | Step 2 model view |
| E6 | True stage dynamics | Fitted HMM transitions close to truth | Step 5 model view (sim only) |
| E7 | Maturity push 25–35 days ahead works best | Uplift model | Step 6 DS view |
| E8 | Product pushes to anxious customers backfire | Cooling-off rule | Step 6 DS view |
| E9 | Delegators and preservers act through the RM | Tracking ID attribution | World tab |
| E10 | More than 2 pushes a week raises opt-outs | Push limits | Step 6 DS view |
| E11 | Consolidation works where held-away wealth and consent are high | Matching plus consent rule | Step 3 |

## 4. Data contracts (`src/wow_hp/contracts/`)
customers, profile_features, stated_goals, concerns_rule, holdings, transactions (with channel and tracking_id),
products_l1/l2/l3, takeup (with resolved, held_90d), app_events, decisions (with policy, propensity, holdout flag,
tracking_id), outcomes. Truth tables (simulator only): truth_customers (segment, traits), truth_concerns,
truth_goals, truth_stages, truth_effects.

## 5. Models and evaluation
| Step | Model | Learns from | Labels needed | Data-science checks |
|---|---|---|---|---|
| 1 | Gaussian mixture (k-means baseline) | 90 days of behavior | None | Silhouette; month-on-month stability; smallest segment; separation; ARI vs truth (sim only) |
| 2 | Multi-label gradient boosting; keyword or LLM text features | Stated goals; rule concerns as weak labels | Stated goals (exist for 40%) | Precision and recall per goal on held-out fact-finds; calibration error; coverage |
| 3 | Neighbourhood CF, outcome-weighted (factorization later) | Take-up and outcomes | None | Hit rate and precision in top 3 vs most popular, expert model, CF on raw sales; pushed share; lift heatmap |
| 4 | Rules; multiclass gradient boosting for type preference | Past holdings by type | None | Suitability breaches (0); replay identical (100%); preference top-1 vs most popular |
| 5 | Hidden Markov model (hmmlearn), Baum–Welch, rule anchors name states | Unlabelled event streams | None | Stage before an order; next-action lift; stability; held-out log-likelihood gain; confusion and transition recovery (sim only) |
| 6 | Templates or LLM with retrieval; T-learner uplift for pushes | House views; randomized pushes | Review samples | Trigger-to-message delay; reply delay; grounded share; compliance pass; push uplift vs holdout; opt-out |

## 6. Outputs
- `reports/`: one markdown report per milestone, including `planted_vs_recovered.md`.
- `exports/dashboard_data.json` and `exports/dashboard.html` (see the dashboard spec).

## 7. Swapping in real data
Replace `simulator/` with loaders that fill the same contracts. Truth checks drop out; every other check stays.
