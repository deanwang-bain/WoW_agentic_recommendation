# M0: scaffold and contracts

*Illustrative, synthetic data.*

## What exists
- `wow_nba.config`: pydantic loaders for `world.yaml`, `exposures.yaml`, `policies.yaml`,
  `genai.yaml`. Unknown keys, shares that do not sum to 1, missing planted effects or windows
  fail at load time.
- `wow_nba.contracts`: a pandera schema for every table in design section 5, plus truth and
  annotation tables. `write()` validates (strict columns, types, value sets) before writing
  parquet; `read()` refuses truth tables unless the caller is `simulator/` or
  `evaluation/truth_check.py` (runtime check, on top of the static import scan).

## Contract additions to review
The design lists key fields only. These were added because later milestones need them; each is
marked `# added:` in `contracts/schemas.py`.

| Table | Added | Why |
|---|---|---|
| clients | `declared_wealth_band` | KYC wealth band; share-of-wallet model needs a denominator |
| exposures | `style` | already in `exposures.yaml` |
| products | `name`, `primary_exposure` | display; exposure-to-product mapping |
| client_events | types `opt_out`, `complaint`, `accounts_linked`; `known_ts`, `product_id` | hit ladder quality and opt-out; maturities are known at booking (no look-ahead) |
| sessions | `rec_id`, `cta` | engagement and interest levels of the hit ladder |
| decisions | `delivered`, `explored`, `segment_pred`, `session_id`, `lead_days`, `context` | analyse the log, run uplift and OPE without re-deriving policy internals |
| outcomes | `hit_rec_id`, `hit_app_last_touch`, `window_days` | attribution report for P3 |
| new: `utterance_labels`, `session_labels` | hand-labelled sample (5% of sessions) | supervised intent and moment models need observable labels |
| new truth: `truth_trades` | cause of each trade | truth check of attribution |

## Config additions
`world.yaml: behaviour` holds the organic (no-contact) behaviour that is not a planted effect.
`policies.yaml` gains `need_windows`, `windows_days.link_accounts`, push budget, cooldowns,
need thresholds, `ranker.fit_weight`, `push_cost_sgd`, `min_hit_sgd`, and `value.expected_ticket_sgd`.
Planted effects and the exposure taxonomy are unchanged.
