# M8: GenAI speak and artifact export

*Illustrative, synthetic data.*

## What was built
- `genai/speak.py` phrases a decision that ML and the rules have already made. It never picks or
  adds a product.
  - **Templates:** deterministic, by action. The need sets the opening line ("You have cash
    sitting idle."). The house-view stance is stated in words.
  - **Segment tone:**
    - Validators get the reasoning and the main risk to the view.
    - Delegators are pointed to their RM.
    - Preservers are told there is no need to act today.
    - Active Directors get the plain message.
  - **Channel:** the voice channel switches "Here is" to "I can talk you through".
  - **Claude path:** with `configs/genai.yaml: enabled: true` and `ANTHROPIC_API_KEY` set, Claude
    rewrites the template in at most 45 words.
    - It may keep only the given facts and may name only products that mapping already selected.
    - Every response is cached (`data/genai_cache/`), so reruns are reproducible.
    - Any API failure falls back to the template. The run never fails because of the API.
- `genai/understand.py` (built in M4) is the matching interface for intent and sentiment, with the
  TF-IDF fallback. In conversation mode it also extracts the exposure the client talks about.
- `export/artifact.py` writes `exports/artifact_data.json` for the HTML artifact (design section 9).
  Like everything outside `evaluation/truth_check.py`, it reads observable tables and trained
  models only.

## The export
| key | contents |
|---|---|
| `disclaimer` | "Illustrative, synthetic data." |
| `moments` | 20 moments = predicted segment x predicted stage (see below) |
| `presets` | per predicted segment x need (events) and segment x stage (conversation): the no-contact P(hit) and value per hit; per action, the model's uplift and expected incremental value; P2's choice and WoW-today's choice |
| `policies` | forward-simulation headline per policy: incremental hits and value with CIs, raw hit rate, quality, opt-outs, complaints |
| `models` | headline metrics from `models/metrics.json` |

For each of the 20 moments, `moments` gives:
- **Frequency:** the share of sessions.
- **Model-scored incremental value:** the expected incremental value of the best action, scored by
  the uplift model on P0's conversation decisions at that moment.
- **Observed lift:** delivered vs global holdout at that moment, with its n. If either arm has
  fewer than 20 decisions, the lift is null rather than shown as noise.
- **Coverage proxy:** the share of that moment's sessions where P0 and P2 made a recommendation
  in the forward runs.

The `presets` replace the hand-set weights in the artifact's simulator with real model scores.

## Choices made (defaults to review)
- **What a "moment" is.** The design asks for 20 moments, and 4 segments x 5 stages = 20 is the
  natural grid, so a moment is (predicted advice style, predicted decision stage). Predicted, not
  true: the artifact shows what the engine can actually see.
- **The Claude path is off by default and never runs in tests.** `tests/test_genai.py` sets a
  dummy key and checks that a key alone does not switch the API on.

## Tests
`tests/test_genai.py`:
- the template path runs when GenAI is disabled;
- tone varies by segment and channel;
- no product the speaker was not given ever appears;
- intent fallback and exposure extraction.

`tests/test_pipeline.py` checks that the export carries the disclaimer, has 20 moments, and has
P0 and P2 coverage.
