# M4: understanding and moments

*Illustrative, synthetic data.*

## What was built
- `models/intent.py`: TF-IDF (word and character n-grams) + logistic regression for intent (8
  classes) and sentiment (3 classes), the deterministic fallback for `genai/understand.py`.
- `genai/understand.py`: optional Claude path (off by default, `configs/genai.yaml`), cached in
  `data/genai_cache/`. It extracts intent, sentiment and exposure only; it never chooses a product.
  Tests never call the API.
- `models/moment.py`: LightGBM multiclass over the five stages (Monitor, Learn, Explore,
  Consider, Act) from session features (predicted intent shares, first and last intent, sentiment,
  trigger, channel, turn count, CTA) plus predicted segment.

## Choices made
- **Language noise.** 12% of turns use an underspecified phrasing ("what about this one?") that
  does not reveal the intent, and 20% of negative or positive turns carry no sentiment word. Without
  this the classifier scored 1.00, which is unrealistic. It now scores about 0.90.
- **Label budget.** Only a labelled subset of sessions has intent and stage labels (the
  `utterance_labels` and `session_labels` contracts, as a QA team would produce). Half trains the
  intent model; the other half trains the moment model, so the moment model sees realistic
  predicted intents rather than truth.

## Result (dev world)
Intent accuracy **0.90**, sentiment **0.92**, moment macro-F1 **0.85**. Monitor and Learn are the
most confused pair.

## Result (full scale, 20,000 clients)
On all 1.39M utterances: intent **0.905**, sentiment **0.922** (labelled holdout 0.883 / 0.920).
Moment macro-F1 **0.86** on all 508k sessions. Details in `reports/truth_check.md`.
