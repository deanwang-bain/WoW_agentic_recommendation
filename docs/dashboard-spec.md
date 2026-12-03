# Dashboard spec (v0.3)

The dashboard shows the synthetic world, the model results and what WoW would show each customer.
It is one self-contained HTML file built from `dashboard/template.html` with the run's JSON embedded,
so it opens offline, can be emailed, and can be published as an artifact. Illustrative, synthetic data.

```
wow run-all            # simulate → train → decide → evaluate
wow export-dashboard   # writes exports/dashboard_data.json and exports/dashboard.html
```
`dashboard/build_dashboard.py <data.json> <out.html>` does the embedding (stdlib only).
`dashboard/sample_data.json` lets the template render before the pipeline exists; `dashboard/preview.html` is that render.

## The demo page uses the same export
`demo/wow-goals-demo.html` (the published demo) has World and Model performance tabs that read a
`<script type="application/json" id="run-data">` block. `demo/load_run.py` fills it from
`exports/dashboard_data.json` (without `customers`). Fields the demo needs: `meta` (run_id, seed, generated_at, counts),
`taxonomy` (segments, concerns, stages, l2), `world` (all four), `evaluation` (all six steps, targets, planted_vs_recovered).

## Tabs
| Tab | What it shows |
|---|---|
| World | Run summary; segment mix; concern prevalence; L2 take-up, raw vs resolved; stage occupancy; planted vs recovered |
| 1 Who you are | Profile, rule-based and AI-based segment; membership and features; segmentation metrics |
| 2 What matters to you | Goals with their concerns and priority; why the model inferred the top AI item; precision, recall, calibration |
| 3 What may interest you | Ranked L2 products with the three signals and the rule outcome; method comparison; lift heatmap |
| 4 Which product fits | Path L1 → L2 → L3 for each pick; not shown and why; type preference; rule audit |
| 5 When to engage | Event stream with stage probabilities; fitted transitions; label-free checks; simulation-only confusion |
| 6 Next best action | Stage, action and message; what the model was given; delays and quality measures |
| Models | Every metric against its target from `configs/models.yaml` |

Each step tab has the same four foldable sections as the demo: how it works, business view (customer),
model view, data-science view. Sections 3 and 4 start folded.

## Data contract: `exports/dashboard_data.json`
Probabilities and shares are 0–1. IDs come from `configs/taxonomy.yaml` and `configs/products.yaml`.

```jsonc
{
  "meta": { "run_id": "str", "seed": 0, "generated_at": "ISO date", "illustrative": true,
            "counts": { "customers": 0, "l1": 0, "l2": 0, "l3": 0, "app_events": 0, "decisions": 0 } },
  "taxonomy": { "goals": [{"id","name","category"}], "concerns": [{"id","name","goal"}],
                "stages": [{"id","name"}], "segments": [{"id","name"}],
                "l1": [{"id","name"}], "l2": [{"id","name","l1"}], "l3": [{"id","name","l2"}], "events": [{"id","name"}] },
  "world": { "segment_share": {"<segment>": 0.0}, "concern_prevalence": {"<concern>": 0.0},
             "l2_takeup": {"<l2>": {"raw": 0.0, "resolved": 0.0}}, "stage_occupancy": {"<stage>": 0.0} },
  "customers": [{
    "id": "str", "label": "str", "summary": "str",
    "profile": { "demographics": [["label","value","rule|ml", 0.0]], "relationship": [...], "behaviors": [...] },
    "segment": { "rule": "str", "ai": "<segment>", "ai_conf": 0.0, "membership": {"<segment>": 0.0},
                 "features": [["feature", "customer value", "segment average"]] },
    "goals":    [{ "goal": "<goal>", "value": 0.0, "source": "stated|ml", "conf": 0.0, "evidence": "str" }],
    "concerns": [{ "concern": "<concern>", "value": 0.0, "source": "rule|ml", "conf": 0.0, "evidence": "str" }],
    "explanation": { "item": "str", "base": 0.0, "signals": [["signal", 0.0]] },
    "matching": [{ "l2": "<l2>", "score": 0.0, "parts": {"affinity": 0.0, "people_like_you": 0.0, "combination": 0.0},
                   "expert": true, "outcome": "pick|pass|blocked|route|held|down", "pick": 1, "l3": "<l3>|null", "reason": "str" }],
    "preference": { "<product type>": 0.0 },
    "events": [{ "event": "<event>", "posterior": {"<stage>": 0.0} }],
    "stage_now": "<stage>",
    "nba": { "stage": "<stage>", "action": "str", "message": "str", "then": "str", "context": {} },
    "truth": { "segment": "<segment>", "concerns": {"<concern>": 0.0}, "stages": ["<stage>"] }   // simulator only
  }],
  "evaluation": {
    "who":      { "model": "str", "silhouette": 0.0, "stability": 0.0, "smallest_share": 0.0, "separation": 0.0, "ari_vs_truth": 0.0 },
    "matters":  { "model": "str", "per_goal": [{"goal","precision","recall"}], "calibration_error": 0.0, "coverage": 0.0 },
    "interest": { "model": "str", "methods": [{"name","hit_at_3","precision_at_3","pushed_share"}],
                  "lift": { "concerns": ["<concern>"], "l2": ["<l2>"], "values": [[0.0]] } },
    "product":  { "model": "str", "breaches": 0, "replay_identical": 1.0, "pref_top1": 0.0, "pref_top1_popular": 0.0, "routed_share": 0.0 },
    "when":     { "model": "str", "stage_before_order": 0.0, "next_action_lift": 0.0, "switches_per_session": 0.0,
                  "loglik_gain": 0.0, "transitions": [[0.0]], "sim_confusion": [[0.0]] },
    "action":   { "model": "str", "trigger_to_message_median_min": 0, "trigger_to_message_p95_min": 0, "reply_median_s": 0,
                  "reply_p95_s": 0, "grounded": 0.0, "compliance": 0.0, "push_uplift_pts": 0.0, "opt_out_monthly": 0.0 },
    "targets":  { "<metric path>": "target text" },
    "planted_vs_recovered": [{ "effect": "E1…", "planted": "str", "recovered": "str", "status": "recovered|partial|missed" }]
  }
}
```
Matrices in `when` follow the stage order in `taxonomy.stages`. `lift.values` are percentage points.

## Rules for the dashboard
- Wording: see `docs/wording.md` (customer; rule-based and AI-based; matching, not recommendation; expert model).
- Truth fields render only in sections labelled "simulation only".
- The template never computes model results; it only displays what the pipeline exported.
