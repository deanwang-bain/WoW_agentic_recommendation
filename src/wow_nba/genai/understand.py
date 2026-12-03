"""Understand: intent and sentiment per utterance, plus the exposure a client is talking about.

Default path is the in-repo TF-IDF + logistic regression classifier (`models/intent.py`), trained
on the hand-labelled sample. With `configs/genai.yaml: enabled: true` and an API key, Claude
labels utterances instead (cached). GenAI only extracts; it never decides.
"""

from __future__ import annotations

import json
import os
import re

import numpy as np

from wow_nba.config import INTENTS, SENTIMENTS, Config

EXPOSURE_WORDS = {
    "cash_sgd": ["sgd cash"], "cash_usd": ["usd cash"], "fx_usd": ["us dollar"], "fx_eur": ["euro"],
    "fx_jpy": ["yen"], "fx_aud": ["aussie dollar"], "fx_cnh": ["yuan"],
    "bond_sgd_govt_short": ["sgs bonds"], "bond_usd_govt_short": ["short treasuries"],
    "bond_usd_govt_long": ["long treasuries"], "bond_usd_ig_short": ["short ig bonds"],
    "bond_usd_ig_long": ["long ig bonds"], "bond_asia_ig": ["asia ig bonds"],
    "bond_asia_hy": ["asia high yield"], "bond_em_local": ["em local bonds"],
    "eq_sg": ["singapore stocks"], "eq_sg_reits": ["s-reits"], "eq_us_large": ["us large caps"],
    "eq_us_tech_quality": ["us tech"], "eq_europe": ["european stocks"], "eq_japan": ["japan stocks"],
    "eq_china_hk": ["china and hk stocks"], "eq_india": ["india stocks"],
    "eq_asia_income": ["asia income stocks"], "cmdty_gold": ["gold"], "cmdty_energy": ["oil and energy"],
    "multi_income": ["income funds"], "multi_balanced": ["balanced funds"],
    "alt_private_credit": ["private credit"],
}
IDEA_KEYWORDS = re.compile(
    r"\b(invest|buy|idea|ideas|compare|options|put money|fund|product|order|top up|suggest|add|execute)\b"
)


_PATTERNS: dict[tuple[str, ...], tuple[re.Pattern, dict[str, int]]] = {}


def extract_exposure(texts: list[str], exposure_ids: list[str]) -> int:
    """Deterministic entity match: index of the last exposure mentioned, or -1."""
    key = tuple(exposure_ids)
    if key not in _PATTERNS:
        alts = sorted(((w, j) for j, e in enumerate(exposure_ids) for w in EXPOSURE_WORDS.get(e, [])),
                      key=lambda x: -len(x[0]))
        _PATTERNS[key] = (re.compile("|".join(re.escape(w) for w, _ in alts)), {w: j for w, j in alts})
    pat, lookup = _PATTERNS[key]
    found = -1
    for t in texts:
        for m in pat.finditer(t.lower()):
            found = lookup[m.group(0)]
    return found


def asks_for_ideas(texts: list[str]) -> bool:
    """WoW-today rule: the client used idea/compare/trade words."""
    return any(IDEA_KEYWORDS.search(t.lower()) for t in texts)


class Understander:
    def __init__(self, cfg: Config, classifier=None) -> None:  # noqa: ANN001
        self.cfg = cfg
        self.classifier = classifier
        self.enabled = cfg.genai.enabled and bool(os.environ.get("ANTHROPIC_API_KEY"))

    def classify(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (intent labels, sentiment labels, P(negative)) for each utterance."""
        if self.enabled:
            out = [self._claude(t) for t in texts]
            if all(o is not None for o in out):
                intents = np.array([o[0] for o in out])
                sents = np.array([o[1] for o in out])
                return intents, sents, (sents == "negative").astype(float)
        if self.classifier is None:
            raise RuntimeError("no intent classifier fitted; run `wow train`")
        return self.classifier.predict(texts)

    def _claude(self, text: str) -> tuple[str, str] | None:
        from wow_nba.genai.cache import ResponseCache

        cache = ResponseCache(self.cfg.genai.cache_dir)
        model = self.cfg.genai.understand_model
        prompt = (
            "Classify this private-banking chat message. Reply with JSON only: "
            f'{{"intent": one of {list(INTENTS)}, "sentiment": one of {list(SENTIMENTS)}}}.\n'
            f"Message: {text}"
        )
        raw = cache.get(model, prompt)
        if raw is None:
            try:
                import anthropic

                msg = anthropic.Anthropic().messages.create(
                    model=model, max_tokens=60, messages=[{"role": "user", "content": prompt}]
                )
                raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            except Exception:
                return None
            cache.put(model, prompt, raw)
        try:
            d = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
            if d["intent"] in INTENTS and d["sentiment"] in SENTIMENTS:
                return d["intent"], d["sentiment"]
        except (ValueError, KeyError):
            pass
        return None
