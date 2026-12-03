"""Speak: phrase a decision that ML and rules have already made. Never picks a product.

Deterministic templates by action, need, segment tone and channel are the default. With
`configs/genai.yaml: enabled: true` the Claude API rewrites the template (cached), constrained to
the facts given: exposure, house-view stance and the products already selected.
"""

from __future__ import annotations

import os

from wow_nba.config import Config

STANCE_WORDS = {-1: "underweight", 0: "neutral", 1: "overweight"}
TONE = {
    "AD": ("", ""),
    "VA": ("", " Our reasoning and the main risk to this view are in the note."),
    "BD": ("", " Your RM can walk you through it."),
    "PR": ("", " There's no need to act today; this is to help you plan."),
    None: ("", ""),
}
TEMPLATES = {
    "explain": "Our house view on {exp} is now {stance}. Here is what changed and what it means for your holding.",
    "show_impact": "{exp} moved today. Here is the impact on your portfolio.",
    "idea": "An idea for you: {exp}, which fits your profile; our house view is {stance}.",
    "reinvest": "Your {exp} holding matures in {lead} days. Here are ways to reinvest it.",
    "rm_handoff": "Your RM would like to discuss {exp} with you.",
    "hold_for_brief": "Added to your RM's brief: {exp}.",
    "link_accounts": "See your whole picture: link your other accounts to get advice on all your wealth.",
    "execute": "Ready when you are: you can invest in {exp} in one tap.",
}
NEED_LEAD = {
    "idle_cash": "You have cash sitting idle. ",
    "allocation_drift": "Your mix has drifted from your plan. ",
    "concentration": "Your portfolio is concentrated. ",
    "goal_gap": "You're behind on a goal. ",
    "held_away_gap": "",
}


def template(action: str, exp_label: str, need: str, stance: int, segment: str | None = None,
             lead_days: float | None = None, channel: str = "push") -> str:
    lead = "" if lead_days is None or lead_days != lead_days else f"{int(lead_days)}"
    body = TEMPLATES[action].format(exp=exp_label, stance=STANCE_WORDS.get(int(stance), "neutral"), lead=lead)
    pre, post = TONE.get(segment, ("", ""))
    text = f"{NEED_LEAD.get(need, '')}{pre}{body}{post}"
    if channel == "voice":
        text = text.replace("Here is", "I can talk you through").replace("Here are", "I can go through")
    return text


class Speaker:
    """Batch-friendly wrapper: templates by default, Claude when enabled (tests never enable)."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.enabled = cfg.genai.enabled and bool(os.environ.get("ANTHROPIC_API_KEY"))
        self._client = None
        self._cache = None
        if self.enabled:
            from wow_nba.genai.cache import ResponseCache

            self._cache = ResponseCache(cfg.genai.cache_dir)

    def say(self, action: str, exp_label: str, need: str, stance: int, segment: str | None = None,
            lead_days: float | None = None, channel: str = "push", products: list[str] | None = None) -> str:
        base = template(action, exp_label, need, stance, segment, lead_days, channel)
        if not self.enabled:
            return base
        return self._claude(base, segment, channel, products or [])

    def _claude(self, base: str, segment: str | None, channel: str, products: list[str]) -> str:
        prompt = (
            "Rewrite this private-banking app message in plain English, at most 45 words. "
            "Keep every fact; add no product, number or claim that is not given. "
            f"Client style: {segment or 'unknown'}. Channel: {channel}. "
            f"Products already selected (may be named, never add others): {', '.join(products) or 'none'}.\n"
            f"Message: {base}"
        )
        model = self.cfg.genai.speak_model
        assert self._cache is not None
        hit = self._cache.get(model, prompt)
        if hit is not None:
            return hit
        try:
            if self._client is None:
                import anthropic

                self._client = anthropic.Anthropic()
            msg = self._client.messages.create(
                model=model, max_tokens=200, messages=[{"role": "user", "content": prompt}]
            )
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip() or base
        except Exception:  # API down or key invalid: fall back, do not fail the run
            return base
        self._cache.put(model, prompt, text)
        return text
