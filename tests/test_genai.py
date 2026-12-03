"""GenAI interfaces: deterministic fallbacks by default, never an API call in tests."""

from __future__ import annotations

import pytest

from wow_nba.config import load_config
from wow_nba.genai.speak import Speaker, template
from wow_nba.genai.understand import EXPOSURE_WORDS, Understander, asks_for_ideas, extract_exposure


@pytest.fixture()
def cfg(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-never-used")
    return load_config()


def test_speaker_is_template_only_when_disabled(cfg) -> None:  # noqa: ANN001
    assert not cfg.genai.enabled
    sp = Speaker(cfg)
    assert not sp.enabled  # a key alone does not switch the API on
    msg = sp.say("explain", "gold", "house_view_change_on_holding", 1, "VA")
    assert msg == template("explain", "gold", "house_view_change_on_holding", 1, "VA")


def test_tone_by_segment_and_channel() -> None:
    va = template("explain", "gold", "house_view_change_on_holding", 1, "VA")
    bd = template("explain", "gold", "house_view_change_on_holding", 1, "BD")
    pr = template("reinvest", "sgs bonds", "maturity", 0, "PR", lead_days=21)
    assert "overweight" in va and "risk" in va  # validators get the reasoning and the counter-view
    assert "RM" in bd
    assert "21 days" in pr and "no need to act today" in pr
    voice = template("show_impact", "us tech", "event_exposure", 0, None, channel="voice")
    assert "talk you through" in voice


def test_speaker_never_names_a_product_it_was_not_given(cfg) -> None:  # noqa: ANN001
    msg = Speaker(cfg).say("idea", "us tech", "idle_cash", 1, "AD", products=["UT-0001"])
    assert "UT-" not in msg  # the template path names the exposure, not products


def test_understand_falls_back_to_classifier(cfg) -> None:  # noqa: ANN001
    class Stub:
        def predict(self, texts):  # noqa: ANN001, ANN202
            import numpy as np

            return np.array(["market_news"] * len(texts)), np.array(["neutral"] * len(texts)), np.zeros(len(texts))

    u = Understander(cfg, classifier=Stub())
    assert not u.enabled
    intents, _, _ = u.classify(["what happened to gold today"])
    assert list(intents) == ["market_news"]


def test_exposure_extraction_and_idea_keywords() -> None:
    ids = list(EXPOSURE_WORDS)
    assert ids[extract_exposure(["worried about gold", "and us tech?"], ids)] == "eq_us_tech_quality"
    assert extract_exposure(["hello"], ids) == -1
    assert asks_for_ideas(["any ideas to invest my cash?"]) and not asks_for_ideas(["how am I doing"])
