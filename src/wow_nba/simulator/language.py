"""Synthetic conversations: session stage, intents, sentiment and utterance text.

Text comes from template paraphrases per intent, coloured by segment style and sentiment, with
noise (typos, dropped words, label noise via ambiguous phrasings) so the intent classifier has a
realistic job rather than a lookup.
"""

from __future__ import annotations

import random

from wow_nba.config import INTENTS, SEGMENTS, SENTIMENTS, STAGES

STAGE_P = {
    "organic": {"AD": [0.30, 0.15, 0.20, 0.20, 0.15], "VA": [0.25, 0.35, 0.20, 0.13, 0.07],
                "BD": [0.45, 0.25, 0.12, 0.10, 0.08], "PR": [0.45, 0.30, 0.12, 0.09, 0.04]},
    "push": {"AD": [0.15, 0.20, 0.25, 0.25, 0.15], "VA": [0.10, 0.40, 0.25, 0.17, 0.08],
             "BD": [0.30, 0.30, 0.15, 0.15, 0.10], "PR": [0.25, 0.40, 0.17, 0.13, 0.05]},
    "research": {s: [0.0, 0.05, 0.15, 0.40, 0.40] for s in SEGMENTS},
}
ANXIOUS_STAGE_P = [0.50, 0.35, 0.08, 0.05, 0.02]
TURNS = {"Monitor": (1, 2), "Learn": (2, 3), "Explore": (2, 4), "Consider": (3, 5), "Act": (2, 4)}
INTENT_P = {  # order: INTENTS
    "Monitor": [0.55, 0.30, 0.12, 0.03, 0.0, 0.0, 0.0, 0.0],
    "Learn": [0.05, 0.15, 0.40, 0.38, 0.02, 0.0, 0.0, 0.0],
    "Explore": [0.03, 0.05, 0.10, 0.17, 0.55, 0.10, 0.0, 0.0],
    "Consider": [0.0, 0.0, 0.03, 0.10, 0.25, 0.47, 0.13, 0.02],
    "Act": [0.0, 0.0, 0.0, 0.03, 0.04, 0.15, 0.28, 0.50],
}
SEG_INTENT_TILT = {  # multiplicative tilt on INTENT_P
    "AD": [1, 1, 0.8, 0.6, 1.2, 1.1, 0.3, 1.6],
    "VA": [1, 1, 1.4, 1.6, 1, 1.2, 0.7, 0.9],
    "BD": [1.2, 0.8, 0.8, 0.7, 0.8, 0.8, 3.0, 0.5],
    "PR": [1.4, 1, 1.2, 1, 0.8, 0.9, 1.3, 0.6],
}

TEMPLATES: dict[str, list[str]] = {
    "check_portfolio": [
        "how is my portfolio doing", "show me my holdings", "what's my portfolio worth today",
        "how much have I made this month", "can you show my positions", "what is my balance now",
        "how are my investments performing", "give me a portfolio summary",
    ],
    "market_news": [
        "what's happening in the markets today", "any big news on {exp}",
        "what moved the market today", "anything I should know about {exp} today",
        "give me the market update", "what's the latest on {exp}",
    ],
    "why_move": [
        "why did my {exp} drop", "why is {exp} down so much", "what caused the fall in {exp}",
        "why did {exp} jump today", "explain the move in {exp}", "why is my portfolio down",
        "what's behind the swing in {exp}",
    ],
    "house_view": [
        "what is the bank's view on {exp}", "do you still like {exp}",
        "what's the house view on {exp} and the counter argument", "is the research team positive on {exp}",
        "has the view on {exp} changed", "what does your CIO think about {exp}",
        "what's the rationale behind the call on {exp}",
    ],
    "explore_ideas": [
        "any ideas for my idle cash", "what should I invest in now", "what are good opportunities in {exp}",
        "suggest something for my portfolio", "where can I put money to work", "any ideas around {exp}",
        "what would you add to my portfolio",
    ],
    "compare_options": [
        "compare the options for {exp}", "fund or ETF for {exp}, which is better",
        "what are the fees and risks of these options", "show me products for {exp}",
        "which product gives {exp} exposure", "what's the difference between these two",
        "what's the yield on the note versus the fund",
    ],
    "request_rm": [
        "can my RM call me", "I'd like to speak to my relationship manager",
        "please ask my banker to contact me", "let me discuss this with my RM first",
        "can someone call me about {exp}", "book a call with my RM",
    ],
    "place_trade": [
        "buy {exp} for me", "I want to invest 20k in {exp}", "place the order",
        "go ahead and buy it", "invest in the {exp} fund", "execute the trade", "top up my {exp}",
    ],
}
STYLE = {
    "AD": (["", "", "quick one:", "fyi"], ["", "", "keep it short", "no fluff"]),
    "VA": (["", "", "before I decide,", "help me understand,"], ["", "", "and the downside case?", "what's the evidence?"]),
    "BD": (["", "", "not sure,", "my RM usually handles this,"], ["", "", "what would you advise?", "should I leave it to my RM?"]),
    "PR": (["", "", "honestly,", "just checking,"], ["", "", "I don't want to lose money", "is it safe?"]),
}
SENTIMENT_WORDS = {
    "negative": ["I'm worried.", "this is scary.", "not happy about this.", "I'm nervous,", "ugh,"],
    "neutral": ["", "", "", "ok,", "hi,"],
    "positive": ["great,", "nice gains!", "happy with this,", "thanks!", "good news,"],
}

# Phrasings that do not reveal the intent: the label is still the true intent, so these cap the
# achievable classifier accuracy (~0.9) the way real, underspecified chat turns do.
AMBIGUOUS = ["what do you think?", "tell me more about {exp}", "and {exp}?", "hmm, ok", "can you help with {exp}",
             "what about this one?", "so what now?", "anything I should know?", "and then?"]
AMBIGUOUS_SHARE = 0.12
UNMARKED_SENTIMENT_SHARE = 0.20  # negative/positive turns with no sentiment word


def _typo(rnd: random.Random, s: str) -> str:
    if len(s) < 6:
        return s
    i = rnd.randint(1, len(s) - 3)
    return s[:i] + s[i + 1] + s[i] + s[i + 2 :]


def sample_stage(rnd: random.Random, seg: int, kind: str, anxious: bool) -> str:
    """Stage draw; anxious clients mostly monitor and seek reassurance."""
    p = ANXIOUS_STAGE_P if (anxious and kind != "research") else STAGE_P[kind][SEGMENTS[seg]]
    return rnd.choices(STAGES, weights=p)[0]


_TILTED = {
    (st, s): [a * b for a, b in zip(INTENT_P[st], SEG_INTENT_TILT[s], strict=True)]
    for st in STAGES for s in SEGMENTS
}


def generate_session(
    rnd: random.Random, stage: str, seg: int, anxious: bool, exp_label: str
) -> tuple[list[str], list[str], list[str]]:
    """Return (texts, intents, sentiments) for one session."""
    lo, hi = TURNS[stage]
    n = rnd.randint(lo, hi)
    p = _TILTED[(stage, SEGMENTS[seg])]
    sp = (0.65, 0.30, 0.05) if anxious else (0.12, 0.63, 0.25)
    pre, post = STYLE[SEGMENTS[seg]]
    texts, intents, sents = [], [], []
    for _ in range(n):
        intent = rnd.choices(INTENTS, weights=p)[0]
        sent = rnd.choices(SENTIMENTS, weights=sp)[0]
        pool = AMBIGUOUS if rnd.random() < AMBIGUOUS_SHARE else TEMPLATES[intent]
        t = rnd.choice(pool).format(exp=exp_label)
        mark = sent == "neutral" or rnd.random() >= UNMARKED_SENTIMENT_SHARE
        parts = [rnd.choice(SENTIMENT_WORDS[sent if mark else "neutral"]), rnd.choice(pre), t, rnd.choice(post)]
        text = " ".join(x for x in parts if x).strip()
        r = rnd.random()
        if r < 0.10:
            text = _typo(rnd, text)
        elif r < 0.15:
            words = text.split()
            if len(words) > 4:
                del words[rnd.randrange(len(words))]
                text = " ".join(words)
        if rnd.random() < 0.5:
            text = text.lower()
        texts.append(text)
        intents.append(intent)
        sents.append(sent)
    return texts, intents, sents


def exposure_label(exp_id: str) -> str:
    """Plain-language label used in utterances (synthetic, no tickers)."""
    words = {
        "cash_sgd": "SGD cash", "cash_usd": "USD cash", "fx_usd": "US dollar", "fx_eur": "euro",
        "fx_jpy": "yen", "fx_aud": "Aussie dollar", "fx_cnh": "yuan",
        "bond_sgd_govt_short": "SGS bonds", "bond_usd_govt_short": "short Treasuries",
        "bond_usd_govt_long": "long Treasuries", "bond_usd_ig_short": "short IG bonds",
        "bond_usd_ig_long": "long IG bonds", "bond_asia_ig": "Asia IG bonds",
        "bond_asia_hy": "Asia high yield", "bond_em_local": "EM local bonds", "eq_sg": "Singapore stocks",
        "eq_sg_reits": "S-REITs", "eq_us_large": "US large caps", "eq_us_tech_quality": "US tech",
        "eq_europe": "European stocks", "eq_japan": "Japan stocks", "eq_china_hk": "China and HK stocks",
        "eq_india": "India stocks", "eq_asia_income": "Asia income stocks", "cmdty_gold": "gold",
        "cmdty_energy": "oil and energy", "multi_income": "income funds",
        "multi_balanced": "balanced funds", "alt_private_credit": "private credit",
    }
    return words.get(exp_id, exp_id.replace("_", " "))
