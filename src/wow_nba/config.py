"""Typed loaders for the four YAML configs.

Why pydantic: every size, effect, threshold and window lives in `configs/`, so a typo there
should fail loudly at load time rather than silently change a planted effect.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SEGMENTS: tuple[str, ...] = ("AD", "VA", "BD", "PR")
STAGES: tuple[str, ...] = ("Monitor", "Learn", "Explore", "Consider", "Act")
INTENTS: tuple[str, ...] = (
    "check_portfolio",
    "market_news",
    "why_move",
    "house_view",
    "explore_ideas",
    "compare_options",
    "request_rm",
    "place_trade",
)
SENTIMENTS: tuple[str, ...] = ("negative", "neutral", "positive")
DISCLAIMER = "Illustrative, synthetic data."


def repo_root() -> Path:
    """Repo root; overridable so tests can run against a temporary data directory."""
    env = os.environ.get("WOW_NBA_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    env = os.environ.get("WOW_NBA_CONFIG_DIR")
    return Path(env) if env else repo_root() / "configs"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------- world.yaml
class ClientsCfg(_Strict):
    n: int = Field(gt=0)
    beta_subsample: int = Field(gt=0)
    tiers: dict[str, float]
    segment_mix: dict[str, float]

    @field_validator("tiers", "segment_mix")
    @classmethod
    def _sums_to_one(cls, v: dict[str, float]) -> dict[str, float]:
        if abs(sum(v.values()) - 1.0) > 1e-6:
            raise ValueError(f"shares must sum to 1, got {sum(v.values())}")
        return v

    @field_validator("segment_mix")
    @classmethod
    def _segments(cls, v: dict[str, float]) -> dict[str, float]:
        if set(v) != set(SEGMENTS):
            raise ValueError(f"segment_mix must cover {SEGMENTS}")
        return v


class CalendarCfg(_Strict):
    start: str
    history_weeks: int = Field(gt=0)
    forward_weeks: int = Field(gt=0)
    tick: str

    @field_validator("start", mode="before")
    @classmethod
    def _as_str(cls, v: Any) -> str:
        return str(v)


class ShelfCfg(_Strict):
    live_products_target: int
    structured_note_launches_per_week: float
    note_tenor_months: tuple[int, int]
    note_offer_weeks: int = 3
    house_preferred_share: float = 0.30


class MarketCfg(_Strict):
    events_per_week: dict[str, float]
    drawdown_anxiety_threshold: float
    daily_vol_by_risk: dict[int, float] = Field(
        default_factory=lambda: {1: 0.0005, 2: 0.002, 3: 0.006, 4: 0.010, 5: 0.014}
    )
    price_move_sd: float = 0.03
    house_view_initial: dict[str, float] = Field(
        default_factory=lambda: {"UW": 0.2, "N": 0.55, "OW": 0.25}
    )


class BehaviourCfg(_Strict):
    """Non-planted behaviour knobs (organic activity). Planted effects live separately."""

    organic_trade_rate_per_day: dict[str, float]
    tier_activity_mult: dict[str, float]
    buy_share: float
    session_rate_per_day: dict[str, float]
    rm_contact_rate_per_week: dict[str, float]
    push_open_base: float
    interest_given_open: float
    reinvest_no_contact: dict[str, float]
    early_redemption_base: float
    complaint_base: float
    opt_out_base: float
    anxiety_drawdown_gain: float
    anxiety_event_gain: float
    anxiety_decay: float
    anxious_threshold: float
    large_inflow_rate_per_year: float
    generic_uplift: dict[str, float]
    conversation_uplift_by_stage: dict[str, float]
    annotated_share: float
    annotator_noise: float
    organic_link_rate_per_year: float
    rm_attaches_rec_id: float
    app_attaches_rec_id: float


class WorldCfg(_Strict):
    seed: int
    clients: ClientsCfg
    calendar: CalendarCfg
    latent_traits: dict[str, dict[str, tuple[float, float]]]
    shelf: ShelfCfg
    market: MarketCfg
    behaviour: BehaviourCfg
    planted_effects: dict[str, dict[str, Any]]

    @model_validator(mode="after")
    def _effects_present(self) -> WorldCfg:
        required = {
            "P1_sure_things", "P2_persuadable_validators", "P3_delegators_via_rm",
            "P4_maturity_timing", "P5_anxiety_backfire", "P6_split_wallet",
            "P7_wrapper_taste", "P8_fatigue", "P9_house_view_tilt", "P10_confounded_history",
        }
        missing = required - set(self.planted_effects)
        if missing:
            raise ValueError(f"planted effects missing: {sorted(missing)}")
        for trait, by_seg in self.latent_traits.items():
            if set(by_seg) != set(SEGMENTS):
                raise ValueError(f"latent trait {trait} must cover {SEGMENTS}")
        return self


# ------------------------------------------------------------ exposures.yaml
class ExposureCfg(_Strict):
    id: str
    asset_class: str
    region: str
    currency: str
    risk: int = Field(ge=1, le=5)
    wrappers: list[str]
    duration: str | None = None
    credit: str | None = None
    style: str | None = None


class WrapperCfg(_Strict):
    requires_cka: bool
    margin_bps: float


class ExposuresCfg(_Strict):
    exposures: list[ExposureCfg]
    wrappers: dict[str, WrapperCfg]
    needs: list[str]
    actions: list[str]

    @model_validator(mode="after")
    def _wrappers_known(self) -> ExposuresCfg:
        ids = [e.id for e in self.exposures]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate exposure ids")
        for e in self.exposures:
            unknown = set(e.wrappers) - set(self.wrappers)
            if unknown:
                raise ValueError(f"{e.id}: unknown wrappers {unknown}")
        return self

    @property
    def ids(self) -> list[str]:
        return [e.id for e in self.exposures]

    def by_id(self, exposure_id: str) -> ExposureCfg:
        return {e.id: e for e in self.exposures}[exposure_id]


# ------------------------------------------------------------- policies.yaml
class LoggingPolicyCfg(_Strict):
    name: str
    epsilon: float = Field(ge=0, le=1)
    greedy_maturity_lead_days: int = 7
    explore_maturity_lead_days: list[int] = Field(default_factory=lambda: [3, 7, 14, 21, 28, 35, 42])
    conversation_recommend_rate: float = 0.5


class HoldoutsCfg(_Strict):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)
    global_: float = Field(alias="global", ge=0, le=1)
    local: float = Field(ge=0, le=1)


class PushesCfg(_Strict):
    materiality_threshold: dict[str, float]
    max_per_week: int
    quiet_hours: list[str]
    p0_materiality: float = 0.01
    daily_budget_per_1000_clients: float = 70.0
    need_cooldown_days: int = 14
    event_cooldown_days: int = 3


class RulesCfg(_Strict):
    cooling_off_anxiety: float
    concentration_limit: float
    link_accounts_requires_consent: bool
    idle_cash_share: float = 0.20
    drift_threshold: float = 0.10
    held_away_band_for_link: int = 2


class RankerCfg(_Strict):
    candidates_per_client: int
    recommend_from_stage: str
    fit_weight: float = 0.10
    push_cost_sgd: float = 2.0
    min_hit_sgd: float = 1000.0


class ValueCfg(_Strict):
    expected_ticket_sgd: dict[str, float]


class BanditCfg(_Strict):
    warm_weight: float = 0.2      # weight of the P0-log evidence in the warm-start posterior
    noise_var: float = 0.1        # observation noise of the linear arms
    posterior_scale: float = 1.0  # >1 explores more
    propensity_draws: int = 16    # Monte Carlo draws to estimate the logged propensity


class PoliciesCfg(_Strict):
    logging_policy: LoggingPolicyCfg
    holdouts: HoldoutsCfg
    windows_days: dict[str, int]
    pushes: PushesCfg
    rules: RulesCfg
    ranker: RankerCfg
    value: ValueCfg
    bandit: BanditCfg = BanditCfg()
    need_windows: dict[str, str]
    model_portfolios: dict[int, dict[str, float]]
    policies_to_compare: list[str]

    @field_validator("windows_days")
    @classmethod
    def _windows(cls, v: dict[str, int]) -> dict[str, int]:
        needed = {"event", "idle_cash", "maturity", "allocation", "quality", "rm_attribution"}
        if not needed <= set(v):
            raise ValueError(f"windows_days must include {sorted(needed)}")
        return v

    @field_validator("ranker")
    @classmethod
    def _stage(cls, v: RankerCfg) -> RankerCfg:
        if v.recommend_from_stage not in STAGES:
            raise ValueError(f"recommend_from_stage must be one of {STAGES}")
        return v


# ---------------------------------------------------------------- genai.yaml
class GenAICfg(_Strict):
    enabled: bool
    understand_model: str
    speak_model: str
    cache_dir: str


class Config(_Strict):
    world: WorldCfg
    exposures: ExposuresCfg
    policies: PoliciesCfg
    genai: GenAICfg

    @property
    def pushes(self) -> PushesCfg:
        return self.policies.pushes


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        return yaml.safe_load(fh)


def load_config(directory: Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load and validate all four configs.

    `overrides` is a nested dict merged into the raw YAML before validation, used by the CLI
    (`--clients`, `--weeks`) and by tests to shrink the world without editing files.
    """
    d = directory or config_dir()
    raw = {
        "world": _load_yaml(d / "world.yaml"),
        "exposures": _load_yaml(d / "exposures.yaml"),
        "policies": _load_yaml(d / "policies.yaml"),
        "genai": _load_yaml(d / "genai.yaml"),
    }
    if overrides:
        raw = _deep_merge(raw, overrides)
    return Config(**raw)


@lru_cache(maxsize=1)
def default_config() -> Config:
    return load_config()


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out
