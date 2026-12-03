"""Typed loaders for every YAML file in `configs/`, plus the checks that tie them together.

Why pydantic: sizes, planted effects, thresholds and model settings all live in `configs/`, so a typo
there must fail at load time instead of silently changing the world or a rule. Every model forbids
unknown keys for the same reason. The cross-file checks catch an id that one file uses and another
never defines (a concern in an expert link, a stage in the transition matrix, a segment in a threshold).
"""

from __future__ import annotations

import os
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

DISCLAIMER = "Illustrative, synthetic data."
CONFIG_FILES = ("taxonomy", "products", "world", "policies", "models", "genai")
PRODUCT_TYPES = ("deposit", "structured", "account", "etf", "fund", "bond", "insurance", "service")
_TOL = 1e-6


def repo_root() -> Path:
    """Repo root; `WOW_HP_ROOT` points it elsewhere so tests can write to a temporary data folder."""
    env = os.environ.get("WOW_HP_ROOT")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    return repo_root() / "configs"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _unique_ids(items: list, what: str) -> None:
    ids = [i.id for i in items]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate {what} ids: {dupes}")


def _share(v: dict[str, float], what: str) -> dict[str, float]:
    if any(x < 0 for x in v.values()) or abs(sum(v.values()) - 1) > _TOL:
        raise ValueError(f"{what} must be non-negative and sum to 1, got {sum(v.values()):.6f}")
    return v


# ------------------------------------------------------------------ taxonomy.yaml
class Goal(_Strict):
    id: str
    name: str
    category: str


class Concern(_Strict):
    id: str
    name: str
    goal: str
    rule: str | None  # null: only the AI-based model can infer this concern


class Segment(_Strict):
    id: str
    name: str


class Stage(_Strict):
    id: str
    name: str
    hub: bool = False


class Event(_Strict):
    id: str
    name: str
    anchor: str | None = None  # names a state of the stage model; never a training label


class Taxonomy(_Strict):
    goals: list[Goal]
    concerns: list[Concern]
    behaviors: list[str]
    segments: list[Segment]
    stages: list[Stage]
    stage_cycle: list[str]
    trigger_types: list[str]
    events: list[Event]

    @model_validator(mode="after")
    def _consistent(self) -> Taxonomy:
        for what in ("goals", "concerns", "segments", "stages", "events"):
            _unique_ids(getattr(self, what), what)
        goals, stages = self.goal_ids, self.stage_ids
        bad = [c.id for c in self.concerns if c.goal not in goals]
        if bad:
            raise ValueError(f"concerns point to unknown goals: {bad}")
        bad = [e.id for e in self.events if e.anchor is not None and e.anchor not in stages]
        if bad:
            raise ValueError(f"events anchor unknown stages: {bad}")
        if sum(s.hub for s in self.stages) != 1:
            raise ValueError("exactly one stage must be the hub")
        if set(self.stage_cycle) - set(stages) or self.hub in self.stage_cycle:
            raise ValueError("stage_cycle must list known stages and leave out the hub")
        return self

    @property
    def goal_ids(self) -> list[str]:
        return [g.id for g in self.goals]

    @property
    def concern_ids(self) -> list[str]:
        return [c.id for c in self.concerns]

    @property
    def segment_ids(self) -> list[str]:
        return [s.id for s in self.segments]

    @property
    def stage_ids(self) -> list[str]:
        return [s.id for s in self.stages]

    @property
    def event_ids(self) -> list[str]:
        return [e.id for e in self.events]

    @property
    def hub(self) -> str:
        return next(s.id for s in self.stages if s.hub)

    def rule_variables(self) -> set[str]:
        """Every variable named in a concern rule: the columns the `concerns_rule` table must carry."""
        names: set[str] = set()
        for c in self.concerns:
            if c.rule:
                names |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", c.rule)) - {"and", "or", "not"}
        return names


# ------------------------------------------------------------------ products.yaml
class L1(_Strict):
    id: str
    name: str


class L2(_Strict):
    id: str
    l1: str
    name: str
    risk: int = Field(ge=1, le=5)
    complex: bool  # needs CKA and an RM hand-off
    house_view: Literal["OW", "N", "UW"]
    type: Literal[PRODUCT_TYPES]  # type: ignore[valid-type]
    expert: list[str]  # concerns the rule-based expert model links to this product (main links only)
    adds_to: str | None = None  # exposure theme a purchase adds to, for the concentration rule


class L3(_Strict):
    id: str
    l2: str
    name: str
    house_preferred: bool
    min_ticket: int = Field(ge=0)
    # Optional: an SKU whose wrapper differs from its L2 (an index ETF inside an equity-fund L2).
    type: Literal[PRODUCT_TYPES] | None = None  # type: ignore[valid-type]


class Products(_Strict):
    l1: list[L1]
    l2: list[L2]
    l3: list[L3]

    @model_validator(mode="after")
    def _consistent(self) -> Products:
        for what in ("l1", "l2", "l3"):
            _unique_ids(getattr(self, what), what)
        l1 = {x.id for x in self.l1}
        bad = [x.id for x in self.l2 if x.l1 not in l1]
        if bad:
            raise ValueError(f"L2 products point to unknown L1: {bad}")
        l2 = {x.id for x in self.l2}
        bad = [x.id for x in self.l3 if x.l2 not in l2]
        if bad:
            raise ValueError(f"L3 products point to unknown L2: {bad}")
        return self

    def l2_by_id(self) -> dict[str, L2]:
        return {x.id: x for x in self.l2}

    def l3_type(self, l3: L3) -> str:
        """The L3's own type if it sets one, otherwise its L2's."""
        return l3.type or self.l2_by_id()[l3.l2].type


# ------------------------------------------------------------------ world.yaml
class CustomersCfg(_Strict):
    n: int = Field(gt=0)
    showcase: int = Field(ge=0)
    beta_subsample: int = Field(gt=0)
    tiers: dict[str, float]
    fact_find_share: float = Field(ge=0, le=1)
    consent_data_sharing: float = Field(ge=0, le=1)

    @field_validator("tiers")
    @classmethod
    def _tiers(cls, v: dict[str, float]) -> dict[str, float]:
        return _share(v, "tiers")

    @model_validator(mode="after")
    def _sizes(self) -> CustomersCfg:
        if self.showcase > self.n or self.beta_subsample > self.n:
            raise ValueError("showcase and beta_subsample cannot exceed n")
        return self


class CalendarCfg(_Strict):
    start: date
    history_years: int = Field(gt=0)
    app_event_months: int = Field(gt=0)
    decision_log_months: int = Field(gt=0)
    tick: Literal["day"]

    @model_validator(mode="after")
    def _windows(self) -> CalendarCfg:
        if max(self.app_event_months, self.decision_log_months) > 12 * self.history_years:
            raise ValueError("event and decision windows must fit inside the history")
        return self


def _range(v: tuple[float, float], what: str, low: float = 0) -> tuple[float, float]:
    if not low <= v[0] <= v[1]:
        raise ValueError(f"{what} must be [min, max] with {low} <= min <= max, got {list(v)}")
    return v


class ShelfCfg(_Strict):
    structured_note_launches_per_week: int = Field(ge=0)
    note_tenor_months: tuple[int, int]
    note_l2_mix: dict[str, float]  # which structured L2 each launched note belongs to
    tenor_months: dict[str, tuple[int, int]]  # fixed-term L2 products

    @field_validator("note_tenor_months")
    @classmethod
    def _tenor(cls, v: tuple[int, int]) -> tuple[int, int]:
        return _range(v, "note_tenor_months", low=1)  # type: ignore[return-value]

    @field_validator("note_l2_mix")
    @classmethod
    def _mix(cls, v: dict[str, float]) -> dict[str, float]:
        return _share(v, "note_l2_mix")

    @field_validator("tenor_months")
    @classmethod
    def _tenors(cls, v: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
        for k, r in v.items():
            _range(r, f"tenor_months.{k}", low=1)
        return v


Pair = tuple[float, float]
Probability = Annotated[float, Field(ge=0, le=1)]


class PopulationCfg(_Strict):
    """Observable profile parameters by segment or tier (added in M1)."""

    age: dict[str, Pair]
    age_range: tuple[int, int]
    dependants: dict[str, Annotated[float, Field(ge=0)]]
    cka_passed: dict[str, Probability]
    has_rm: dict[str, Probability]
    customers_per_rm: int = Field(gt=0)
    tenure_years: Pair
    aum_sgd: dict[str, Pair]
    income_to_aum: Pair
    planned_cash_share: Pair
    fact_find_months: int = Field(gt=0)
    new_dependant: dict[str, Probability]
    foreign_tuition: Pair
    family_spend_goal_share: Probability
    pension_age: int = Field(gt=0)


class Measure(_Strict):
    """A measurable input responds to true concern intensity c as coef[0] + coef[1] x c, plus noise."""

    coef: Pair
    noise_sd: float = Field(ge=0)


class PortfolioCfg(_Strict):
    positions: tuple[int, int]
    dirichlet_alpha: float = Field(gt=0)
    retirement_plan_share: Probability
    l1_mix: dict[str, dict[str, float]]
    rollover: Probability
    redeploy_monthly: Pair
    redeploy_min_share: Probability
    trade_size_share: Probability
    trade_redraws: int = Field(ge=0)
    tradable_types: list[Literal[PRODUCT_TYPES]]  # type: ignore[valid-type]
    concentration_excludes: list[Literal[PRODUCT_TYPES]]  # type: ignore[valid-type]

    @field_validator("l1_mix")
    @classmethod
    def _mixes(cls, v: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        for seg, mix in v.items():
            _share(mix, f"portfolio.l1_mix.{seg}")
        return v


class MarketCfg(_Strict):
    monthly_return: dict[str, Pair]  # L1 -> [mean, sd]
    income_yield: dict[str, float]  # L2 -> annual yield
    cash_yield: float
    drawdown_threshold: Probability


# Planted effects: one model per effect, so a renamed or mistyped parameter fails at load time.
class E1(_Strict):
    source: str
    note: str


class E2(_Strict):
    links: list[tuple[str, str, str, float]]  # [concern, concern, l2, lift]


class PushedProduct(_Strict):
    push_from: dict[str, float]  # concern -> rate at which the product is pushed to customers with it
    resolve_rate: float = Field(ge=0, le=1)


class E3(_Strict):
    pushed: dict[str, PushedProduct]
    note: str


class E4(_Strict):
    yield_seekers_prefer: list[Literal[PRODUCT_TYPES]]  # type: ignore[valid-type]
    others_prefer: list[Literal[PRODUCT_TYPES]]  # type: ignore[valid-type]


class E5(_Strict):
    signals: dict[str, list[str]]  # goal -> observable signals that reveal it
    note: str


class E6(_Strict):
    transitions: dict[str, dict[str, float]]
    note: str


class E7(_Strict):
    base_reinvest_no_contact: float = Field(ge=0, le=1)
    push_25_35d_uplift: float
    push_under_7d_uplift: float


class E8(_Strict):
    state: str
    idea_push_engagement_uplift: float
    early_redemption_uplift: float


class E9(_Strict):
    segments: list[str]
    rm_booking_lag_days: tuple[int, int]


class E10(_Strict):
    free_pushes_per_week: int = Field(ge=0)
    opt_out_per_extra_push: float = Field(ge=0, le=1)


class E11(_Strict):
    consolidation_uplift_per_held_away_share: float
    requires_consent: bool


class PlantedEffects(_Strict):
    E1_concern_product_fit: E1
    E2_concern_combinations: E2
    E3_sales_push_bias: E3
    E4_type_preference: E4
    E5_unstated_goals: E5
    E6_stage_dynamics: E6
    E7_maturity_timing: E7
    E8_anxiety_backfire: E8
    E9_rm_channel: E9
    E10_fatigue: E10
    E11_held_away: E11

    def ids(self) -> list[str]:
        """Short ids (E1 ... E11) in config order."""
        return [name.split("_", 1)[0] for name in type(self).model_fields]


class Spread(_Strict):
    median: float = Field(gt=0)
    p95: float = Field(gt=0)

    @model_validator(mode="after")
    def _order(self) -> Spread:
        if self.p95 < self.median:
            raise ValueError("p95 must be at least the median")
        return self


class Latency(_Strict):
    trigger_to_message_minutes: Spread
    reply_seconds: Spread


class World(_Strict):
    seed: int
    customers: CustomersCfg
    calendar: CalendarCfg
    shelf: ShelfCfg
    segment_mix: dict[str, float]
    segment_traits: dict[str, dict[str, tuple[float, float]]]  # trait -> segment -> [mean, sd]
    concern_means: dict[str, dict[str, float]]  # segment -> concern -> mean intensity
    planted_effects: PlantedEffects
    latency: Latency
    concern_noise_sd: float = Field(ge=0)
    concern_floor: Probability
    population: PopulationCfg
    measurement: dict[str, Measure]  # concern -> how its measurable input responds
    portfolio: PortfolioCfg
    market: MarketCfg

    @field_validator("segment_mix")
    @classmethod
    def _mix(cls, v: dict[str, float]) -> dict[str, float]:
        return _share(v, "segment_mix")

    @field_validator("segment_traits")
    @classmethod
    def _sd(cls, v: dict[str, dict[str, tuple[float, float]]]) -> dict[str, dict[str, tuple[float, float]]]:
        bad = [f"{t}.{s}" for t, by in v.items() for s, (_, sd) in by.items() if sd < 0]
        if bad:
            raise ValueError(f"negative sd in segment_traits: {bad}")
        return v


# ------------------------------------------------------------------ policies.yaml
class Suitability(_Strict):
    max_risk_above_profile: int = Field(ge=0)
    complex_requires_cka: bool


class Diversity(_Strict):
    max_per_l1_in_top3: int = Field(ge=1)


class TicketSize(_Strict):
    use_investable_cash: bool


class HouseView(_Strict):
    underweight_multiplier: float = Field(ge=0, le=1)


class StageGate(_Strict):
    show_products: bool | Literal["inside_plan"]
    action: str


class Pushes(_Strict):
    max_per_week: int = Field(ge=0)
    quiet_hours: tuple[str, str]
    materiality_threshold: dict[str, float]
    cooling_off_anxiety: float = Field(ge=0, le=1)

    @field_validator("quiet_hours")
    @classmethod
    def _hhmm(cls, v: tuple[str, str]) -> tuple[str, str]:
        for t in v:
            if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", t):
                raise ValueError(f"quiet_hours must be HH:MM, got {t!r}")
        return v


class Logging(_Strict):
    exploration_epsilon: float = Field(gt=0, lt=1)
    global_holdout: float = Field(gt=0, lt=1)
    tracking_id: bool


class Policies(_Strict):
    suitability: Suitability
    concentration_limit: float = Field(gt=0, le=1)
    diversity: Diversity
    ticket_size: TicketSize
    house_view: HouseView
    stage_gate: dict[str, StageGate]
    pushes: Pushes
    logging: Logging
    windows_days: dict[str, int]


# ------------------------------------------------------------------ models.yaml
class TargetSpec(NamedTuple):
    """A target read from models.yaml. vs_baseline: the value is a lift in points over the named baseline."""

    op: Literal[">=", "<=", "=="]
    value: float
    vs_baseline: bool

    def met(self, measured: float) -> bool:
        if self.op == ">=":
            return measured >= self.value
        if self.op == "<=":
            return measured <= self.value
        return abs(measured - self.value) < _TOL


def parse_target(text: str) -> TargetSpec:
    """Read ">= 0.35", "<= 15", "== 0" or "+2 pts or better". Every target states its direction."""
    m = re.fullmatch(r"\s*(>=|<=|==)\s*([+-]?\d+(?:\.\d+)?)\s*", text)
    if m:
        return TargetSpec(m.group(1), float(m.group(2)), False)  # type: ignore[arg-type]
    m = re.fullmatch(r"\s*\+(\d+(?:\.\d+)?)\s*pts?(?:\s+or better)?\s*", text)
    if m:
        return TargetSpec(">=", float(m.group(1)) / 100, True)
    raise ValueError(f"cannot read target {text!r}")


def _targets(v: dict[str, str]) -> dict[str, str]:
    for text in v.values():
        parse_target(text)
    return v


Targets = Annotated[dict[str, str], AfterValidator(_targets)]  # checked at load time


class WhoCfg(_Strict):
    model: str
    k: int = Field(ge=2)
    features: list[str]
    window_days: int = Field(gt=0)
    targets: Targets
    sim_only: Targets


class MattersCfg(_Strict):
    model: str
    labels: str
    text_features: str
    targets: Targets


class InterestCfg(_Strict):
    model: str
    k_neighbours: int = Field(ge=1)
    later: str
    baselines: list[str]
    holdout_share: float = Field(gt=0, lt=1)
    targets: Targets


class ProductCfg(_Strict):
    preference_model: str
    targets: Targets


class WhenCfg(_Strict):
    model: str
    init: str
    label_free_checks: list[str]
    sim_only: list[str]


class ActionCfg(_Strict):
    wording: str
    push_decision: str
    checks: list[str]
    targets: Targets


class Models(_Strict):
    who: WhoCfg
    matters: MattersCfg
    interest: InterestCfg
    product: ProductCfg
    when: WhenCfg
    action: ActionCfg


# ------------------------------------------------------------------ genai.yaml
class LanguageModel(_Strict):
    enabled: bool
    model: str
    cache_dir: str


# ------------------------------------------------------------------ all together
class Config(_Strict):
    taxonomy: Taxonomy
    products: Products
    world: World
    policies: Policies
    models: Models
    genai: LanguageModel

    @model_validator(mode="after")
    def _cross_file(self) -> Config:
        """Every id one file uses must be defined where it belongs. Collects all problems at once."""
        tx, pr, w, po = self.taxonomy, self.products, self.world, self.policies
        concerns, goals, segments = set(tx.concern_ids), set(tx.goal_ids), set(tx.segment_ids)
        stages, l2 = set(tx.stage_ids), {x.id for x in pr.l2}
        errors: list[str] = []

        def unknown(where: str, used: set[str] | list[str], known: set[str]) -> None:
            missing = sorted(set(used) - known)
            if missing:
                errors.append(f"{where}: unknown {missing}")

        def exactly(where: str, used: set[str] | list[str], known: set[str]) -> None:
            if set(used) != known:
                errors.append(f"{where}: expected {sorted(known)}, got {sorted(set(used))}")

        for x in pr.l2:
            unknown(f"products.l2.{x.id}.expert", x.expert, concerns)
        exactly("world.segment_mix", w.segment_mix, segments)
        for trait, by in w.segment_traits.items():
            exactly(f"world.segment_traits.{trait}", by, segments)
        exactly("world.concern_means", w.concern_means, segments)
        for seg, by in w.concern_means.items():
            unknown(f"world.concern_means.{seg}", by, concerns)
            if any(not 0 <= v <= 1 for v in by.values()):
                errors.append(f"world.concern_means.{seg}: intensities must be in [0, 1]")

        pe = w.planted_effects
        for a, b, prod, lift in pe.E2_concern_combinations.links:
            unknown("E2 link", {a, b}, concerns)
            unknown("E2 link", {prod}, l2)
            if not 0 <= lift <= 1:
                errors.append(f"E2 link {a}+{b}->{prod}: lift must be in [0, 1]")
        unknown("E3 pushed", pe.E3_sales_push_bias.pushed, l2)
        for prod, p in pe.E3_sales_push_bias.pushed.items():
            unknown(f"E3 {prod}.push_from", p.push_from, concerns)
        unknown("E5 signals", pe.E5_unstated_goals.signals, goals)
        tr = pe.E6_stage_dynamics.transitions
        exactly("E6 transitions", tr, stages)
        for s, row in tr.items():
            exactly(f"E6 transitions.{s}", row, stages)
            if abs(sum(row.values()) - 1) > _TOL or min(row.values(), default=0) < 0:
                errors.append(f"E6 transitions.{s}: row must be non-negative and sum to 1")
        unknown("E9 segments", pe.E9_rm_channel.segments, segments)
        lo, hi = pe.E9_rm_channel.rm_booking_lag_days
        if not 0 <= lo <= hi:
            errors.append("E9 rm_booking_lag_days must be [min, max] with 0 <= min <= max")

        tiers = set(w.customers.tiers)
        structured = {x.id for x in pr.l2 if x.type == "structured"}
        unknown("world.shelf.note_l2_mix", w.shelf.note_l2_mix, structured)
        unknown("world.shelf.tenor_months", w.shelf.tenor_months, l2)
        pop = w.population
        for name in ("age", "dependants", "cka_passed", "new_dependant"):
            exactly(f"world.population.{name}", getattr(pop, name), segments)
        exactly("world.population.has_rm", pop.has_rm, tiers)
        exactly("world.population.aum_sgd", pop.aum_sgd, tiers)
        unknown("world.measurement", w.measurement, concerns)
        exactly("world.portfolio.l1_mix", w.portfolio.l1_mix, segments)
        for seg, mix in w.portfolio.l1_mix.items():
            unknown(f"world.portfolio.l1_mix.{seg}", mix, {x.id for x in pr.l1})
        held_l1 = {x.l1 for x in pr.l2 if x.type != "service"}
        exactly("world.market.monthly_return", w.market.monthly_return, held_l1)
        unknown("world.market.income_yield", w.market.income_yield, l2)
        exactly("policies.stage_gate", po.stage_gate, stages)
        exactly("policies.pushes.materiality_threshold", po.pushes.materiality_threshold, segments)
        missing = sorted(set(tx.trigger_types) - set(po.windows_days))
        if missing:
            errors.append(f"policies.windows_days: no window for trigger types {missing}")
        if any(v <= 0 for v in po.windows_days.values()):
            errors.append("policies.windows_days: windows must be positive")
        if errors:
            raise ValueError("config files disagree:\n  " + "\n  ".join(errors))
        return self


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@lru_cache(maxsize=8)
def _load(root: str) -> Config:
    base = Path(root)
    return Config(**{name: _read_yaml(base / f"{name}.yaml") for name in CONFIG_FILES})


def load_config(path: Path | None = None) -> Config:
    """Load and check every config file. Cached per folder: configs are read-only during a run."""
    return _load(str((path or config_dir()).resolve()))


def with_overrides(cfg: Config, overrides: dict[str, object]) -> Config:
    """A re-validated copy with dotted keys replaced, e.g. {"world.customers.n": 600} for a small test world."""
    data = cfg.model_dump()
    for key, value in overrides.items():
        node = data
        *path, last = key.split(".")
        for part in path:
            node = node[part]
        if last not in node:
            raise KeyError(f"no config key {key!r}")
        node[last] = value
    return Config.model_validate(data)
