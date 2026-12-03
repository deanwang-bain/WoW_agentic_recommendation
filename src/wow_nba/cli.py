"""Command-line entry point: `uv run wow <command>`.

The CLI is the orchestrator: it may call the simulator and the truth check, while models, rules and
decisions only ever see contract tables.
"""

from __future__ import annotations

import time
from typing import Any

import typer

from wow_nba.config import load_config

app = typer.Typer(no_args_is_help=True, help="WoW NBA mock-up (illustrative, synthetic data).")


def _overrides(clients: int | None, weeks: int | None, forward_weeks: int | None = None) -> dict[str, Any]:
    world: dict[str, Any] = {}
    if clients:
        world["clients"] = {"n": clients}
    cal: dict[str, Any] = {}
    if weeks:
        cal["history_weeks"] = weeks
    if forward_weeks:
        cal["forward_weeks"] = forward_weeks
    if cal:
        world["calendar"] = cal
    return {"world": world} if world else {}


def _run_overrides_path():  # noqa: ANN202
    from wow_nba.contracts import data_dir

    return data_dir() / "run_overrides.json"


def _cfg():  # noqa: ANN202
    """Config with the size overrides used by the last `make-world`, so later steps match it."""
    import json

    p = _run_overrides_path()
    return load_config(overrides=json.loads(p.read_text()) if p.exists() else None)


def _clock(t0: float) -> str:
    return f"{time.time() - t0:,.0f}s"


@app.command("make-world")
def make_world(
    clients: int = typer.Option(None, help="Override clients.n (default from world.yaml)."),
    weeks: int = typer.Option(None, help="Override calendar.history_weeks."),
    forward_weeks: int = typer.Option(None, help="Override calendar.forward_weeks."),
) -> None:
    """Simulate history under the logging policy, measure outcomes, write M1/M2 reports."""
    import json

    from wow_nba.evaluation import truth_check
    from wow_nba.evaluation.data import measure
    from wow_nba.simulator.run import make_world as _make

    ov = _overrides(clients, weeks, forward_weeks)
    cfg = load_config(overrides=ov)
    _run_overrides_path().parent.mkdir(parents=True, exist_ok=True)
    _run_overrides_path().write_text(json.dumps(ov))
    t0 = time.time()
    typer.echo(f"Simulating {cfg.world.clients.n:,} clients x {cfg.world.calendar.history_weeks} weeks...")
    _, counts = _make(cfg, progress=lambda d: typer.echo(f"  day {d} ({_clock(t0)})"))
    typer.echo("Rows written: " + ", ".join(f"{k}={v:,}" for k, v in counts.items()))
    out = measure(cfg, "history")
    typer.echo(f"Outcomes measured for {len(out):,} decisions ({_clock(t0)}).")
    typer.echo(truth_check.m1_report(cfg))
    typer.echo(truth_check.m2_report(cfg))


@app.command()
def train() -> None:
    """Fit all models and write the truth-check report (M3-M5)."""
    from wow_nba.evaluation import truth_check
    from wow_nba.models.train import train_all

    cfg = _cfg()
    t0 = time.time()
    summary = train_all(cfg, log=typer.echo)
    typer.echo(f"Models trained ({_clock(t0)}): {', '.join(summary)}")
    typer.echo(truth_check.model_report(cfg))


@app.command()
def simulate(
    policy: str = typer.Option("P2_uplift_rules", help="Policy name from policies.yaml."),
    weeks: int = typer.Option(None, help="Forward weeks (default calendar.forward_weeks)."),
    ablate: str = typer.Option("", help="Comma-separated quality rules to switch off (P2 ablation)."),
) -> None:
    """Forward-simulate a policy from the end of history (M7)."""
    from wow_nba.evaluation.data import measure
    from wow_nba.simulator.run import forward

    cfg = _cfg()
    t0 = time.time()
    run = forward(cfg, policy, weeks, ablate=set(filter(None, ablate.split(","))),
                  progress=lambda d: typer.echo(f"  day {d} ({_clock(t0)})"))
    out = measure(cfg, run)
    typer.echo(f"{policy}: {len(out):,} decisions in {run} ({_clock(t0)}).")


@app.command()
def evaluate() -> None:
    """Hit ladder, holdout lift, off-policy evaluation and policy comparison (M7)."""
    from wow_nba.evaluation import truth_check
    from wow_nba.evaluation.compare import results_report, runs

    cfg = _cfg()
    rs = runs(cfg)
    typer.echo(results_report(cfg, truth_check.forward_truth(cfg, rs) if rs else ""))


@app.command("export-artifact")
def export_artifact() -> None:
    """Write exports/artifact_data.json (M8)."""
    from wow_nba.export.artifact import export

    cfg = _cfg()
    typer.echo(export(cfg))


@app.command("run-all")
def run_all(
    clients: int = typer.Option(None, help="Override clients.n."),
    weeks: int = typer.Option(None, help="Override calendar.history_weeks."),
) -> None:
    """make-world, train, simulate every policy, evaluate, export (end to end)."""
    make_world(clients=clients, weeks=weeks, forward_weeks=None)
    train()
    cfg = _cfg()
    for p in cfg.policies.policies_to_compare:
        simulate(policy=p, weeks=None, ablate="")
    simulate(policy="P2_uplift_rules", weeks=None, ablate="cooling_off,fatigue")
    evaluate()
    export_artifact()
