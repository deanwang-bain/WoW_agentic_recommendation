"""Command-line entry point: `uv run wow <command>`. Filled in milestone by milestone (docs/build-plan.md)."""

import typer

app = typer.Typer(no_args_is_help=True, help="WoW hyper-personalization model (illustrative, synthetic data).")


def _not_yet(milestone: str) -> None:
    typer.echo(f"Not built yet: see docs/build-plan.md {milestone}.")
    raise typer.Exit(code=1)


@app.command("validate-configs")
def validate_configs() -> None:
    """Load every file in configs/, check them against each other, and list the table contracts."""
    from wow_hp.config import DISCLAIMER, load_config
    from wow_hp.contracts import schemas

    try:
        cfg = load_config()
    except ValueError as err:  # pydantic's ValidationError is a ValueError
        typer.echo(f"Config check failed:\n{err}", err=True)
        raise typer.Exit(code=1) from err
    tx, pr = cfg.taxonomy, cfg.products
    typer.echo(f"Configs OK. {DISCLAIMER}")
    typer.echo(f"  taxonomy: {len(tx.goals)} goals, {len(tx.concerns)} concerns, {len(tx.segments)} segments, "
               f"{len(tx.stages)} stages, {len(tx.events)} events")
    typer.echo(f"  products: {len(pr.l1)} L1, {len(pr.l2)} L2, {len(pr.l3)} L3")
    typer.echo(f"  world: {cfg.world.customers.n:,} customers, seed {cfg.world.seed}, "
               f"planted effects {', '.join(cfg.world.planted_effects.ids())}")
    typer.echo(f"  observable tables: {', '.join(schemas(cfg))}")


@app.command("make-world")
def make_world(
    customers: int = typer.Option(0, help="Override world.yaml customers.n for a quick run (0 keeps the config)."),
) -> None:
    """Simulate customers, shelf and holdings (M1); take-up, events and decisions follow in M2."""
    from wow_hp.config import load_config, with_overrides
    from wow_hp.simulator.world import make_world as build

    cfg = load_config()
    if customers:
        cfg = with_overrides(cfg, {"world.customers.n": customers})
    build(cfg, log=typer.echo)


@app.command()
def train() -> None:
    """Fit the models for steps 1–6 (M3–M7)."""
    _not_yet("M3–M7")


@app.command()
def evaluate() -> None:
    """Run every data-science check and the planted vs recovered table."""
    _not_yet("M3–M9")


@app.command("export-dashboard")
def export_dashboard() -> None:
    """Write exports/dashboard_data.json and exports/dashboard.html (M8)."""
    _not_yet("M8")


@app.command("run-all")
def run_all() -> None:
    """make-world → train → evaluate → export-dashboard."""
    _not_yet("M1–M9")
