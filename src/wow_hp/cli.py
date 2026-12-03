"""Command-line entry point: `uv run wow <command>`. Filled in milestone by milestone (docs/build-plan.md)."""

import typer

app = typer.Typer(no_args_is_help=True, help="WoW hyper-personalization model (illustrative, synthetic data).")


def _not_yet(milestone: str) -> None:
    typer.echo(f"Not built yet: see docs/build-plan.md {milestone}.")
    raise typer.Exit(code=1)


@app.command("make-world")
def make_world() -> None:
    """Simulate customers, shelf, holdings, take-up, events and decisions (M1–M2)."""
    _not_yet("M1–M2")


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
