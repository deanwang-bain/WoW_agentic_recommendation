"""Command-line entry point: `uv run wow <command>`.

Commands are filled in milestone by milestone (docs/build-plan.md).
"""

import typer

app = typer.Typer(no_args_is_help=True, help="WoW NBA mock-up (illustrative, synthetic data).")


def _not_yet(milestone: str) -> None:
    typer.echo(f"Not built yet: see docs/build-plan.md {milestone}.")
    raise typer.Exit(code=1)


@app.command("make-world")
def make_world() -> None:
    """Simulate history under the logging policy (M1-M2)."""
    _not_yet("M1-M2")


@app.command()
def train() -> None:
    """Fit all models and write the truth-check report (M3-M5)."""
    _not_yet("M3-M5")


@app.command()
def simulate(policy: str = "P2_uplift_rules", weeks: int = 12) -> None:
    """Forward-simulate a policy (M7)."""
    _not_yet("M7")


@app.command()
def evaluate() -> None:
    """Hit ladder, holdout lift and off-policy evaluation (M7)."""
    _not_yet("M7")


@app.command("export-artifact")
def export_artifact() -> None:
    """Write exports/artifact_data.json (M8)."""
    _not_yet("M8")
