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
    from wow_hp.contracts import outputs, schemas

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
    typer.echo(f"  model outputs: {', '.join(outputs(cfg))}")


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
    from wow_hp.config import load_config
    from wow_hp.models.train import train_steps_1_2
    from wow_hp.models.train_action import train_step_6
    from wow_hp.models.train_matching import train_step_3
    from wow_hp.models.train_product import train_step_4
    from wow_hp.models.train_stage import train_step_5

    cfg = load_config()
    train_steps_1_2(cfg, log=typer.echo)
    train_step_3(cfg, log=typer.echo)
    train_step_4(cfg, log=typer.echo)
    train_step_5(cfg, log=typer.echo)
    train_step_6(cfg, log=typer.echo)


@app.command()
def evaluate() -> None:
    """Run every data-science check; simulation-only checks too when the truth is on disk. Steps 1–6."""
    from wow_hp.config import load_config
    from wow_hp.contracts.truth import truth_path
    from wow_hp.evaluation.report_m3 import write_report
    from wow_hp.evaluation.report_m4 import write_report as write_report_m4
    from wow_hp.evaluation.report_m5 import write_report as write_report_m5
    from wow_hp.evaluation.report_m6 import write_report as write_report_m6
    from wow_hp.evaluation.report_m7 import write_report as write_report_m7
    from wow_hp.evaluation.run import (
        evaluate_step_3,
        evaluate_step_4,
        evaluate_step_5,
        evaluate_step_6,
        evaluate_steps_1_2,
        save_metrics,
    )
    from wow_hp.features import tables as T

    cfg = load_config()
    results, ctx = evaluate_steps_1_2(cfg, log=typer.echo, tables=T.load(cfg, [*T.STEP12, "takeup"]))
    results["interest"] = evaluate_step_3(cfg, ctx, log=typer.echo)
    results["product"] = evaluate_step_4(cfg, ctx, log=typer.echo)
    results["when"] = evaluate_step_5(cfg, ctx, log=typer.echo)
    results["action"] = evaluate_step_6(cfg, ctx, log=typer.echo)
    if truth_path("truth_customers").exists():
        from wow_hp.evaluation.truth_check import (
            check_action,
            check_interest,
            check_product,
            check_when,
            steps_1_2,
        )

        typer.echo("Simulation only: planted vs recovered, steps 1–6")
        results["sim_only"] = steps_1_2(cfg, ctx.tables, ctx.inputs, ctx.segments, ctx.goal_scores,
                                        ctx.concern_scores, ctx.segment_variants)
        results["sim_only"]["interest"] = check_interest(cfg, results["interest"], ctx.matching, ctx.held_out)
        results["sim_only"]["product"] = check_product(cfg, results["product"], ctx.preference, ctx.tables)
        results["sim_only"]["when"] = check_when(cfg, results["when"], ctx.stage)
        results["sim_only"]["action"] = check_action(cfg, results["action"], ctx.action)
    typer.echo(f"  metrics: {save_metrics(results)}")
    for write in (write_report, write_report_m4, write_report_m5, write_report_m6, write_report_m7):
        typer.echo(f"  report: {write(cfg, results)}")
    for step in ("who", "matters", "interest", "product", "when", "action"):
        for r in results[step]["targets"]:
            mark = "met" if r["met"] else "NOT MET"
            typer.echo(f"  {step}.{r['metric']}: {r['value']:.3f} (target {r['target']}) {mark}")


@app.command("export-dashboard")
def export_dashboard() -> None:
    """Write exports/dashboard_data.json and exports/dashboard.html (M8)."""
    _not_yet("M8")


@app.command("run-all")
def run_all() -> None:
    """make-world → train → evaluate → export-dashboard."""
    _not_yet("M1–M9")
