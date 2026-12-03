"""End to end on a tiny world: simulate, train, forward-simulate learned policies, evaluate, export.

Small enough to run in CI (about a minute). It checks plumbing and contracts, not model quality;
the truth check on the full world covers quality.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tests.conftest import small_overrides
from wow_nba import contracts
from wow_nba.config import DISCLAIMER, load_config


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, object]:
    root = tmp_path_factory.mktemp("pipeline")
    shutil.copytree(Path(__file__).parents[1] / "configs", root / "configs")
    mp = pytest.MonkeyPatch()
    mp.setenv("WOW_NBA_ROOT", str(root))
    from wow_nba.evaluation.data import measure
    from wow_nba.models.train import train_all
    from wow_nba.simulator.run import forward, make_world

    cfg = load_config(overrides=small_overrides(n=1500, weeks=12, forward=2))
    make_world(cfg)
    measure(cfg)
    train_all(cfg, log=lambda s: None)
    for p in ("P0_wow_today_proxy", "P2_uplift_rules", "P3_bandit"):
        measure(cfg, forward(cfg, p, 2))
    yield root, cfg
    mp.undo()


def test_forward_runs_validate_and_log_propensities(pipeline) -> None:  # noqa: ANN001
    _, cfg = pipeline
    for p, prefix in (("P2_uplift_rules", "F2"), ("P3_bandit", "F3")):
        d = contracts.read("decisions", contracts.forward_run(p))
        assert len(d) > 0 and d["rec_id"].str.startswith(prefix).all()
        # RM-discretion contacts (P10) are the RM's own choice: no policy, no logging propensity.
        rm = d["mode"] == "rm"
        assert (d.loc[rm, "policy"] == "rm_discretion").all() and d.loc[rm, "logging_propensity"].isna().all()
        d = d[~rm]
        assert len(d) > 0 and d["logging_propensity"].between(0, 1).all()
        assert (d["policy"] == p).all()
        assert set(d["segment_pred"].dropna()) <= {"AD", "VA", "BD", "PR"}
        conv = d[d["mode"] == "conversation"]
        if p == "P2_uplift_rules" and len(conv):  # P2 recommends from the Consider stage only
            assert conv["moment_pred"].isin(["Consider", "Act"]).all()


def test_results_and_export(pipeline) -> None:  # noqa: ANN001
    root, cfg = pipeline
    from wow_nba.evaluation.compare import results_report, runs
    from wow_nba.export.artifact import export

    assert set(runs(cfg)) >= {"P0_wow_today_proxy", "P2_uplift_rules", "P3_bandit"}
    text = Path(results_report(cfg)).read_text()
    assert DISCLAIMER in text and "Policy comparison" in text
    data = json.loads(Path(export(cfg)).read_text())
    assert data["disclaimer"] == DISCLAIMER
    assert len(data["moments"]) == 20
    assert {"P0", "P2"} >= set(data["moments"][0]["coverage"])
