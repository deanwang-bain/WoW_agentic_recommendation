"""Models, features, rules and decisions must never see simulator ground truth.

Only `simulator/` may write truth and only `evaluation/truth_check.py` may read it.
This test scans imports so a leak fails CI rather than silently inflating model scores.
"""

import ast
import pathlib

ROOT = pathlib.Path(__file__).parents[1] / "src" / "wow_hp"
ALLOWED_PACKAGES = {"simulator"}
ALLOWED_FILES = {ROOT / "evaluation" / "truth_check.py", ROOT / "export" / "dashboard.py", ROOT / "cli.py"}


def _imports(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text())
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            found.append(node.module or "")
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
    return found


def test_no_truth_or_simulator_imports_outside_allowed_modules() -> None:
    offenders = []
    for py in ROOT.rglob("*.py"):
        rel = py.relative_to(ROOT)
        if rel.parts[0] in ALLOWED_PACKAGES or py in ALLOWED_FILES:
            continue
        for name in _imports(py):
            if "truth" in name or "simulator" in name:
                offenders.append(f"{rel}: {name}")
    assert not offenders, "Truth leak:\n" + "\n".join(offenders)
