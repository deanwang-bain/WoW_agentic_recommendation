"""Markdown report helpers. Every report carries the synthetic-data disclaimer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wow_nba.config import DISCLAIMER, repo_root


def reports_dir() -> Path:
    d = repo_root() / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def table(df: pd.DataFrame, floatfmt: str = "{:.3f}", index: bool = False) -> str:
    """Render a DataFrame as a GitHub markdown table without extra dependencies."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float | np.floating):
                cells.append("" if np.isnan(v) else f"{v:,.0f}" if abs(v) >= 1000 else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(name: str, title: str, sections: list[str]) -> Path:
    path = reports_dir() / name
    body = [f"# {title}", "", f"*{DISCLAIMER}*", ""] + [s.rstrip() + "\n" for s in sections]
    path.write_text("\n".join(body))
    return path


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def diff_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Difference in means and its normal-approximation 95% half-width."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(d), float(1.96 * se)
