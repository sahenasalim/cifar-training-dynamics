"""Collect the results of a sweep into a table of mean ± standard deviation over seeds."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

DEFAULT_METRICS = ("best_val/acc", "test/acc", "test/ece")


def collect(sweep_dir: str | Path) -> list[dict]:
    """One row per finished run: its summary.json plus the setting it belongs to ("run")."""
    rows = []
    for path in sorted(Path(sweep_dir).glob("*/seed*/summary.json")):
        row = json.loads(path.read_text())
        row["run"] = path.parent.parent.name
        rows.append(row)
    return rows


def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    # Sample standard deviation (n - 1), the usual choice for a handful of seeds.
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def aggregate(rows: list[dict], metrics=DEFAULT_METRICS) -> list[dict]:
    """Group runs by setting and average each metric over the seeds that didn't diverge."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["run"]].append(row)
    table = []
    for run, group in groups.items():
        ok = [r for r in group if not r.get("diverged")]
        entry = {"run": run, "seeds": len(group), "diverged": len(group) - len(ok)}
        for metric in metrics:
            values = [r[metric] for r in ok if metric in r]
            entry[metric] = _mean_std(values) if values else None
        table.append(entry)
    return table


def sort_table(table: list[dict], by: str, descending: bool = True) -> list[dict]:
    """Sort by a metric's mean; settings without a value (all seeds diverged) go last."""
    with_value = [e for e in table if e.get(by) is not None]
    without = [e for e in table if e.get(by) is None]
    return sorted(with_value, key=lambda e: e[by][0], reverse=descending) + without


def to_markdown(table: list[dict], metrics=DEFAULT_METRICS, percent=("acc",)) -> str:
    """A markdown table; accuracy-like metrics are shown in percent."""

    def cell(metric: str, value) -> str:
        if value is None:
            return "—"
        mean, std = value
        scale = 100 if any(metric.endswith(p) for p in percent) else 1
        digits = 2 if scale == 100 else 4
        return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"

    header = ["run", "seeds", "diverged", *metrics]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for e in table:
        values = [e["run"], str(e["seeds"]), str(e["diverged"])] + [cell(m, e[m]) for m in metrics]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)
