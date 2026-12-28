import json
import math

import pytest

from trainkit.results import aggregate, collect, sort_table, to_markdown


def write_run(root, run, seed, **summary):
    path = root / run / f"seed{seed}"
    path.mkdir(parents=True)
    (path / "summary.json").write_text(json.dumps(summary))


@pytest.fixture
def sweep_dir(tmp_path):
    write_run(tmp_path, "lr=0.1", 0, **{"best_val/acc": 0.90, "test/acc": 0.89, "test/ece": 0.03})
    write_run(tmp_path, "lr=0.1", 1, **{"best_val/acc": 0.92, "test/acc": 0.91, "test/ece": 0.05})
    write_run(tmp_path, "lr=1.0", 0, **{"best_val/acc": 0.95, "test/acc": 0.94, "test/ece": 0.02})
    write_run(tmp_path, "lr=1.0", 1, diverged=True)
    write_run(tmp_path, "lr=9.0", 0, diverged=True)
    return tmp_path


def test_collect_finds_every_finished_run(sweep_dir):
    rows = collect(sweep_dir)
    assert len(rows) == 5
    assert {r["run"] for r in rows} == {"lr=0.1", "lr=1.0", "lr=9.0"}


def test_mean_and_sample_std_over_seeds(sweep_dir):
    table = {e["run"]: e for e in aggregate(collect(sweep_dir))}
    mean, std = table["lr=0.1"]["best_val/acc"]
    assert mean == pytest.approx(0.91)
    assert std == pytest.approx(math.sqrt(((0.90 - 0.91) ** 2 + (0.92 - 0.91) ** 2) / 1))


def test_diverged_seeds_are_counted_and_left_out(sweep_dir):
    table = {e["run"]: e for e in aggregate(collect(sweep_dir))}
    assert table["lr=1.0"]["diverged"] == 1
    assert table["lr=1.0"]["best_val/acc"] == (pytest.approx(0.95), 0.0)
    assert table["lr=9.0"]["best_val/acc"] is None  # every seed diverged


def test_sorted_by_validation_with_all_diverged_last(sweep_dir):
    table = sort_table(aggregate(collect(sweep_dir)), "best_val/acc")
    assert [e["run"] for e in table] == ["lr=1.0", "lr=0.1", "lr=9.0"]


def test_markdown_shows_percent_for_accuracy(sweep_dir):
    md = to_markdown(sort_table(aggregate(collect(sweep_dir)), "best_val/acc"))
    assert md.splitlines()[0] == "| run | seeds | diverged | best_val/acc | test/acc | test/ece |"
    assert "91.00 ± 1.41" in md  # accuracy in percent
    assert "0.0400 ± 0.0141" in md  # ECE as a fraction
    assert "| lr=9.0 | 1 | 1 | — | — | — |" in md
