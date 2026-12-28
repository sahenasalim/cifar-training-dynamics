import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from trainkit.sweep import expand, load_sweep, run_name, shard

ROOT = Path(__file__).resolve().parent.parent


def sweep(**kwargs) -> dict:
    return {"name": "s", "grid": {"optim.lr": [0.1, 0.01], "optim.weight_decay": [0.0, 5e-4]}, **kwargs}


def test_grid_is_the_cartesian_product_for_every_seed():
    runs = expand(sweep(seeds=[0, 1, 2]))
    assert len(runs) == 2 * 2 * 3
    assert len({(r.name, r.seed) for r in runs}) == len(runs)


def test_runs_are_ordered_seed_by_seed():
    runs = expand(sweep(seeds=[0, 1]))
    assert [r.seed for r in runs] == [0, 0, 0, 0, 1, 1, 1, 1]


def test_list_of_grids_is_combined():
    runs = expand(
        {
            "name": "s",
            "grid": [
                {"optim.name": ["adamw"], "optim.weight_decay": [0.05, 0.5]},
                {"optim.name": ["adam_l2"], "optim.weight_decay": [5e-4]},
            ],
        }
    )
    assert [r.settings for r in runs] == [
        {"optim.name": "adamw", "optim.weight_decay": 0.05},
        {"optim.name": "adamw", "optim.weight_decay": 0.5},
        {"optim.name": "adam_l2", "optim.weight_decay": 5e-4},
    ]


def test_fixed_overrides_come_before_grid_values():
    run = expand(sweep(fixed={"train.epochs": 30}))[0]
    assert run.overrides == ("train.epochs=30", "optim.lr=0.1", "optim.weight_decay=0.0")


def test_run_names_are_readable():
    assert run_name({"optim.lr": 0.001, "data.augment": "strong"}) == "lr=0.001,augment=strong"
    assert run_name({}) == "default"


def test_clashing_run_names_are_refused():
    with pytest.raises(ValueError):
        # Two grids that both produce a run named "lr=0.1" would write to the same folder.
        expand({"name": "s", "grid": [{"optim.lr": [0.1]}, {"schedule.lr": [0.1]}]})


def test_shards_split_the_sweep_without_overlap():
    runs = expand(sweep(seeds=[0, 1, 2]))
    parts = [shard(runs, i, 3) for i in range(3)]
    assert sorted(sum(parts, []), key=runs.index) == runs
    assert sum(len(p) for p in parts) == len(runs)


def test_invalid_shard_raises():
    with pytest.raises(ValueError):
        shard([], 2, 2)


def test_unknown_sweep_keys_are_refused(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"name": "s", "grid": {}, "seed": [0]}))  # "seed" instead of "seeds"
    with pytest.raises(KeyError):
        load_sweep(path)


def test_sweep_script_runs_skips_and_resumes(tmp_path):
    cmd = [sys.executable, "scripts/sweep.py", "configs/sweeps/smoke.yaml", "--out-dir", str(tmp_path)]
    first = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert first.returncode == 0, first.stdout + first.stderr
    summaries = sorted(tmp_path.glob("smoke/*/seed*/summary.json"))
    assert len(summaries) == 4  # 2 learning rates x 2 seeds
    assert all("test/acc" in json.loads(p.read_text()) for p in summaries)

    second = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert "4 already done" in second.stdout  # nothing is trained twice
