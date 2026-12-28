"""Run every configuration of a sweep, one after another.

Examples:
    python scripts/sweep.py configs/sweeps/lr_wd.yaml --dry-run
    python scripts/sweep.py configs/sweeps/lr_wd.yaml --out-dir runs -- data.num_workers=4
    python scripts/sweep.py configs/sweeps/lr_wd.yaml --shard 0/2    # this machine: half the runs
    python scripts/sweep.py configs/sweeps/lr_wd.yaml --shard 1/2    # another machine: the other half

Finished runs are skipped, and an interrupted run resumes from its checkpoint, so
after a disconnect you rerun the same command. A failed run is reported and the
sweep moves on to the next one.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trainkit.sweep import expand, load_sweep, shard  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a sweep of training runs.")
    parser.add_argument("sweep", help="sweep YAML file")
    parser.add_argument("--out-dir", default="runs", help="where run folders are written")
    parser.add_argument("--shard", default="0/1", help="i/n: run only the i-th of n slices of the sweep")
    parser.add_argument("--dry-run", action="store_true", help="list the runs without training")
    parser.add_argument("extra", nargs="*", help="overrides for every run, after --, e.g. data.root=/data")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sweep = load_sweep(args.sweep)
    index, count = (int(x) for x in args.shard.split("/"))
    runs = shard(expand(sweep), index, count)
    todo = [r for r in runs if not r.is_finished(args.out_dir)]
    done = len(runs) - len(todo)
    print(f"sweep {sweep['name']}: {len(runs)} runs in shard {args.shard}, {done} already done")

    if args.dry_run:
        for run in runs:
            status = "done" if run.is_finished(args.out_dir) else "todo"
            print(f"  [{status}] {run.full_name} seed={run.seed}")
        return 0

    failed = []
    for i, run in enumerate(todo, 1):
        cmd = [sys.executable, str(ROOT / "train.py")]
        for config in sweep.get("configs", []):
            cmd += ["--config", config]
        cmd += [*run.overrides, *args.extra]  # the extra overrides win over the sweep's own
        cmd += [f"name={run.full_name}", f"seed={run.seed}", f"out_dir={args.out_dir}"]
        print(f"\n[{i}/{len(todo)}] {run.full_name} seed={run.seed}", flush=True)
        start = time.time()
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            failed.append(run)
            print(f"  FAILED: {run.full_name} seed={run.seed}")
        else:
            print(f"  done in {(time.time() - start) / 60:.1f} min")

    print(f"\nfinished {len(todo) - len(failed)}/{len(todo)} runs")
    for run in failed:
        print(f"  failed: {run.full_name} seed={run.seed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
