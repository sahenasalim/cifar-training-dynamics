"""Print a sweep's results as a markdown table of mean ± std over seeds.

Example:
    python scripts/summarize.py runs/lr_wd

Rows are sorted by validation accuracy, never by test accuracy: choosing the best
setting is a decision, and decisions are made on validation data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trainkit.results import DEFAULT_METRICS, aggregate, collect, sort_table, to_markdown  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Summarize a sweep.")
    parser.add_argument("sweep_dir", help="a sweep's output folder, e.g. runs/lr_wd")
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    parser.add_argument("--sort-by", default="best_val/acc", help="sort by this metric (highest first)")
    args = parser.parse_args(argv)

    rows = collect(args.sweep_dir)
    if not rows:
        print(f"no finished runs in {args.sweep_dir}")
        return 1
    table = sort_table(aggregate(rows, args.metrics), args.sort_by)
    print(to_markdown(table, args.metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
