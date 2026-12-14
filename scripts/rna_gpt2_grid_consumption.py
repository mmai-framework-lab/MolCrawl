#!/usr/bin/env python
"""How far into its budget each arm of the rna GPT-2 batch-size grid can be read.

Item 1 of the judgment of 2026-12-14: the GPT-2 grid is read at the largest
consumed fraction at which all 20 arms have a value, not at the budget. One arm
is not going to be taken any further, so the comparison lands where that arm
stops; the fraction is what every other arm must be cut back to.

Consumed fraction is the arm's furthest recorded step over its budget
(309,657,600 blocks / its global batch). It is read from the ``logging_*.csv``
files that nanoGPT appends, not from the checkpoints: a step that was evaluated
and logged is readable whether or not a checkpoint for it survived the
retention pass, and for the arm that stopped, the checkpoints end well behind
the log.

Those CSVs are per segment and they overlap, because a segment that resumed
from a checkpoint behind the previous segment's last step re-covers the ground
between the two. Where a step carries more than one value, the later segment's
is kept: that is the trajectory the run actually followed.

    python scripts/rna_gpt2_grid_consumption.py \\
        --runs <tree> \\
        --out report/rt1-rna-gpt2-grid-consumption-DATE.tsv

Read-only: it opens run logs and optionally writes one TSV.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.rna_batch_sweep_arms import (  # noqa: E402
    BATCHES,
    SIZES,
    lr_slug,
    multipliers_for,
    scaled_rate,
    steps_for,
)
from scripts.report_tsv import stamp, write_tsv  # noqa: E402

ARCH = "gpt2"
METRIC = "val_loss"

COLUMNS = [
    "arch", "size", "batch", "lr", "run", "budget_steps",
    "furthest_step", "consumed_fraction", "log_files", "logged_points",
    "min_value", "min_step", "value_at_furthest", "metric",
]


def merged_series(run: Path) -> tuple[dict[int, float], int]:
    """step -> val_loss over every segment log, later segments winning."""
    merged: dict[int, float] = {}
    logs = sorted(run.glob("logging_*.csv"))
    for path in logs:
        with path.open() as handle:
            for row in csv.DictReader(handle, skipinitialspace=True):
                try:
                    merged[int(row["iter"])] = float(row[METRIC])
                except (KeyError, TypeError, ValueError):
                    continue
    return merged, len(logs)


def build(runs: Path) -> list[dict]:
    rows = []
    for size in SIZES:
        for batch in BATCHES:
            budget = steps_for(batch)
            for multiplier in multipliers_for(ARCH, size, batch):
                lr = scaled_rate(ARCH, size, batch, multiplier)
                name = f"rna-{ARCH}-{size}-b{batch}-lr{lr_slug(lr)}"
                merged, nlogs = merged_series(runs / name)
                row = {
                    "arch": ARCH, "size": size, "batch": batch, "lr": f"{lr:.6g}",
                    "run": name, "budget_steps": budget, "log_files": nlogs,
                    "logged_points": len(merged), "metric": METRIC,
                }
                if merged:
                    furthest = max(merged)
                    best_step = min(merged, key=lambda s: merged[s])
                    row.update({
                        "furthest_step": furthest,
                        "consumed_fraction": f"{furthest / budget:.4f}",
                        "min_value": f"{merged[best_step]:.6f}",
                        "min_step": best_step,
                        "value_at_furthest": f"{merged[furthest]:.6f}",
                    })
                else:
                    row.update({"furthest_step": "", "consumed_fraction": "",
                                "min_value": "", "min_step": "",
                                "value_at_furthest": ""})
                rows.append(row)
    return rows


def report(rows: list[dict]) -> None:
    print(f"{'run':34s} {'budget':>9s} {'furthest':>9s} {'consumed':>9s} "
          f"{'min':>9s} {'at step':>9s}")
    for r in rows:
        print(f"{r['run']:34s} {r['budget_steps']:9d} {str(r['furthest_step']):>9s} "
              f"{r['consumed_fraction'] or '-':>9s} {r['min_value'] or '-':>9s} "
              f"{str(r['min_step']):>9s}")
    have = [r for r in rows if r["consumed_fraction"]]
    print()
    if len(have) != len(rows):
        print(f"{len(rows) - len(have)} arm(s) have no logged point; "
              f"the grid cannot be read until they do")
        return
    binding = min(have, key=lambda r: float(r["consumed_fraction"]))
    print(f"all {len(rows)} arms can be read at "
          f"{float(binding['consumed_fraction']) * 100:.2f} % of budget, "
          f"set by {binding['run']} "
          f"({binding['furthest_step']} of {binding['budget_steps']})")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, type=Path,
                   help="the tree holding one directory per GPT-2 arm")
    p.add_argument("--out", type=Path, help="TSV to write")
    args = p.parse_args()
    if not args.runs.is_dir():
        raise SystemExit(f"no such run tree: {args.runs}")
    rows = build(args.runs)
    report(rows)
    if args.out:
        write_tsv(args.out, COLUMNS, rows, {
            "model": "rna gpt2 batch-size grid",
            "source": f"{args.runs}/<arm>/logging_*.csv",
            "generated": stamp("scripts/rna_gpt2_grid_consumption.py"),
        })
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
