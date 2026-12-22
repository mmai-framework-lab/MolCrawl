#!/usr/bin/env python
"""Per-cell and per-arm tables for the rna BERT batch-size grid.

Item 5 of the judgment of 2026-12-14. A cell is one (size, global batch) pair;
an arm is one run inside it, at one learning rate. The grid runs two or three
rates per cell and keeps the lowest value, so the winner alone does not say
whether the cell's optimum was bracketed: a cell whose best came from the
largest rate it tried may have its optimum above everything that was swept, and
one whose best came from the smallest may have it below. Only the rates that
were actually run can answer that, so the whole cell -- the arms the collapse
detector stopped included -- is the unit.

The rates are not read off the directory names. They are rederived here from
``rna_batch_sweep_arms``, which is where the grid's own rule lives (the adopted
2,560 rate, scaled by sqrt(batch / 2560), times the cell's multiplier), and the
run directory each arm should have is built from that. An arm whose directory is
absent is reported as missing rather than dropped, so a cell can never read as
complete because a name did not match.

Each arm is summarised from the ``log_history`` of the newest checkpoint's
``trainer_state.json``:

    reached value   the minimum of the ``eval_loss_mask`` series, and its step
    status          reached / collapsed / running / missing

``collapsed`` is decided mechanically: the arm is short of its budget, it is
past the detector's grace window, and its last recorded evaluation sits at or
above the detector's threshold (9.0, which is below the no-context baseline of
9.3710 that the collapsed arms return to). The grace window is part of the test
because an arm that has just started is at that baseline for an honest reason --
``rna-large-b4096-lr4p3e4`` read 9.3724 at step 672 on its first day -- and
calling that collapsed would retire an arm on its first evaluation.
``running`` is every other arm short of budget.

``collapsed`` does not say how the arm got there. Item 2 of the judgment of
2026-12-21 asks for two routes to be told apart, so the per-arm table carries
``ever_below_baseline``: whether the arm's minimum ever went under the
no-context baseline of 9.3710. Nine of the ten stopped arms descended to
2.678--2.767 and came back up; ``rna-large-b4096-lr4p3e4`` never went under it
at all. Reporting both as one word would read as if all ten had failed to learn.

Item 2 of the judgment of 2026-12-18 narrows what the cell columns may be read
from. An arm that is still running has not answered anything yet, so it is kept
out of ``multipliers_tried``, out of the winner, and out of the position: those
three describe the arms that reached their budget and nothing else. The arms
still running are not dropped -- they get a column of their own,
``multipliers_running`` -- and every arm, running or stopped, keeps its own row
in the per-arm table. A cell whose arms have all yet to reach the budget
therefore has an empty winner and an empty position rather than a provisional
one, which is the state the xl row is in while its arms run.

One limit of the source, worth knowing before the step numbers are used: BERT
writes no marker when the detector fires, and the evaluations between the last
checkpoint and the stop are only in the job's log. So a stopped arm's last step
here is the last one that reached a checkpoint, which is at or below the step
the run actually stopped at. The reached value is unaffected -- a collapsed
arm's minimum is far behind its stop.

    python scripts/rna_batch_sweep_cells.py \\
        --runs <tree>/rna/bert-output \\
        --cells-out report/rt1-rna-batch-sweep-cells-bert-DATE.tsv \\
        --arms-out  report/rt1-rna-batch-sweep-armtable-bert-DATE.tsv

Read-only: it opens run outputs and writes two TSVs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.rna_batch_sweep_arms import (  # noqa: E402
    BATCHES,
    DEGENERATE_THRESHOLD,
    GRACE_BLOCKS,
    NO_CONTEXT_BASELINE,
    SIZES,
    lr_slug,
    multipliers_for,
    scaled_rate,
    steps_for,
)
from scripts.report_tsv import stamp, write_tsv  # noqa: E402

ARCH = "bert"
METRIC = "eval_loss_mask"

#: Where the best rate sat among the ones its cell tried. Spelled out rather
#: than "edge", which does not say which end (2026-12-01).
INTERIOR = "interior"
LOWEST = "lowest_multiplier_tried"
HIGHEST = "highest_multiplier_tried"
ONLY = "only_multiplier_tried"

CELL_COLUMNS = [
    "arch", "size", "batch", "budget_steps", "arms_total",
    "multipliers_tried", "rates_tried", "multipliers_running",
    "best_multiplier", "best_lr", "best_value", "best_step", "best_arm_status",
    "best_position",
    "arms_reached", "arms_collapsed", "arms_running", "arms_missing",
    "cell_complete", "metric", "run_of_best",
]

ARM_COLUMNS = [
    "arch", "size", "batch", "multiplier", "lr", "run", "status",
    "budget_steps", "last_step", "consumed_fraction",
    "min_value", "min_step", "value_at_budget", "last_value", "last_minus_min",
    "ever_below_baseline", "eval_points", "metric",
]


def newest_trainer_state(run: Path) -> Path | None:
    """The ``trainer_state.json`` of the highest-numbered readable checkpoint.

    Walks down rather than taking the top one outright: a checkpoint can be
    half-written while the run is alive, and falling back one step is better
    than reporting the whole arm as missing.
    """
    steps = []
    for d in run.glob("checkpoint-*"):
        m = re.fullmatch(r"checkpoint-(\d+)", d.name)
        if m:
            steps.append((int(m.group(1)), d))
    for _step, d in sorted(steps, reverse=True):
        state = d / "trainer_state.json"
        if not state.is_file():
            continue
        try:
            json.loads(state.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        return state
    return None


def series(state: Path) -> list[tuple[int, float]]:
    """(step, eval_loss_mask) in the order the run recorded them."""
    history = json.loads(state.read_text()).get("log_history", [])
    return [(h["step"], h[METRIC]) for h in history if METRIC in h]


def grace_steps(batch: int) -> int:
    """How far an arm runs before the collapse detector is allowed to fire.

    The detector counts blocks, not steps, so the same window is a different
    number of steps on every batch: 52,000 steps at 256 and 3,250 at 4,096.
    """
    return GRACE_BLOCKS // batch


def summarise_arm(run: Path, budget: int, grace: int = 0) -> dict:
    if not run.is_dir():
        return {"status": "missing"}
    state = newest_trainer_state(run)
    if state is None:
        return {"status": "missing"}
    points = series(state)
    if not points:
        return {"status": "missing"}
    last_step, last_value = points[-1]
    min_step, min_value = min(points, key=lambda p: p[1])[0], min(p[1] for p in points)
    # Item 1.5 of the judgment of 2026-12-16 asks for the value at the budget
    # separately from the minimum, because a schedule that decays to zero can leave
    # the end above the best point and the two then say different things. Empty for
    # an arm that has not got there: there is no value to put, and carrying the last
    # one under this name would read as if it had.
    at_budget = next((v for s, v in points if s == budget), None)
    if last_step >= budget:
        status = "reached"
    elif last_step >= grace and last_value >= DEGENERATE_THRESHOLD:
        status = "collapsed"
    else:
        status = "running"
    return {
        "status": status, "last_step": last_step, "last_value": last_value,
        "min_step": min_step, "min_value": min_value, "value_at_budget": at_budget,
        "last_minus_min": last_value - min_value, "eval_points": len(points),
        # Item 2 of the judgment of 2026-12-21: an arm that went under the
        # no-context baseline and came back up, and an arm that never went under
        # it, reach the detector by different routes and are not to be reported
        # under one word. The test is on the minimum over the whole series, so a
        # single evaluation below the baseline is enough to say it learnt
        # something; it says nothing about how much.
        "ever_below_baseline": min_value < NO_CONTEXT_BASELINE,
        "source": state,
    }


def position(best_multiplier: float, tried: list[float]) -> str:
    """Where the winner sat among the multipliers that reached the budget.

    ``tried`` holds the reached multipliers only (judgment of 2026-12-18), so a
    multiplier that is configured but still running cannot make a cell read as
    bracketed before it has answered.
    """
    if not tried:
        return ""
    if len(tried) == 1:
        return ONLY
    if best_multiplier == min(tried):
        return LOWEST
    if best_multiplier == max(tried):
        return HIGHEST
    return INTERIOR


def build(runs: Path):
    cell_rows, arm_rows = [], []
    for size in SIZES:
        for batch in BATCHES:
            budget = steps_for(batch)
            configured = multipliers_for(ARCH, size, batch)
            counts = {"reached": 0, "collapsed": 0, "running": 0, "missing": 0}
            scored, reached, running = [], [], []
            for multiplier in configured:
                lr = scaled_rate(ARCH, size, batch, multiplier)
                name = f"rna-{size}-b{batch}-lr{lr_slug(lr)}"
                got = summarise_arm(runs / name, budget, grace_steps(batch))
                counts[got["status"]] += 1
                arm_rows.append({
                    "arch": ARCH, "size": size, "batch": batch,
                    "multiplier": f"{multiplier:g}", "lr": f"{lr:.6g}",
                    "run": name, "status": got["status"], "budget_steps": budget,
                    "last_step": got.get("last_step", ""),
                    "consumed_fraction": (f"{got['last_step'] / budget:.4f}"
                                          if "last_step" in got else ""),
                    "min_value": (f"{got['min_value']:.6f}" if "min_value" in got else ""),
                    "min_step": got.get("min_step", ""),
                    "value_at_budget": (f"{got['value_at_budget']:.6f}"
                                        if got.get("value_at_budget") is not None else ""),
                    "last_value": (f"{got['last_value']:.6f}" if "last_value" in got else ""),
                    "last_minus_min": (f"{got['last_minus_min']:+.6f}"
                                       if "last_minus_min" in got else ""),
                    "ever_below_baseline": ("yes" if got["ever_below_baseline"] else "no"
                                            ) if "ever_below_baseline" in got else "",
                    "eval_points": got.get("eval_points", ""),
                    "metric": METRIC,
                })
                # The winner is taken from the arms that reached the budget, so
                # that it is always one of ``multipliers_tried`` and the position
                # below is computed over the same set (judgment of 2026-12-18).
                if got["status"] == "reached":
                    reached.append((multiplier, lr))
                    scored.append((got["min_value"], multiplier, lr, got, name))
                elif got["status"] == "running":
                    running.append(multiplier)
            best = min(scored) if scored else None
            reached_multipliers = [m for m, _lr in reached]
            cell_rows.append({
                "arch": ARCH, "size": size, "batch": batch, "budget_steps": budget,
                "arms_total": len(configured),
                # Reached arms only: a multiplier that is still running has not
                # said anything about its cell yet (judgment of 2026-12-18).
                "multipliers_tried": ",".join(f"{m:g}" for m in reached_multipliers),
                "rates_tried": ",".join(f"{lr:.6g}" for _m, lr in reached),
                "multipliers_running": ",".join(f"{m:g}" for m in running),
                "best_multiplier": f"{best[1]:g}" if best else "",
                "best_lr": f"{best[2]:.6g}" if best else "",
                "best_value": f"{best[0]:.6f}" if best else "",
                "best_step": best[3]["min_step"] if best else "",
                "best_arm_status": best[3]["status"] if best else "",
                "best_position": position(best[1], reached_multipliers) if best else "",
                "arms_reached": counts["reached"],
                "arms_collapsed": counts["collapsed"],
                "arms_running": counts["running"],
                "arms_missing": counts["missing"],
                # A cell is settled only when no arm in it can still move. One
                # running arm can take the best away from the current winner and
                # with it the answer about where the optimum sits.
                "cell_complete": "yes" if counts["running"] + counts["missing"] == 0 else "no",
                "metric": METRIC,
                "run_of_best": best[4] if best else "",
            })
    return cell_rows, arm_rows


def report(cell_rows: list[dict]) -> None:
    print(f"{'size':8s} {'batch':>6s} {'reached':>14s} {'running':>11s} {'best':>5s} "
          f"{'value':>9s} {'step':>9s} {'position':>26s} {'collapsed':>9s} {'settled':>7s}")
    for r in cell_rows:
        print(f"{r['size']:8s} {r['batch']:6d} {r['multipliers_tried']:>14s} "
              f"{r['multipliers_running']:>11s} "
              f"{r['best_multiplier']:>5s} {r['best_value']:>9s} {str(r['best_step']):>9s} "
              f"{r['best_position']:>26s} {r['arms_collapsed']:9d} {r['cell_complete']:>7s}")
    settled = [r for r in cell_rows if r["cell_complete"] == "yes"]
    unanswered = [r for r in cell_rows if not r["multipliers_tried"]]
    moving = [r for r in cell_rows if r["multipliers_running"]]
    print()
    print(f"cells: {len(cell_rows)}, settled {len(settled)}, "
          f"still moving {len(cell_rows) - len(settled)}")
    print(f"  with an arm still running (no new arm until it reaches the budget): "
          f"{len(moving)}")
    print(f"  with no arm at the budget yet (winner and position left empty): "
          f"{len(unanswered)}")
    for where, label in ((HIGHEST, "best at the largest rate the cell tried"),
                         (LOWEST, "best at the smallest rate the cell tried"),
                         (INTERIOR, "best inside the rates the cell tried")):
        hit = [f"{r['size']} b{r['batch']}" for r in settled if r["best_position"] == where]
        print(f"  {label}: {len(hit)}" + (f"  ({', '.join(hit)})" if hit else ""))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, type=Path,
                   help="the BERT output tree holding one directory per arm")
    p.add_argument("--cells-out", type=Path, help="per-cell TSV to write")
    p.add_argument("--arms-out", type=Path, help="per-arm TSV to write")
    args = p.parse_args()

    if not args.runs.is_dir():
        raise SystemExit(f"no such run tree: {args.runs}")

    cell_rows, arm_rows = build(args.runs)
    report(cell_rows)

    provenance = {
        "model": "rna bert batch-size grid",
        "source": f"{args.runs}/<arm>/checkpoint-<newest>/trainer_state.json",
        "generated": stamp("scripts/rna_batch_sweep_cells.py"),
    }
    if args.cells_out:
        write_tsv(args.cells_out, CELL_COLUMNS, cell_rows, provenance)
        print(f"\nwrote {args.cells_out}")
    if args.arms_out:
        write_tsv(args.arms_out, ARM_COLUMNS, arm_rows, provenance)
        print(f"wrote {args.arms_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
