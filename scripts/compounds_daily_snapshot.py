"""One day's state of the compounds batch-size grid, short enough to read at a glance.

The question this answers is not "how far has each arm got" -- the progress and curve
passes already answer that -- but "has anything finished, and does the 2026-12-01
rule now call for another rate". Arms of this grid run for days, and the moment a
cell settles is the moment a decision becomes possible; without something that looks
every day, that moment is noticed whenever somebody next happens to look.

    compounds_daily_snapshot.py --arms rt1-...tsv [more.tsv ...] \
        --runs <bert output dir> [--logs <dir> ...] [--arch bert]

It reports and never acts. Nothing here submits, cancels or deletes: an unattended
launcher would start GPU work nobody asked for, and a day when the reading is wrong
would start it anyway.

Read-only over the runs, and it writes no TSV: the tables are the curve and cell
passes' job, and a daily reader that also wrote them would leave a second set of
numbers to reconcile against theirs.
"""

from __future__ import annotations

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.compounds_batch_sweep_curves import (  # noqa: E402
    BERT_JUDGED,
    read_arms,
    rows_for_bert,
)

#: How many evaluation points in a row must sit above an arm's own degenerate
#: threshold before the collapse detector ends it. The arms carry the threshold
#: itself; this is the run of points the detector counts, and it is here so that a
#: snapshot can say how close a climbing arm is to being stopped.
COLLAPSE_RUN = 5

#: The multipliers this grid uses, smallest first. They step by about 1.4, but they
#: are the rounded numbers the directives and the configs are written with, not the
#: products of repeated multiplication: 1.4 is followed by 2.0, not by 1.96.
#: Multiplying gave 1.96 in the 2026-12-15 report while the arm inventory and the
#: three configs that were actually launched all said 2.00, so the number a person
#: read and the number a run used disagreed.
#: scripts/compounds_batch_sweep_added_arms.py holds the same ladder, as the two
#: directions it extends a cell in (0.5 / 0.35 / 0.25 down, 1.4 / 2.0 / 2.8 up).
MULTIPLIER_LADDER = (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0)


def next_multiplier(current, direction):
    """The ladder's neighbour of `current`, one step `direction` ("up" or "down").

    Returns None when `current` is already at that end of the ladder, or when it is
    not on the ladder at all; the caller then has nothing to call for.
    """
    try:
        i = MULTIPLIER_LADDER.index(round(float(current), 4))
    except ValueError:
        return None
    i = i + 1 if direction == "up" else i - 1
    if i < 0 or i >= len(MULTIPLIER_LADDER):
        return None
    return MULTIPLIER_LADDER[i]


def judged_series(curves, arm):
    """The judged metric's (step, value) points for one arm, in step order."""
    key = (arm["size"], str(int(arm["batch"])), arm["lr"])
    points = [
        (int(row["step"]), float(row["value"]))
        for row in curves
        if row["metric"] == BERT_JUDGED
        and (row["size"], str(row["batch"]), row["lr"]) == key
    ]
    return sorted(points)


def trailing_above(points, threshold):
    """How many of the arm's last evaluation points in a row are above ``threshold``.

    The detector counts a run, not a total, so a single excursion that came back does
    not bring an arm any closer to being stopped.
    """
    count = 0
    for _, value in reversed(points):
        if value <= threshold:
            break
        count += 1
    return count


def cell_verdict(arms_with_output, summary_by_key):
    """Per cell: settled or not, and whether the rule calls for another rate.

    The 2026-12-01 rule: if the outermost multiplier a cell tried is the one that
    came out best, the cell is swept from one side only and the next multiplier out
    is called for. If the best sits inside what was tried, the cell is closed.

    Only arms that produced output are counted. An inventory may name arms that were
    never started -- a directive's additions are launched a stage at a time -- and
    those are neither evidence that the cell is still open nor a reason to call the
    cell settled with a rate nobody ran.
    """
    cells = collections.defaultdict(list)
    for arm in arms_with_output:
        cells[(arm["size"], int(arm["batch"]))].append(arm)

    out = []
    for (size, batch), arms in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        rows = [summary_by_key[(size, str(batch), a["lr"])] for a in arms]
        running = [r for r in rows if r["ended"] == "running"]
        surviving = [
            (float(r["best_value"]), a)
            for r, a in zip(rows, arms)
            if r["ended"] != "collapse-stop"
        ]
        entry = {
            "size": size,
            "batch": batch,
            "arms": len(arms),
            "running": len(running),
            "verdict": "",
            "best_lr": "",
            "best_multiplier": None,
            "outermost": None,
            "next_multiplier": None,
            "direction": "",
        }
        if running:
            entry["verdict"] = "still running"
            out.append(entry)
            continue
        if not surviving:
            entry["verdict"] = "every arm collapsed"
            out.append(entry)
            continue
        best_value, best_arm = min(surviving, key=lambda pair: pair[0])
        multipliers = [float(a["lr_multiplier"]) for a in arms]
        best_multiplier = float(best_arm["lr_multiplier"])
        entry["best_lr"] = best_arm["lr"]
        entry["best_value"] = best_value
        entry["best_multiplier"] = best_multiplier
        entry["outermost"] = max(multipliers)
        # "Outermost" has two ends. The 2026-12-01 rule is written without a
        # direction -- if the outermost multiplier a cell tried is the best, go one
        # step further out -- and the arm generator extends a cell either way
        # (0.5 / 0.35 / 0.25 down, 1.4 / 2.0 / 2.8 up, chosen from lr_position).
        # Testing only the top end called small b512 closed on 2026-12-15, when its
        # best sat at the lowest rate it had tried and the rule calls for 0.35.
        if best_multiplier >= max(multipliers):
            direction = "up"
        elif best_multiplier <= min(multipliers):
            direction = "down"
        else:
            direction = ""
        entry["direction"] = direction
        nxt = next_multiplier(best_multiplier, direction) if direction else None
        if nxt is not None:
            entry["verdict"] = "calls for another rate"
            entry["next_multiplier"] = nxt
        elif direction:
            # The best is at an end of what was tried, but the ladder stops there.
            entry["verdict"] = "closed at the end of the ladder"
        else:
            entry["verdict"] = "closed"
        out.append(entry)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", required=True, nargs="+",
                    help="one or more derived arm inventories")
    ap.add_argument("--runs", required=True,
                    help="the directory holding the run output directories")
    ap.add_argument("--logs", nargs="+",
                    help="the run log trees; without them a collapse-stop cannot be "
                         "told from an arm still running")
    ap.add_argument("--arch", default="bert", choices=["bert"],
                    help="bert only: the GPT-2 arms of this grid finished in 2026-11")
    args = ap.parse_args(argv)

    arms = read_arms(args.arms, args.arch)
    curves, summary, missing = rows_for_bert(arms, args.runs, args.logs)
    by_key = {(r["size"], str(r["batch"]), r["lr"]): r for r in summary}
    with_output = [
        a for a in arms if (a["size"], str(int(a["batch"])), a["lr"]) in by_key
    ]

    state = collections.Counter(r["ended"] for r in summary)
    print(f"-- {len(arms)} {args.arch} arm(s) in the inventory --")
    print(f"   reached budget   {state['budget']}")
    print(f"   collapse-stopped {state['collapse-stop']}")
    print(f"   running          {state['running']}")
    print(f"   not started      {len(missing)}")

    # Which ones, not just how many. "not started 24" was read as a backlog of work
    # owed on 2026-12-15, when every one of the 24 was a stage 2 or stage 3 arm that
    # the 2026-12-01 rule had not called. The stage is what settles that question, so
    # it is printed; an arm from the original inventory carries no stage and is shown
    # as stage 1.
    if missing:
        print(f"\n-- the {len(missing)} arm(s) not started --")
        for a in sorted(missing, key=lambda a: (a["size"], int(a["batch"]),
                                                str(a.get("stage", "1")))):
            print(f"   {a['size']:<6} b{str(a['batch']):<5} {a['lr']:>9}  "
                  f"stage {a.get('stage', '1')}")

    live = [r for r in summary if r["ended"] == "running"]
    print(f"\n-- the {len(live)} arm(s) still running --")
    if not live:
        print("   (none)")
    for row in sorted(live, key=lambda r: (r["size"], int(r["batch"]))):
        arm = next(
            a for a in arms
            if (a["size"], str(int(a["batch"])), a["lr"])
            == (row["size"], str(row["batch"]), row["lr"])
        )
        reached, planned = int(row["steps_reached"]), int(row["steps_planned"])
        points = judged_series(curves, arm)
        threshold = float(arm["degenerate_threshold"])
        run = trailing_above(points, threshold)
        warn = "" if run == 0 else f"   ** {run}/{COLLAPSE_RUN} above {threshold}"
        print(f"   {row['size']:<6} b{row['batch']:<5} {row['lr']:>9}  "
              f"{reached:>7}/{planned:<7} {reached / planned * 100:5.1f}%  "
              f"best {float(row['best_value']):.6f} at {row['best_step']}{warn}")

    print("\n-- cells, and what the 2026-12-01 rule says about each --")
    verdicts = cell_verdict(with_output, by_key)
    calls = [v for v in verdicts if v["verdict"] == "calls for another rate"]
    for entry in verdicts:
        if entry["verdict"] == "still running":
            continue
        tail = ""
        if entry["next_multiplier"] is not None:
            end = "highest" if entry["direction"] == "up" else "lowest"
            tail = (f"  -> multiplier {entry['next_multiplier']:g} "
                    f"({entry['direction']}; best was "
                    f"{entry['best_multiplier']:g}, the {end} tried)")
        best = f" best {entry['best_lr']}" if entry["best_lr"] else ""
        print(f"   {entry['size']:<6} b{entry['batch']:<5} "
              f"{entry['verdict']:<29}{best}{tail}")
    unsettled = [v for v in verdicts if v["verdict"] == "still running"]
    if unsettled:
        names = ", ".join(f"{v['size']} b{v['batch']}" for v in unsettled)
        print(f"   still running, not judged: {names}")

    print(f"\n== {len(calls)} cell(s) call for another rate ==")
    for entry in calls:
        side = "above" if entry["direction"] == "up" else "below"
        print(f"   {entry['size']} b{entry['batch']}: "
              f"multiplier {entry['next_multiplier']:g} {side} {entry['best_lr']}")
    if not calls:
        print("   (none today)")
    print("\nThis reads and does not act. Launching is a person's decision.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
