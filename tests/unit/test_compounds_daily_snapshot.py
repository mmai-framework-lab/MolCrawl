"""What the daily snapshot must not get wrong.

Three claims are easy to make by accident. That a cell is settled when one of its
arms is still running. That the winning rate sat at the edge of what was swept, when
a collapsed arm above it was quietly dropped from the comparison. And that an arm is
close to being stopped because it has been above the threshold several times, when
the detector counts a run of points and not a total.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.compounds_daily_snapshot import (  # noqa: E402
    cell_verdict,
    trailing_above,
)


def arm(size, batch, lr, multiplier):
    return {
        "arch": "bert",
        "size": size,
        "batch": str(batch),
        "lr": lr,
        "lr_multiplier": str(multiplier),
        "degenerate_threshold": "2.4733",
    }


def summary(size, batch, lr, best, ended="budget"):
    return {
        "arch": "bert",
        "size": size,
        "batch": str(batch),
        "lr": lr,
        "best_value": f"{best:.6f}",
        "ended": ended,
    }


def verdicts(arms, rows):
    by_key = {(r["size"], r["batch"], r["lr"]): r for r in rows}
    return {(v["size"], v["batch"]): v for v in cell_verdict(arms, by_key)}


def test_the_outermost_multiplier_winning_calls_for_another_rate():
    arms = [arm("xl", 1024, "1.99e-05", 0.7),
            arm("xl", 1024, "2.85e-05", 1.0),
            arm("xl", 1024, "3.98e-05", 1.4)]
    rows = [summary("xl", 1024, "1.99e-05", 0.0780),
            summary("xl", 1024, "2.85e-05", 0.0741),
            summary("xl", 1024, "3.98e-05", 0.0732)]
    got = verdicts(arms, rows)[("xl", 1024)]
    assert got["verdict"] == "calls for another rate"
    assert got["best_lr"] == "3.98e-05"
    assert got["next_multiplier"] == 1.96


def test_a_best_inside_the_swept_range_closes_the_cell():
    arms = [arm("xl", 512, "1.41e-05", 0.7),
            arm("xl", 512, "2.01e-05", 1.0),
            arm("xl", 512, "2.82e-05", 1.4)]
    rows = [summary("xl", 512, "1.41e-05", 0.0765),
            summary("xl", 512, "2.01e-05", 0.0738),
            summary("xl", 512, "2.82e-05", 0.0744)]
    got = verdicts(arms, rows)[("xl", 512)]
    assert got["verdict"] == "closed"
    assert got["next_multiplier"] is None


def test_one_arm_still_running_leaves_the_cell_unjudged():
    """The rule needs every arm's reached value, so a cell with one running arm is
    not settled -- even when the arms that finished already name a winner."""
    arms = [arm("medium", 256, "1.77e-04", 2.0), arm("medium", 256, "2.48e-04", 2.8)]
    rows = [summary("medium", 256, "1.77e-04", 0.066056),
            summary("medium", 256, "2.48e-04", 0.076460, ended="running")]
    got = verdicts(arms, rows)[("medium", 256)]
    assert got["verdict"] == "still running"
    assert got["next_multiplier"] is None


def test_a_collapsed_arm_above_the_winner_still_bounds_the_cell():
    """A collapsed arm is dropped from the comparison but not from the sweep: the
    winner below it did not sit at the edge of what was tried, so nothing is called
    for."""
    arms = [arm("medium", 512, "2.50e-04", 2.0), arm("medium", 512, "3.51e-04", 2.8)]
    rows = [summary("medium", 512, "2.50e-04", 0.066188),
            summary("medium", 512, "3.51e-04", 0.077918, ended="collapse-stop")]
    got = verdicts(arms, rows)[("medium", 512)]
    assert got["verdict"] == "closed"
    assert got["best_lr"] == "2.50e-04"


def test_an_arm_the_inventory_names_but_nobody_ran_is_not_counted():
    """Additions are launched a stage at a time, so an inventory holds arms with no
    output. One of those is neither a reason to call the cell open nor a rate to
    award the win to."""
    arms = [arm("xl", 256, "1.42e-05", 1.0), arm("xl", 256, "1.99e-05", 1.4)]
    rows = [summary("xl", 256, "1.42e-05", 0.074965),
            summary("xl", 256, "1.99e-05", 0.074605)]
    # The never-started arm is absent from `arms_with_output`, as the caller builds it.
    got = verdicts(arms, rows)[("xl", 256)]
    assert got["verdict"] == "calls for another rate"
    assert got["arms"] == 2


def test_every_arm_collapsing_is_said_so_rather_than_picking_a_winner():
    arms = [arm("small", 4096, "6.32e-04", 1.4)]
    rows = [summary("small", 4096, "6.32e-04", 0.073915, ended="collapse-stop")]
    got = verdicts(arms, rows)[("small", 4096)]
    assert got["verdict"] == "every arm collapsed"
    assert got["best_lr"] == ""


def test_the_detector_counts_a_run_of_points_not_a_total():
    """Two excursions that came back are not four points from being stopped."""
    points = [(1, 0.08), (2, 3.0), (3, 0.09), (4, 3.1), (5, 0.10)]
    assert trailing_above(points, 2.4733) == 0


def test_a_climbing_tail_is_counted_from_the_end():
    points = [(1, 0.08), (2, 0.09), (3, 2.48), (4, 2.59), (5, 2.61)]
    assert trailing_above(points, 2.4733) == 3


def test_a_point_exactly_on_the_threshold_is_not_above_it():
    points = [(1, 2.4733), (2, 2.4733)]
    assert trailing_above(points, 2.4733) == 0
