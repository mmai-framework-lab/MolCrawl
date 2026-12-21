"""The two judgements the rna per-cell table makes, pinned.

Where the best rate sat among the ones its cell tried, and whether an arm that
is short of its budget stopped because it collapsed or is still going. Both are
read off one run tree, so a wrong rule would show up as a quiet change in a
table rather than as a failure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.rna_batch_sweep_arms import lr_slug, scaled_rate  # noqa: E402
from scripts.rna_batch_sweep_cells import (  # noqa: E402
    ARCH,
    HIGHEST,
    INTERIOR,
    LOWEST,
    ONLY,
    build,
    grace_steps,
    position,
    summarise_arm,
)


def write_run(root: Path, name: str, points: list[tuple[int, float]]) -> Path:
    """A run directory holding one checkpoint whose state carries ``points``."""
    run = root / name
    ckpt = run / f"checkpoint-{points[-1][0]}"
    ckpt.mkdir(parents=True)
    (ckpt / "trainer_state.json").write_text(json.dumps({
        "global_step": points[-1][0],
        "log_history": [{"step": s, "eval_loss_mask": v} for s, v in points],
    }))
    return run


@pytest.mark.parametrize("best, tried, expected", [
    (0.7, [0.5, 0.7, 1.0], INTERIOR),
    (0.5, [0.5, 0.7, 1.0], LOWEST),
    (1.0, [0.5, 0.7, 1.0], HIGHEST),
    # Two rates have no inside: the winner is one end or the other, and a cell
    # of two can never report INTERIOR.
    (1.0, [0.7, 1.0], HIGHEST),
    (0.7, [0.7, 1.0], LOWEST),
    (1.0, [1.0], ONLY),
])
def test_position_names_which_end(best, tried, expected):
    assert position(best, tried) == expected


def test_arm_that_reached_its_budget(tmp_path):
    run = write_run(tmp_path, "rna-small-b4096-lr3p79e4",
                    [(25200, 2.9), (50400, 2.75), (75600, 2.70)])
    got = summarise_arm(run, budget=75600)
    assert got["status"] == "reached"
    assert got["min_value"] == 2.70
    assert got["min_step"] == 75600


def test_arm_that_returned_to_the_baseline_is_collapsed(tmp_path):
    # Short of budget, well past the grace window, and the last evaluation is at
    # the detector's threshold or above: this is what the five stopped arms of
    # the grid look like.
    run = write_run(tmp_path, "rna-small-b2048-lr3p76e4",
                    [(72576, 2.73), (75936, 2.77), (77280, 9.39)])
    got = summarise_arm(run, budget=151200, grace=grace_steps(2048))
    assert got["status"] == "collapsed"
    # The reached value is the minimum from before the collapse, not the end.
    assert got["min_value"] == 2.73


def test_arm_short_of_budget_and_still_improving_is_running(tmp_path):
    # 8.44 is above the grid's worst healthy arm and still below the threshold.
    # Slow is not collapsed, and calling it collapsed would drop a live arm.
    run = write_run(tmp_path, "rna-xl-b4096-lr3p16e5",
                    [(21000, 8.52), (42672, 8.44)])
    got = summarise_arm(run, budget=75600)
    assert got["status"] == "running"


def test_absent_run_is_reported_not_dropped(tmp_path):
    assert summarise_arm(tmp_path / "never-submitted", budget=75600) == {"status": "missing"}


def test_half_written_newest_checkpoint_falls_back_one(tmp_path):
    run = write_run(tmp_path, "rna-medium-b4096-lr3p79e4", [(37800, 2.8), (75600, 2.64)])
    broken = run / "checkpoint-75700"
    broken.mkdir()
    (broken / "trainer_state.json").write_text("{not json")
    got = summarise_arm(run, budget=75600)
    assert got["status"] == "reached"
    assert got["min_value"] == 2.64


def test_value_at_budget_is_separate_from_the_minimum(tmp_path):
    # Item 1.5 of the judgment of 2026-12-16 asks for both. A schedule that decays
    # can leave the budget step above the best point, and reporting one as the other
    # would hide exactly that.
    run = write_run(tmp_path, "rna-large-b4096-lr4p3e4",
                    [(25200, 2.70), (50400, 2.63), (75600, 2.66)])
    got = summarise_arm(run, budget=75600)
    assert got["min_value"] == 2.63
    assert got["value_at_budget"] == 2.66
    assert round(got["last_minus_min"], 6) == 0.03


def test_value_at_budget_is_empty_before_the_arm_gets_there(tmp_path):
    run = write_run(tmp_path, "rna-large-b4096-lr4p3e4", [(25200, 2.70), (42000, 2.66)])
    got = summarise_arm(run, budget=75600)
    assert got["value_at_budget"] is None


def arm_dir(size: str, batch: int, multiplier: float) -> str:
    """The directory name the grid gives one arm, derived the way the table does."""
    return f"rna-{size}-b{batch}-lr{lr_slug(scaled_rate(ARCH, size, batch, multiplier))}"


def cell_row(rows: list[dict], size: str, batch: int) -> dict:
    return next(r for r in rows if r["size"] == size and r["batch"] == batch)


def test_position_is_empty_when_no_arm_reached_the_budget():
    # Judgment of 2026-12-18: the position is a statement about arms that
    # finished. With none, there is nothing to say and nothing is said.
    assert position(1.0, []) == ""


def test_a_running_arm_is_kept_out_of_the_winner_and_the_position(tmp_path):
    # medium b4096 is swept at 0.7, 1 and 1.4. Give it two arms at the budget and
    # one still going, and make the running one the lowest value in the cell: the
    # cell must still report the best of the two that finished, and must call that
    # best the largest multiplier *tried*, not an interior one.
    size, batch = "medium", 4096
    write_run(tmp_path, arm_dir(size, batch, 0.7), [(37800, 2.74), (75600, 2.70)])
    write_run(tmp_path, arm_dir(size, batch, 1.0), [(37800, 2.69), (75600, 2.65)])
    write_run(tmp_path, arm_dir(size, batch, 1.4), [(18900, 2.63), (37800, 2.60)])

    row = cell_row(build(tmp_path)[0], size, batch)
    assert row["multipliers_tried"] == "0.7,1"
    assert row["multipliers_running"] == "1.4"
    assert row["best_multiplier"] == "1"
    assert row["best_value"] == "2.650000"
    assert row["best_position"] == HIGHEST
    assert (row["arms_reached"], row["arms_running"]) == (2, 1)
    assert row["cell_complete"] == "no"


def test_a_cell_with_nothing_at_the_budget_reports_no_winner(tmp_path):
    # This is the xl row while its arms run. An empty winner is the honest
    # answer; a provisional one reads as a result.
    size, batch = "xl", 4096
    for multiplier, value in ((0.7, 3.20), (1.0, 3.13), (1.4, 3.18)):
        write_run(tmp_path, arm_dir(size, batch, multiplier), [(23520, 3.4), (47040, value)])

    row = cell_row(build(tmp_path)[0], size, batch)
    assert row["multipliers_tried"] == ""
    assert row["rates_tried"] == ""
    assert row["multipliers_running"] == "0.7,1,1.4"
    assert row["best_multiplier"] == ""
    assert row["best_position"] == ""
    assert row["arms_running"] == 3


def test_a_collapsed_arm_is_counted_but_not_called_tried(tmp_path):
    # A collapsed arm reached no budget, so it is in neither list; the count
    # column is what keeps it visible.
    size, batch, budget = "small", 4096, 75600
    write_run(tmp_path, arm_dir(size, batch, 0.7), [(37800, 2.75), (75600, 2.71)])
    write_run(tmp_path, arm_dir(size, batch, 1.0), [(37800, 2.72), (75600, 2.70)])
    write_run(tmp_path, arm_dir(size, batch, 1.4), [(18900, 2.80), (20160, 9.40)])

    row = cell_row(build(tmp_path)[0], size, batch)
    assert row["multipliers_tried"] == "0.7,1"
    assert row["multipliers_running"] == ""
    assert row["arms_collapsed"] == 1
    assert row["best_position"] == HIGHEST
    # Nothing can move any more, so the cell is settled even with a stopped arm.
    assert row["cell_complete"] == "yes"
    assert budget == int(row["budget_steps"])


def test_the_grace_window_is_the_detectors_window_in_steps():
    # The detector counts blocks, so one window is a different step count per
    # batch. These two ends are what the grid actually runs under.
    assert grace_steps(4096) == 3250
    assert grace_steps(256) == 52000


def test_an_arm_at_the_baseline_on_its_first_day_is_not_collapsed(tmp_path):
    # rna-large-b4096-lr4p3e4 read 9.3724 at step 672 on the day it started.
    # That is the no-context baseline reached from above, not a return to it:
    # the detector itself cannot fire for another 2,578 steps, and a table that
    # retires the arm here would report a collapse the run never had.
    run = write_run(tmp_path, "rna-large-b4096-lr4p3e4", [(336, 9.41), (672, 9.3724)])
    got = summarise_arm(run, budget=75600, grace=grace_steps(4096))
    assert got["status"] == "running"


def test_a_newly_started_arm_is_listed_as_running_in_its_cell(tmp_path):
    # The whole cell, not just the arm: before the grace window was applied the
    # added large b4096 arm fell out of multipliers_running and the cell read as
    # though nothing had been added to it.
    size, batch = "large", 4096
    for multiplier, points in ((0.7, [(37800, 2.70), (75600, 2.66)]),
                               (1.0, [(37800, 2.68), (75600, 2.64)]),
                               (1.4, [(37800, 2.67), (75600, 2.637)]),
                               (2.0, [(336, 9.41), (672, 9.3724)])):
        write_run(tmp_path, arm_dir(size, batch, multiplier), points)

    row = cell_row(build(tmp_path)[0], size, batch)
    assert row["multipliers_running"] == "2"
    assert row["arms_collapsed"] == 0
    assert row["multipliers_tried"] == "0.7,1,1.4"
    assert row["best_multiplier"] == "1.4"


def test_an_arm_that_descended_and_one_that_never_did_are_told_apart(tmp_path):
    # Item 2 of the judgment of 2026-12-21. Both of these end as collapsed, and
    # the word alone would put them in one group. The one that reached 2.74
    # learnt and came back up; the one that never got under 9.3710 did not.
    descended = write_run(tmp_path, "descended",
                          [(28224, 2.742512), (31584, 9.954176)])
    # The three points are the real arm's: its whole series ran 9.3724 to
    # 10.1548, never once under 9.3710.
    never = write_run(tmp_path, "never",
                      [(672, 9.372392), (3360, 9.373344), (4704, 10.154808)])

    got_descended = summarise_arm(descended, budget=151200, grace=grace_steps(2048))
    got_never = summarise_arm(never, budget=75600, grace=grace_steps(4096))

    assert got_descended["status"] == got_never["status"] == "collapsed"
    assert got_descended["ever_below_baseline"] is True
    assert got_never["ever_below_baseline"] is False


def test_the_baseline_test_is_the_minimum_not_the_last_value(tmp_path):
    # The arm is at 10.15 when it stops, well above the baseline. What decides
    # the column is that it was under it earlier: the question is whether the
    # arm ever learnt, not where it ended.
    run = write_run(tmp_path, "came-back-up", [(1000, 2.70), (2000, 10.15)])
    assert summarise_arm(run, budget=75600, grace=0)["ever_below_baseline"] is True


def test_the_cell_table_carries_the_baseline_column_for_every_arm(tmp_path):
    # The column is written for running and reached arms too, so a reader does
    # not have to guess what an empty cell means.
    size, batch = "large", 2048
    for multiplier, points in ((0.7, [(75600, 2.70), (151200, 2.66)]),
                               (1.0, [(75600, 2.68), (151200, 2.65)]),
                               (1.4, [(75600, 2.66), (151200, 2.634331)]),
                               (2.0, [(28224, 2.742512), (31584, 9.954176)])):
        write_run(tmp_path, arm_dir(size, batch, multiplier), points)

    arms = [r for r in build(tmp_path)[1]
            if r["size"] == size and r["batch"] == batch]
    assert {r["multiplier"]: r["ever_below_baseline"] for r in arms} == {
        "0.7": "yes", "1": "yes", "1.4": "yes", "2": "yes"}
