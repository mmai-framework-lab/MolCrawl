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

from scripts.rna_batch_sweep_cells import (  # noqa: E402
    HIGHEST,
    INTERIOR,
    LOWEST,
    ONLY,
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
    # Short of budget and the last evaluation is at the detector's threshold or
    # above: this is what the five stopped arms of the grid look like.
    run = write_run(tmp_path, "rna-small-b2048-lr3p76e4",
                    [(72576, 2.73), (75936, 2.77), (77280, 9.39)])
    got = summarise_arm(run, budget=151200)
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
