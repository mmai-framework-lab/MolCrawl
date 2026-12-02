"""The compounds submitter selects by size, and refuses a near miss of its dry-run flag.

A stage of the 2026-11-27b additions is not launched whole. On 2026-12-01 stage 2 was
medium's four surviving cells: medium batch 4096 had collapsed at stage 1, and large's
three cells were still running theirs. Selecting by stage and batch alone would have
started five arms the directive did not ask for, so the submitter gained ONLY_SIZES.

The dry-run guard is the one the molnl submitter carries, for the same reason: this
repository spells the flag two ways, and the silent one started twelve arms on
2026-11-27.
"""

from __future__ import annotations

import os
import subprocess

import pytest

# The source is the tree this file sits in, not git's common directory: a worktree has
# its own copy, and reading the common directory's would test main instead of this.
REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
SUBMITTER = os.path.join(REPO, "workflows", "submit-compounds-batch-sweep.sh")
BARE = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp")}

HEADER = "arch\tsize\tbatch\tlr\tlr_slug\tconfig\tstage"
ROWS = [
    ("bert", "medium", "256", "1.77e-04", "1p77e4", 2),
    ("bert", "medium", "512", "2.50e-04", "2p5e4", 2),
    ("bert", "medium", "4096", "9.92e-04", "9p92e4", 2),
    ("bert", "large", "256", "1.66e-05", "1p66e5", 2),
    ("bert", "medium", "256", "2.48e-04", "2p48e4", 3),
]


@pytest.fixture()
def inventory(tmp_path):
    """An inventory whose configs exist, so selection is what the run reports on."""
    lines = ["#! report-tsv 1", HEADER]
    for arch, size, batch, lr, slug, stage in ROWS:
        cfg = tmp_path / f"bert_{size}_b{batch}_lr{slug}.py"
        cfg.write_text("# placeholder\n")
        lines.append("\t".join([arch, size, batch, lr, slug, str(cfg), str(stage)]))
    path = tmp_path / "arms.tsv"
    path.write_text("\n".join(lines) + "\n")
    return path


def run(inventory, tmp_path, extra=None):
    env = dict(BARE)
    env.update(
        DRY="1",
        ARCH="bert",
        ARMS=str(inventory),
        LEARNING_SOURCE_DIR=str(tmp_path),
        MODEL_OUTPUT_ROOT=str(tmp_path),
        SUBMIT_RECORD=str(tmp_path / "record.tsv"),
    )
    env.update(extra or {})
    return subprocess.run(["bash", SUBMITTER], env=env, capture_output=True, text=True)


def arms_named(stdout):
    """The distinct arm names of the segments a dry run printed."""
    names = set()
    for line in stdout.splitlines():
        if line.startswith("would submit "):
            names.add(line.split()[2].rsplit("-s", 1)[0])
    return names


def test_size_and_stage_together_select_one_size(inventory, tmp_path):
    done = run(inventory, tmp_path, {"ONLY_SIZES": "medium", "ONLY_STAGES": "2"})
    assert done.returncode == 0, done.stdout + done.stderr
    assert arms_named(done.stdout) == {
        "mc-cmp-bert-medium-b256-lr1p77e4",
        "mc-cmp-bert-medium-b512-lr2p5e4",
        "mc-cmp-bert-medium-b4096-lr9p92e4",
    }


def test_size_batch_and_stage_together_leave_the_collapsed_cell_out(inventory, tmp_path):
    """The four arms of 2026-12-01: medium, stage 2, and not the batch that collapsed."""
    done = run(
        inventory,
        tmp_path,
        {"ONLY_SIZES": "medium", "ONLY_BATCHES": "256 512 1024 2048", "ONLY_STAGES": "2"},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert arms_named(done.stdout) == {
        "mc-cmp-bert-medium-b256-lr1p77e4",
        "mc-cmp-bert-medium-b512-lr2p5e4",
    }
    assert "large" not in done.stdout


def test_without_the_size_filter_the_other_size_comes_too(inventory, tmp_path):
    """Why the filter exists: stage and batch alone reach large as well."""
    done = run(inventory, tmp_path, {"ONLY_BATCHES": "256", "ONLY_STAGES": "2"})
    assert done.returncode == 0, done.stdout + done.stderr
    assert "mc-cmp-bert-large-b256-lr1p66e5" in done.stdout


def test_a_size_that_matches_nothing_refuses_rather_than_submitting_nothing(
    inventory, tmp_path
):
    done = run(inventory, tmp_path, {"ONLY_SIZES": "xl", "ONLY_STAGES": "2"})
    assert done.returncode == 1, done.stdout + done.stderr
    assert "at size xl" in done.stderr
    assert "would submit" not in done.stdout


@pytest.mark.parametrize("name", ["DRY_RUN", "DRYRUN", "DRY_RUN_ONLY"])
def test_a_near_miss_of_the_dry_run_flag_stops_the_script(inventory, tmp_path, name):
    done = run(inventory, tmp_path, {name: "1"})
    assert done.returncode == 1, done.stdout + done.stderr
    assert name in done.stderr
    assert "DRY=1" in done.stderr
    assert "would submit" not in done.stdout


def test_the_dry_run_guard_does_not_fire_on_the_real_flag(inventory, tmp_path):
    done = run(inventory, tmp_path, {"ONLY_SIZES": "medium", "ONLY_STAGES": "2"})
    assert "reads only DRY" not in done.stderr


def test_a_shortened_limit_lands_on_the_first_segment_only(inventory, tmp_path):
    """Only the segment that has to start before a reservation carries the short limit.

    A segment asks for 96 hours, and the scheduler will not start a job that would
    still be running when a maintenance reservation begins. On 2026-12-01 four medium
    arms were held for two and a half days by a reservation of four hours. A first
    segment short enough to end before it runs now and is cut by its own limit; the
    chain continues from TIMEOUT, which is the only ending it continues from.
    """
    done = run(
        inventory,
        tmp_path,
        {"ONLY_SIZES": "medium", "ONLY_BATCHES": "256", "ONLY_STAGES": "2",
         "FIRST_SEGMENT_TIME": "56:00:00"},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("would submit ")]
    assert lines, done.stdout
    assert "--time=56:00:00" in lines[0], lines[0]
    assert all("--time=" not in ln for ln in lines[1:]), lines


def test_without_the_option_no_segment_carries_a_limit(inventory, tmp_path):
    done = run(inventory, tmp_path, {"ONLY_SIZES": "medium", "ONLY_STAGES": "2"})
    assert done.returncode == 0, done.stdout + done.stderr
    assert "--time=" not in done.stdout


@pytest.mark.parametrize("value", ["56h", "56:00", "two days", "-56:00:00"])
def test_a_limit_slurm_would_not_read_is_refused(inventory, tmp_path, value):
    """A malformed limit must stop the script, not reach sbatch as a rejected argument
    after some of the chain has already been queued."""
    done = run(
        inventory,
        tmp_path,
        {"ONLY_SIZES": "medium", "ONLY_STAGES": "2", "FIRST_SEGMENT_TIME": value},
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert "FIRST_SEGMENT_TIME" in done.stderr
    assert "would submit" not in done.stdout
