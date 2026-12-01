"""Reading the grid's arms and a directive's added arms out of two inventories.

The 2026-11-27b directive's arms are derived by their own script into their own file,
so any pass that has to cover both -- the per-arm list that the 2026-11-30 judgment §4
asks to carry every collapsed arm, for one -- reads two inventories. Two things must
hold: an arm named in both is counted once, and two inventories that disagree about an
arm are refused instead of one quietly winning.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.compounds_batch_sweep_curves import read_arms  # noqa: E402

HEADER = "arch\tsize\tbatch\tlr\tlr_multiplier\tsteps\n"


def inventory(tmp_path, name, rows, note="#! report-tsv 1\n"):
    path = tmp_path / name
    path.write_text(note + HEADER + "".join("\t".join(r) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def test_two_inventories_are_read_in_the_order_they_are_given(tmp_path):
    grid = inventory(tmp_path, "grid.tsv", [
        ("bert", "small", "256", "2.21e-04", "0.7", "450000"),
        ("gpt2", "small", "256", "1e-03", "1.0", "46800"),
    ])
    added = inventory(tmp_path, "added.tsv", [
        ("bert", "small", "256", "1.58e-04", "0.5", "450000"),
    ])
    rows = read_arms([grid, added], "bert")
    assert [r["lr"] for r in rows] == ["2.21e-04", "1.58e-04"]
    # the gpt2 row of the first file is filtered out, not carried through
    assert {r["arch"] for r in rows} == {"bert"}


def test_an_arm_named_in_both_is_counted_once(tmp_path):
    row = ("bert", "small", "256", "2.21e-04", "0.7", "450000")
    first = inventory(tmp_path, "a.tsv", [row])
    second = inventory(tmp_path, "b.tsv", [row])
    assert len(read_arms([first, second], "bert")) == 1


def test_two_inventories_that_disagree_about_an_arm_are_refused(tmp_path):
    first = inventory(tmp_path, "a.tsv", [
        ("bert", "small", "256", "2.21e-04", "0.7", "450000")])
    second = inventory(tmp_path, "b.tsv", [
        ("bert", "small", "256", "2.21e-04", "0.7", "225000")])
    with pytest.raises(SystemExit) as caught:
        read_arms([first, second], "bert")
    assert "steps" in str(caught.value)


def test_one_path_still_works_on_its_own(tmp_path):
    grid = inventory(tmp_path, "grid.tsv", [
        ("bert", "small", "256", "2.21e-04", "0.7", "450000")])
    assert len(read_arms(grid, "bert")) == 1
    assert len(read_arms([grid], "bert")) == 1


def test_an_inventory_without_the_architecture_is_refused(tmp_path):
    only_gpt2 = inventory(tmp_path, "g.tsv", [
        ("gpt2", "small", "256", "1e-03", "1.0", "46800")])
    with pytest.raises(SystemExit):
        read_arms([only_gpt2], "bert")


def arm(slug="1p58e4"):
    return {"arch": "bert", "size": "small", "batch": "256", "lr_slug": slug}


def write_log(directory, name, text):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(text, encoding="utf-8")


def test_a_collapse_stop_is_found_in_either_log_tree(tmp_path):
    # The added arms were launched from their own worktree, so their logs are not
    # beside the grid's. A collapse that happened in the second tree has to be seen.
    from scripts.compounds_batch_sweep_curves import collapse_stop

    grid, added = tmp_path / "grid", tmp_path / "added"
    write_log(grid, "mc-cmp-bert-small-b256-lr1p58e4-s1-1.out", "nothing here\n")
    write_log(added, "mc-cmp-bert-small-b256-lr1p58e4-s1-2.out",
              "WARNING: eval_loss_mask=2.5387 is above the degenerate threshold "
              "2.4733 (5/5)\n"
              "STOPPING: the run has collapsed into the degenerate solution.\n")

    found = collapse_stop([grid, added], arm())
    assert found is not None
    assert found["value"] == 2.5387
    assert found["threshold"] == 2.4733
    # the grid's tree alone cannot see it, which is the reading this change replaces
    assert collapse_stop(grid, arm()) is None
    assert collapse_stop([grid], arm()) is None


def test_arms_that_have_not_been_started_are_allowed_when_they_are_counted(tmp_path):
    """A directive's additions are launched a stage at a time.

    An inventory of them therefore names arms with no output at all, and a pass over
    it would otherwise report failure every time. The count is stated rather than
    waived: an arm that ran and left nothing readable is a different thing from one
    that has not run, and only the number tells them apart here.
    """
    import subprocess

    # out_dir as well: reading a BERT arm looks for its run directory under --runs,
    # and the inventory this test stands for carries that column.
    arms = tmp_path / "added.tsv"
    arms.write_text(
        "#! report-tsv 1\n"
        + HEADER.rstrip("\n") + "\tout_dir\n"
        + "bert\tmedium\t256\t1.77e-04\t2.0\t450000\tcompounds-medium-b256-lr1p77e4\n"
        + "bert\tmedium\t512\t2.50e-04\t2.0\t225000\tcompounds-medium-b512-lr2p5e4\n",
        encoding="utf-8")
    runs = tmp_path / "runs"
    runs.mkdir()
    logs = tmp_path / "logs"
    logs.mkdir()

    def run(*extra):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "compounds_batch_sweep_curves.py"),
             "--arms", str(arms), "--arch", "bert", "--runs", str(runs),
             "--logs", str(logs),
             "--curves-out", str(tmp_path / "rt1-c.tsv"),
             "--summary-out", str(tmp_path / "rt1-s.tsv"), *extra],
            capture_output=True, text=True, cwd=str(ROOT))

    unstated = run()
    assert unstated.returncode == 1, unstated.stdout + unstated.stderr
    assert "expected 0" in unstated.stdout

    stated = run("--expect-missing", "2")
    assert stated.returncode == 0, stated.stdout + stated.stderr
    assert "as expected" in stated.stdout

    wrong = run("--expect-missing", "1")
    assert wrong.returncode == 1, wrong.stdout + wrong.stderr
    assert "expected 1" in wrong.stdout
