"""A daily check must read every log tree it was given, not one it guessed.

`check_job_outcomes.py` tells a spare segment -- a continuation queued behind a run
that then finished without it -- from a job that broke by reading the refusal the
launcher printed. It can only do that for a log it is handed.

The arms of a batch grid are submitted from the run worktrees, so their logs are
there, not under the checkout the daily check happens to run from. Both grids that
hardcoded this check's own `workflows/slurm-logs` reported spares as needing action
every morning until somebody read the logs by hand: compounds 34 on 2026-12-09, molnl
5 every day from 2026-12-05 to 2026-12-10. A watcher that cries wolf daily is how a
real failure goes unread, which is the thing these checks exist to prevent.

The rna check passes no `--logs` at all today, so it cannot recognise a spare either.
That is a gap in that workstream rather than something to assert here, and the second
test below is simply vacuous for it: it will start applying the moment that check
gains the flag.
"""

from __future__ import annotations

from pathlib import Path

import pytest

WRAPPERS = sorted((Path(__file__).resolve().parents[2] / "workflows")
                  .glob("*-bsweep-daily-check.sbatch"))


def test_there_are_wrappers_to_check():
    """So a glob that stops matching cannot turn both tests green."""
    assert WRAPPERS, "no *-bsweep-daily-check.sbatch found; the glob has gone stale"


@pytest.mark.parametrize("path", WRAPPERS, ids=lambda p: p.name)
def test_no_wrapper_hardcodes_this_checkout_as_the_only_log_tree(path):
    assert "--logs workflows/slurm-logs" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", WRAPPERS, ids=lambda p: p.name)
def test_a_wrapper_that_reads_logs_takes_the_trees_from_the_environment(path):
    text = path.read_text(encoding="utf-8")
    if "--logs" not in text:
        pytest.skip("this check passes no --logs; nothing to take from the environment")
    assert "${LOGS" in text, "the log trees must come from LOGS, not be written in"
