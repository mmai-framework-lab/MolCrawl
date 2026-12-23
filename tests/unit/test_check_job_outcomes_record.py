"""A submission record is read whichever shape it has.

The checker exists so a later session can ask how the jobs it submitted ended without
remembering anything about them. That breaks if it also has to remember which column
the id is in: the first submitters wrote `job_id<TAB>label`, later ones write a TSV
whose first column is the time of submission.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))

import check_job_outcomes as K  # noqa: E402


def test_the_old_two_column_record_is_read(tmp_path):
    path = tmp_path / "old.tsv"
    path.write_text("375244\tbert-small-mb8\n375245\tbert-small-mb16\n", encoding="utf-8")
    assert K.read_record(str(path)) == ["375244", "375245"]


def test_a_record_with_a_header_takes_the_job_id_column(tmp_path):
    path = tmp_path / "new.tsv"
    path.write_text(
        "submitted_at\tarch\tsize\tjob_id\tcommit\n"
        "2026-11-20T19:07:54+09:00\tbert\tsmall\t375244\tdeadbeef\n"
        "2026-11-20T19:07:54+09:00\tgpt2\txl\t375274\tdeadbeef\n",
        encoding="utf-8")
    assert K.read_record(str(path)) == ["375244", "375274"]


def test_comments_and_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "commented.tsv"
    path.write_text("#! report-tsv 1\n# note: whatever\n\n"
                    "submitted_at\tjob_id\n2026-11-20T19:07:54+09:00\t375293\n",
                    encoding="utf-8")
    assert K.read_record(str(path)) == ["375293"]


def test_a_missing_record_is_empty_rather_than_an_error(tmp_path):
    assert K.read_record(str(tmp_path / "nothing.tsv")) == []


# --- the handled list: the count at the top has to mean what it says ---

def test_handled_reads_ids_and_reasons(tmp_path):
    path = tmp_path / "handled.tsv"
    path.write_text("job_id\twhy\n"
                    "384933\tresubmitted as 385354\n"
                    "384997\tresubmitted as 385358\n"
                    "# a comment\n"
                    "\n", encoding="utf-8")
    assert K.read_handled(str(path)) == {"384933": "resubmitted as 385354",
                                        "384997": "resubmitted as 385358"}


def test_handled_tolerates_no_reason_and_no_file(tmp_path):
    path = tmp_path / "bare.tsv"
    path.write_text("384933\n", encoding="utf-8")
    assert K.read_handled(str(path)) == {"384933": "(no reason given)"}
    assert K.read_handled(str(tmp_path / "absent.tsv")) == {}
    assert K.read_handled(None) == {}


def test_a_handled_job_is_not_counted_among_the_ones_needing_action(tmp_path, capsys,
                                                                    monkeypatch):
    """The defect this closes: the rows were filtered but the headline still said 9."""
    rows = {
        "384933": {"job_id": "384933", "name": "dead-arm-L1", "state": "FAILED",
                   "elapsed": "00:00:29", "end": "2026-11-23T12:46:21"},
        "385999": {"job_id": "385999", "name": "fresh-trouble", "state": "FAILED",
                   "elapsed": "00:01:00", "end": "2026-11-23T14:00:00"},
    }
    monkeypatch.setattr(K, "sacct", lambda ids: rows)
    handled = tmp_path / "handled.tsv"
    handled.write_text("job_id\twhy\n384933\tresubmitted as 385354\n", encoding="utf-8")

    K.main(["--job", "384933", "--job", "385999", "--handled", str(handled)])
    out = capsys.readouterr().out
    assert "needs action: 1" in out
    assert "already answered for: 1" in out
    assert "resubmitted as 385354" in out
    # the real one is still there, and not buried in a standing list
    assert "385999" in out.split("already answered for")[0]


def test_a_handled_cancelled_job_is_set_aside_too(tmp_path, capsys, monkeypatch):
    """CANCELLED is reported as a state the checker does not classify, not as one to
    act on, so the set-aside has to reach that list as well.

    On 2026-12-14 three compounds xl segments were cancelled on purpose and
    resubmitted under new ids. They were named in the handled file with that reason,
    and the next day's check still printed all three under the unknown states,
    because the set-aside was taken from the actionable list alone.
    """
    rows = {
        "424777": {"job_id": "424777", "name": "mc-cmp-bert-xl-b256-s4",
                   "state": "CANCELLED", "elapsed": "00:00:00",
                   "end": "2026-12-14T10:57:12"},
        "424999": {"job_id": "424999", "name": "cancelled-by-nobody",
                   "state": "CANCELLED", "elapsed": "00:00:00",
                   "end": "2026-12-14T11:00:00"},
    }
    monkeypatch.setattr(K, "sacct", lambda ids: rows)
    handled = tmp_path / "handled.tsv"
    handled.write_text("job_id\twhy\n424777\tresubmitted as 550364\n",
                       encoding="utf-8")

    K.main(["--job", "424777", "--job", "424999", "--handled", str(handled)])
    out = capsys.readouterr().out
    assert "state not known: 1" in out
    assert "already answered for: 1" in out
    assert "resubmitted as 550364" in out
    before = out.split("already answered for")[0]
    assert "424999" in before and "424777" not in before


def test_without_a_handled_list_nothing_changes(capsys, monkeypatch):
    rows = {"384933": {"job_id": "384933", "name": "dead-arm-L1", "state": "FAILED",
                       "elapsed": "00:00:29", "end": "2026-11-23T12:46:21"}}
    monkeypatch.setattr(K, "sacct", lambda ids: rows)
    K.main(["--job", "384933"])
    out = capsys.readouterr().out
    assert "needs action: 1" in out
    assert "already answered for" not in out


def test_a_spare_that_is_also_handled_is_counted_once(tmp_path, capsys, monkeypatch):
    """--logs and --handled answer different questions and can name the same job.

    A spare segment is a job that never needed doing anything about; a handled job is
    one somebody has already answered for. Counting a row under both would make the
    totals add up to more than the jobs that exist, so it is taken out as a spare,
    which is the stronger statement.
    """
    rows = {
        "400001": {"job_id": "400001", "name": "arm-L5", "state": "FAILED",
                   "elapsed": "00:00:06", "end": "2026-11-24T09:00:00"},
        "400002": {"job_id": "400002", "name": "arm-L1", "state": "FAILED",
                   "elapsed": "00:00:29", "end": "2026-11-24T09:01:00"},
        "400003": {"job_id": "400003", "name": "arm-L2", "state": "FAILED",
                   "elapsed": "00:05:00", "end": "2026-11-24T09:02:00"},
    }
    monkeypatch.setattr(K, "sacct", lambda ids: rows)
    logs = tmp_path / "logs"
    logs.mkdir()
    # 400001 is a spare and also listed as handled; 400002 is only handled.
    (logs / "arm-L5-400001.out").write_text(
        "it finished the run, so there is nothing to continue\n", encoding="utf-8")
    handled = tmp_path / "handled.tsv"
    handled.write_text("job_id\twhy\n400001\tlisted by mistake\n"
                       "400002\tresubmitted as 400009\n", encoding="utf-8")

    K.main(["--job", "400001", "--job", "400002", "--job", "400003",
            "--logs", str(logs), "--handled", str(handled)])
    out = capsys.readouterr().out
    assert "needs action: 1" in out        # only 400003
    assert "already answered for: 1" in out        # only 400002
    assert "refused a spare segment: 1" in out              # only 400001

    # The spare heading carries a count and no rows, so the job is identified by
    # where it does NOT appear: neither among the ones to act on nor among the
    # handled, which is what "counted once" means here.
    actionable_block = out.split("needs action")[1].split("already answered for")[0]
    handled_block = out.split("already answered for")[1].split("refused a spare segment")[0]
    assert "400001" not in actionable_block
    assert "400001" not in handled_block
    assert "400002" in handled_block and "400002" not in actionable_block
    assert "400003" in actionable_block and "400003" not in handled_block


# --- which refusals mean "nothing needed doing", and which mean "a run did not happen"

def _log_with(tmp_path, job_id, text):
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    (logs / f"arm-{job_id}.out").write_text(text, encoding="utf-8")
    return str(logs)


def test_the_three_spare_refusals_are_all_recognised(tmp_path):
    """One sentence per refusal bert-grid.sbatch prints when a spare has no work.

    The compounds grid printed all three on 2026-12-09 -- 23, 5 and 6 of them -- and
    the third was not on the list, so six jobs headed the morning report.
    """
    cases = {
        "500001": "REFUSING: the run already reached step 450000 of 450000, so there"
                  " is nothing for this segment to do.\n",
        "500002": "REFUSING: segment 1 (job 466820) ended COMPLETED, not TIMEOUT: it"
                  " finished the run, so there is nothing to continue; EXTEND=1 is"
                  " how a finished run is extended.\n",
        "500003": "REFUSING: cannot tell which job ran segment 2 -- .../segments.log"
                  " has no entry for it. Pass PREV_JOB=<job id> so its end state can"
                  " be checked.\n",
    }
    for job_id, text in cases.items():
        logs = _log_with(tmp_path, job_id, text)
        assert K.refused_as_a_spare(job_id, [logs]), job_id


def test_a_misconfigured_submission_is_not_called_a_spare(tmp_path):
    """These say the run somebody asked for did not happen, so they need an answer.

    CANCELLED is the one that matters most: after the 2026-10-21 stop the guard
    refused every continuation of a cancelled run, and a list that swallowed those
    would have said the grid was fine while none of it was moving.
    """
    cases = {
        "500011": "REFUSING: segment 2 (job 400000) ended CANCELLED, not TIMEOUT:"
                  " read its log before continuing.\n",
        "500012": "REFUSING: EXTEND=1 but cfg.py has lr_scheduler_type=linear.\n",
        "500013": "REFUSING: SEGMENT=1 asks to start from scratch, but out/ already"
                  " holds 12 checkpoints.\n",
        "500014": "REFUSING: SEGMENT=3 is a continuation, but out/ holds no"
                  " checkpoint.\n",
    }
    for job_id, text in cases.items():
        logs = _log_with(tmp_path, job_id, text)
        assert not K.refused_as_a_spare(job_id, [logs]), job_id


def test_a_log_in_none_of_the_given_trees_is_not_a_spare(tmp_path):
    """The defect the daily check had: it passed a directory holding no run logs.

    Every arm is submitted from its own run worktree and writes there, so the submit
    directory's workflows/slurm-logs was empty of them. Nothing errored -- the
    refusals simply went unseen, and 34 spares were reported as needing action.
    """
    logs = _log_with(tmp_path, "500021",
                     "REFUSING: the run already reached step 450000 of 450000, so"
                     " there is nothing for this segment to do.\n")
    empty = tmp_path / "elsewhere"
    empty.mkdir()
    assert K.refused_as_a_spare("500021", [logs])
    assert not K.refused_as_a_spare("500021", [str(empty)])
    # given both, the one that holds the log decides
    assert K.refused_as_a_spare("500021", [str(empty), logs])
