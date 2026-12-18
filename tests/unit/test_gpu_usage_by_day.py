"""Splitting a job over the days it ran, and the one reading that gets it wrong.

Charging a whole job to one day is what this figure exists to avoid: a segment
that runs for four days is not four days of work on the day it ended. The cases
here pin the split itself, the jobs that contribute nothing, and the naming rule,
because every number on the slide comes out of those three.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "plot_gpu_usage_by_day.py"

HEADER = "JobID|JobName|State|Start|End|ElapsedRaw|AllocTRES\n"
GPU4 = "billing=4,cpu=144,gres/gpu:nvidia_gb200=4,gres/gpu=4,mem=1600G,node=1"
NO_GPU = "billing=1,cpu=4,mem=16G,node=1"

MATPLOTLIB_MISSING = "No module named 'matplotlib'"


def skip_without_matplotlib(out):
    """The script imports matplotlib at module scope and the CI unit-test job does
    not have it, so there the subprocess dies on the import line and says nothing
    about the case under test."""
    if MATPLOTLIB_MISSING in out.stderr:
        pytest.skip("the figure needs matplotlib, which is not installed here")


def run(tmp_path, rows, extra=()):
    dump = tmp_path / "sacct.psv"
    dump.write_text(HEADER + "".join(rows), encoding="utf-8")
    cfg = tmp_path / "config.json"
    cfg.write_text('{"filenames": {"gpu_usage": "f.png", "gpu_usage_tsv": "f.tsv"},'
                   ' "titles": {"gpu_usage": "T"}, "captions": {"gpu_usage": "C"}}',
                   encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--sacct", str(dump), "--config", str(cfg),
         "--out-dir", str(tmp_path / "out"), *extra],
        capture_output=True, text=True, cwd=ROOT,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": f"{ROOT}:{ROOT / 'scripts'}",
             "MPLBACKEND": "Agg", "HOME": str(tmp_path)})


def tsv(tmp_path):
    lines = (tmp_path / "out" / "f.tsv").read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, line.split("\t"))) for line in lines[1:]]


def test_a_job_is_split_over_the_days_it_occupied(tmp_path):
    # 12 hours on 12-02 and 12 on 12-03, four GPUs: 48 gpu-hours each day, not 96
    # on either.
    out = run(tmp_path, [f"1|rna-bert-x|TIMEOUT|2026-12-02T12:00:00|2026-12-03T12:00:00|86400|{GPU4}\n"])
    skip_without_matplotlib(out)
    assert out.returncode == 0, out.stderr
    rows = tsv(tmp_path)
    assert [r["date"] for r in rows] == ["2026-12-02", "2026-12-03"]
    assert [float(r["rna"]) for r in rows] == [48.0, 48.0]
    assert [float(r["total"]) for r in rows] == [48.0, 48.0]


def test_a_running_job_is_counted_up_to_the_given_moment(tmp_path):
    out = run(tmp_path, [f"2|rna-bert-y|RUNNING|2026-12-02T00:00:00|Unknown||{GPU4}\n"],
              ["--now", "2026-12-02T06:00:00"])
    skip_without_matplotlib(out)
    assert out.returncode == 0, out.stderr
    assert float(tsv(tmp_path)[0]["rna"]) == 24.0


def test_a_job_with_no_gpu_and_one_that_never_started_contribute_nothing(tmp_path):
    rows = [f"3|rna-bert-z|COMPLETED|2026-12-02T00:00:00|2026-12-02T06:00:00|21600|{GPU4}\n",
            f"4|mc-unit-tests|COMPLETED|2026-12-02T00:00:00|2026-12-02T06:00:00|21600|{NO_GPU}\n",
            f"5|rna-bert-w|CANCELLED|Unknown|Unknown|0|{GPU4}\n"]
    out = run(tmp_path, rows)
    skip_without_matplotlib(out)
    assert out.returncode == 0, out.stderr
    got = tsv(tmp_path)
    assert len(got) == 1 and float(got[0]["total"]) == 24.0


def test_a_prefixed_name_is_not_claimed_by_a_broader_substring(tmp_path):
    # "mc-cmp-...-rna-like-slug" must stay compounds: the substring rule for rna
    # is tried after the prefixes, which is the whole point of the ordering.
    rows = [f"6|mc-cmp-bert-xl-b256|COMPLETED|2026-12-02T00:00:00|2026-12-02T01:00:00|3600|{GPU4}\n",
            f"7|mc-prot-bert-small|COMPLETED|2026-12-02T00:00:00|2026-12-02T01:00:00|3600|{GPU4}\n",
            f"8|mc-molnl-bert-b256|COMPLETED|2026-12-02T00:00:00|2026-12-02T01:00:00|3600|{GPU4}\n",
            f"9|rna-gpt2-xl-b512|COMPLETED|2026-12-02T00:00:00|2026-12-02T01:00:00|3600|{GPU4}\n"]
    out = run(tmp_path, rows)
    skip_without_matplotlib(out)
    assert out.returncode == 0, out.stderr
    row = tsv(tmp_path)[0]
    assert [float(row[m]) for m in ("rna", "compounds", "protein", "molnl")] == [4.0] * 4


def test_the_caption_is_written_beside_the_figure(tmp_path):
    out = run(tmp_path, [f"10|rna-bert-x|COMPLETED|2026-12-02T00:00:00|2026-12-02T01:00:00|3600|{GPU4}\n"])
    skip_without_matplotlib(out)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "out" / "f.png").stat().st_size > 0
    assert (tmp_path / "out" / "f.caption.txt").read_text(encoding="utf-8").strip() == "C"


def test_an_empty_window_stops_the_run(tmp_path):
    out = run(tmp_path, [f"11|rna-bert-x|COMPLETED|2026-12-02T00:00:00|2026-12-02T01:00:00|3600|{GPU4}\n"],
              ["--from", "2026-12-05"])
    skip_without_matplotlib(out)
    assert out.returncode != 0
    assert "no job with an allocated GPU" in out.stderr
