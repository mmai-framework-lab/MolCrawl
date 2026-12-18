"""What the GPU-utilization summary must not get wrong.

The sampler writes a headerless CSV, so a changed field list shifts every column
without erroring. The first test is there to make that loud.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location(
    "summarize_gpu_utilization", ROOT / "scripts" / "summarize_gpu_utilization.py"
)
sgu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sgu)


def _csv(tmp_path: Path, job: str, lines: list[str]) -> Path:
    d = tmp_path / "samples"
    d.mkdir(exist_ok=True)
    (d / f"gpu-util-{job}.csv").write_text("\n".join(lines) + "\n")
    return d


ROW = "2026/12/14 14:36:01.379, {gpu}, {util}, 22, 140066, 189471, {power}, 1200.00, 2062, 2062, 54"


def test_one_row_per_gpu_with_means(tmp_path):
    d = _csv(tmp_path, "111", [
        ROW.format(gpu=0, util=100, power=900.0),
        ROW.format(gpu=1, util=90, power=800.0),
        ROW.format(gpu=0, util=80, power=700.0),
        ROW.format(gpu=1, util=70, power=600.0),
    ])
    rows = sgu.summarize(d, {"111": "a run"})
    assert [r["gpu"] for r in rows] == ["0", "1"]
    assert rows[0]["util_gpu_mean"] == "90.0"
    assert rows[0]["util_gpu_min"] == "80.0"
    assert rows[0]["power_w_mean"] == "800.0"
    # 800 / 1200 -- the figure the report leads with.
    assert rows[0]["power_frac"] == "0.667"
    assert rows[0]["clock_frac"] == "1.000"
    assert rows[0]["label"] == "a run"
    assert rows[0]["samples"] == "2"


def test_a_shifted_field_list_is_refused_not_misread(tmp_path):
    d = _csv(tmp_path, "111", ["2026/12/14 14:36:01, 0, 100, 22, 140066"])
    with pytest.raises(ValueError, match="fields, not"):
        sgu.summarize(d, {})


def test_absent_readings_do_not_count_as_zero(tmp_path):
    d = _csv(tmp_path, "111", [
        ROW.format(gpu=0, util=100, power=900.0),
        ROW.format(gpu=0, util=100, power="[N/A]"),
    ])
    rows = sgu.summarize(d, {})
    # The mean is over the one reading there was, not 450.
    assert rows[0]["power_w_mean"] == "900.0"
    assert rows[0]["samples"] == "2"


def test_a_gpu_with_no_power_reading_leaves_the_cell_empty(tmp_path):
    d = _csv(tmp_path, "111", [ROW.format(gpu=0, util=100, power="[N/A]")])
    rows = sgu.summarize(d, {})
    assert rows[0]["power_w_mean"] == ""
    assert rows[0]["power_frac"] == ""


def test_jobs_without_a_label_still_appear(tmp_path):
    d = _csv(tmp_path, "222", [ROW.format(gpu=0, util=100, power=900.0)])
    rows = sgu.summarize(d, {"111": "another run"})
    assert rows[0]["job"] == "222"
    assert rows[0]["label"] == ""


def test_an_empty_sample_directory_stops_the_run(tmp_path):
    d = tmp_path / "samples"
    d.mkdir()
    with pytest.raises(SystemExit):
        sgu.summarize(d, {})


def test_the_sampler_asks_for_exactly_the_fields_the_summary_reads():
    # The two live in different files and nothing else ties them together.
    sh = (ROOT / "workflows" / "sample-gpu-utilization.sh").read_text()
    parts = [
        line.split("=", 1)[1].strip().strip('"')
        for line in sh.splitlines()
        if line.startswith("FIELDS=")
    ]
    asked = ""
    for part in parts:
        asked = part.replace("${FIELDS}", asked)
    assert asked.split(",") == list(sgu.FIELDS)
