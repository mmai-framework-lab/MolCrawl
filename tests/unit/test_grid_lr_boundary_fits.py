"""The two fits, and what the figure refuses to do quietly.

The figure exists because ``SIZES`` dropped xl from the body figures and from the
fit through them without saying so. A script written to show that must not have
the same property, so the cases here are mostly about what it refuses: a size
with no interval does not enter a fit, and too few sizes stops the run instead of
drawing a line through whatever is left.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "plot_grid_lr_boundary_fits.py"

HEADER = ("modality\trun\tsize\tlr\tparams\tparams_nonembed\tlast_tokens\t"
          "last_loss\tbest_loss\tcollapsed\tturned_tokens\n")
ROW = ("rna\trna-{size}-lr{tag}\t{size}\t{lr}\t{n}\t{n}\t1000\t2.7\t2.6\t"
       "{collapsed}\t\n")

# Four sizes, each with one rate that held and one that collapsed. The intervals
# are a decade apart at xl so the two fits are far enough apart to tell by eye.
GRID = {
    "small": (100_000_000, 3e-4, 6e-4),
    "medium": (300_000_000, 3e-4, 6e-4),
    "large": (600_000_000, 3e-4, 6e-4),
    "xl": (1_500_000_000, 3e-5, 6e-5),
}

MATPLOTLIB_MISSING = "No module named 'matplotlib'"


def skip_without_matplotlib(out):
    """Same reason as test_grid_analysis_sizes: the script imports matplotlib at
    module scope and the CI unit-test job does not have it, so the subprocess dies
    on the import line and its stderr says nothing about the case under test."""
    if MATPLOTLIB_MISSING in out.stderr:
        pytest.skip("the figure needs matplotlib, which is not installed here")


def write(tmp_path, grid):
    tsv = tmp_path / "summary.tsv"
    rows = [HEADER]
    for size, (n, held, gone) in grid.items():
        for lr, collapsed in ((held, 0), (gone, 1)):
            if lr is None:
                continue
            rows.append(ROW.format(size=size, tag=f"{lr:g}".replace(".", "p"),
                                   lr=lr, n=n, collapsed=collapsed))
    tsv.write_text("".join(rows), encoding="utf-8")

    cfg = tmp_path / "config.json"
    cfg.write_text(
        '{"groups": [{"modality": "rna"}], "filenames": {"lr_boundary_fits": "f.png"},'
        ' "titles": {"lr_boundary_fits": "T"}, "captions": {"lr_boundary_fits": "C"}}',
        encoding="utf-8")
    return tsv, cfg


def run(tmp_path, grid):
    tsv, cfg = write(tmp_path, grid)
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--summary", str(tsv), "--config", str(cfg),
         "--out-dir", str(tmp_path / "out")],
        capture_output=True, text=True, cwd=ROOT,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": f"{ROOT}:{ROOT / 'scripts'}",
             "MPLBACKEND": "Agg", "HOME": str(tmp_path)})


def value(out, key):
    for line in out.stdout.splitlines():
        if line.strip().startswith(f"{key}:"):
            return float(line.split(":", 1)[1])
    raise AssertionError(f"{key} is not in the output:\n{out.stdout}\n{out.stderr}")


def test_the_two_fits_differ_and_the_ratio_is_their_distance_at_xl(tmp_path):
    out = run(tmp_path, GRID)
    skip_without_matplotlib(out)
    assert out.returncode == 0, out.stderr
    # small, medium and large sit at the same height, so three points fit a flat
    # line and the whole slope comes from xl.
    assert value(out, "slope_before") == pytest.approx(0.0, abs=1e-9)
    assert value(out, "slope_all") < -0.5
    # A flat line through 3e-4..6e-4 predicts its geometric middle everywhere.
    assert value(out, "predicted") == pytest.approx((3e-4 * 6e-4) ** .5, rel=1e-6)
    assert value(out, "measured") == pytest.approx((3e-5 * 6e-5) ** .5, rel=1e-6)
    assert value(out, "ratio") == pytest.approx(10.0, rel=1e-6)


def test_the_figure_and_its_caption_are_written_side_by_side(tmp_path):
    out = run(tmp_path, GRID)
    skip_without_matplotlib(out)
    assert out.returncode == 0, out.stderr
    png = tmp_path / "out" / "f.png"
    assert png.is_file() and png.stat().st_size > 0
    # The premises travel as text. A caption corrected before a meeting must not
    # need the figure re-rendered.
    assert (tmp_path / "out" / "f.caption.txt").read_text(encoding="utf-8").strip() == "C"


def test_a_size_whose_arms_all_held_does_not_enter_either_fit(tmp_path):
    """It has no interval, so there is no value to fit -- but it is still drawn,
    as a bound. Leaving it out of the figure is the defect this figure is about."""
    grid = dict(GRID)
    grid["large"] = (600_000_000, 3e-4, None)  # nothing collapsed at this size
    out = run(tmp_path, grid)
    skip_without_matplotlib(out)
    assert out.returncode == 0, out.stderr
    assert value(out, "slope_all") == pytest.approx(
        value(run(tmp_path, {k: v for k, v in GRID.items() if k != "large"}),
              "slope_all"), rel=1e-9)


def test_too_few_sizes_stops_the_run(tmp_path):
    out = run(tmp_path, {"small": GRID["small"], "xl": GRID["xl"]})
    skip_without_matplotlib(out)
    assert out.returncode != 0
    assert "two sizes" in out.stderr
