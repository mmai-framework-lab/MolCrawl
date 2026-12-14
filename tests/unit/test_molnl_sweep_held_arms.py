"""An arm the staged search stopped is not an arm that has gone missing.

The molnl batch grid searched downward in steps: a rate was derived before the rate
above it had been measured, and the one below went out only if the one above came in
lower. Six derived arms were stopped that way (2026-11-30b answer, item 2) and will
never run, so the inventory holds six rows no output will ever answer to.

Both of these look the same to a pass that reads run directories -- no series, no
manifest -- and until 2026-12-14 both were counted as missing. That made the summary
pass exit non-zero on a grid that was finished, every time it was run, which fires the
failure recorder chained behind it and buries a real gap in a daily false alarm.

The 2026-12-14 answer's item 1 keeps the rows and marks them, so the record of what
was considered and not run survives. These pin that the mark is what separates the
two, and that only a genuinely absent arm still fails the pass.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def curves():
    return _load("molnl_batch_sweep_curves")


def _arm(reason=""):
    return {
        "arch": "bert", "size": "small", "batch": "256", "lr": "1.11e-04",
        "lr_multiplier": "0.35", "judge_metric": "eval_loss_mask", "steps": "120000",
        "out_dir": "molecule_nat_lang-small-bert-b256-lr1p11e4",
        "not_launched": reason,
    }


REASON = "staged search stopped: 0.5x reached 0.091932, not below the cell's 0.089603"


def test_a_marked_arm_is_held_and_not_missing(curves, tmp_path):
    _c, summary, missing, held = curves.rows_for([_arm(REASON)], str(tmp_path), None)
    assert summary == []
    assert missing == []
    assert [a["out_dir"] for a, _ in held] == [_arm()["out_dir"]]


def test_an_unmarked_arm_with_no_output_is_still_missing(curves, tmp_path):
    _c, summary, missing, held = curves.rows_for([_arm()], str(tmp_path), None)
    assert summary == []
    assert held == []
    assert [a["out_dir"] for a, _ in missing] == [_arm()["out_dir"]]


def test_an_inventory_without_the_column_behaves_as_before(curves, tmp_path):
    """Reading an inventory written before the column existed must not crash, and
    must keep calling an absent arm absent rather than quietly holding it."""
    old = _arm()
    del old["not_launched"]
    _c, _s, missing, held = curves.rows_for([old], str(tmp_path), None)
    assert held == []
    assert len(missing) == 1


def test_the_declared_marks_name_arms_that_exist():
    """Every key of NOT_LAUNCHED_BY_RULE must match a row the generator produces.

    A key that matches nothing is the quiet failure: the mark does nothing and the
    arm goes on being reported as missing. The generator's --check says so too; this
    says it without running the generator's whole comparison.
    """
    arms = _load("molnl_batch_sweep_arms")
    rows = arms.arms("adopted-1124", extension=True, extend_down=True,
                     extend_up=True, extend_down_1207=True)
    present = {(r["arch"], r["size"], int(r["batch"]), float(r["lr_multiplier"]))
               for r in rows}
    assert set(arms.NOT_LAUNCHED_BY_RULE) <= present
    marked = [r for r in rows if r["not_launched"]]
    assert len(marked) == len(arms.NOT_LAUNCHED_BY_RULE)
    assert all(r["size"] == "small" and r["arch"] == "bert" for r in marked)


def test_the_mark_check_is_clean_in_both_derivations(capsys):
    """The six arms belong to the 2026-11-30 downward extension.

    A derivation that was not asked for that extension does not contain them. Faulting
    it for their absence failed the 68-arm derivation's own check (job 551322), which
    is a defect in the check and not in the inventory, so both are pinned here.
    """
    arms = _load("molnl_batch_sweep_arms")
    base = arms.arms("adopted-1124")
    assert arms.check(base, "adopted-1124") == 0
    capsys.readouterr()
    assert [r for r in base if r["not_launched"]] == []

    full = arms.arms("adopted-1124", extension=True, extend_down=True,
                     extend_up=True, extend_down_1207=True)
    assert arms.check(full, "adopted-1124") == 0
    out = capsys.readouterr().out
    assert "ok marked arms      6 (declared 6)" in out
