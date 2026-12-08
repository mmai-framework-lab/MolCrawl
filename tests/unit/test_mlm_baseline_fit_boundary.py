"""The count tables stop at a document boundary, and the unigram does not notice.

2026-12-08b item 1: a pair is counted only when both of its tokens belong to the
same packed document, because that is the only kind of pair the scoring side ever
asks the table for, and the only kind the model is shown.

What these pin is the asymmetry the rule produces. A separator terminates the
document it closes, so it is the last token of that document rather than the first
of the next one. A left neighbour can therefore sit across a boundary -- the token
after a separator has one -- while a right neighbour cannot, because the only
position whose right neighbour starts a new document is the separator itself, and a
separator is a special token that is never a target. The measured counts say the
same thing: 2,838 left neighbours across a boundary and 0 right ones.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

SEP = 50256
A, B, C, D = 11, 12, 13, 14
ROW = [A, B, SEP, C, D]  # one boundary, two documents


@pytest.fixture(scope="module")
def fit():
    path = Path(__file__).resolve().parents[2] / "scripts" / "mlm_lookup_baselines.py"
    spec = importlib.util.spec_from_file_location("mlm_lookup_baselines", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fit_tables


def _tables(fit, boundary_id):
    uni, left, right, both, pairs = fit(
        [ROW], vocab_size=50259, special_ids={SEP}, boundary_id=boundary_id
    )
    plain = (
        {k: dict(v) for k, v in left.items()},
        {k: dict(v) for k, v in right.items()},
        {k: dict(v) for k, v in both.items()},
    )
    return uni, plain, pairs


def test_pairs_across_a_boundary_are_not_counted(fit):
    _, (left, right, both), _ = _tables(fit, SEP)
    # C sits just after the separator, so its left neighbour is in the document
    # before it and the pair is dropped. D's left neighbour is C, in its own.
    assert left == {A: {B: 1}, C: {D: 1}}
    # The separator is still the right neighbour of B: it terminates B's document.
    assert right == {B: {A: 1}, SEP: {B: 1}, D: {C: 1}}
    # Only B has both sides inside one document.
    assert both == {(A, SEP): {B: 1}}


def test_without_the_rule_the_boundary_is_invisible(fit):
    _, (left, right, both), _ = _tables(fit, None)
    assert left == {A: {B: 1}, SEP: {C: 1}, C: {D: 1}}
    assert right == {B: {A: 1}, SEP: {B: 1}, D: {C: 1}}
    assert both == {(A, SEP): {B: 1}, (SEP, D): {C: 1}}


def test_a_right_neighbour_is_never_across_a_boundary(fit):
    """The only position whose right neighbour starts a new document is the
    separator, and a separator is special, so it is never a target."""
    _, _, pairs = _tables(fit, SEP)
    assert pairs["right_dropped"] == 0
    assert pairs["left_dropped"] == 1
    assert pairs["both_dropped"] == 1
    assert pairs["left_kept"] == 2
    assert pairs["both_kept"] == 1


def test_the_unigram_does_not_move(fit):
    """It conditions on nothing, so dropping pairs cannot reach it. This is what
    holds the reported 4.6449 fixed across the change."""
    with_rule, _, _ = _tables(fit, SEP)
    without, _, _ = _tables(fit, None)
    assert np.array_equal(with_rule, without)
    assert with_rule[SEP] == 0.0  # a special token is never a target


def test_the_rule_only_removes_entries_the_scoring_never_asks_for(fit):
    """Why the measured baselines did not move at all when the rule went in.

    A left pair is dropped exactly when the token before the target is a
    separator, so every dropped pair carries the key ``boundary_id`` and no other
    key loses a single count. The scoring side never asks for that key: a
    separator is a left neighbour only across a boundary, which it refuses. The
    same holds for the two-character table, whose dropped keys all begin with the
    separator, and the right table loses nothing at all.

    On the 2026-12-08 molnl fit the rule dropped 2,051,933 of 202,548,024 left
    pairs (1.01 %) and 0 of 202,548,067 right ones, and the four reported numbers
    came back bit-for-bit identical to the run before it.
    """
    rows = [
        [A, B, SEP, C, D],
        [C, SEP, A, A, SEP],
        [SEP, B, C, SEP, D],
    ]
    kw = dict(vocab_size=50259, special_ids={SEP})
    _, l_cut, r_cut, b_cut, _ = fit(rows, boundary_id=SEP, **kw)
    _, l_all, r_all, b_all, _ = fit(rows, boundary_id=None, **kw)

    assert set(l_all) - set(l_cut) == {SEP}
    assert all(l_cut[k] == l_all[k] for k in l_cut), "a key other than the separator lost counts"
    assert {k[0] for k in set(b_all) - set(b_cut)} == {SEP}
    assert all(b_cut[k] == b_all[k] for k in b_cut)
    assert r_cut == r_all, "the right table is untouched by the rule"
