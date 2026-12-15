"""What the per-modality GPU-hour tally must not get wrong.

The modality is read off a job name, so the rules are the whole correctness of the
table. These pin the three families whose names do not say what they are.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location(
    "gpu_hours_by_modality", ROOT / "scripts" / "gpu_hours_by_modality.py"
)
ghm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ghm)

HEADER = "JobID|JobName|State|Start|End|ElapsedRaw|AllocTRES"
TRES = "cpu=144,mem=1600G,node=1,billing=4,gres/gpu=4,gres/gpu:nvidia_gb200=4"


def _dump(tmp_path, rows):
    path = tmp_path / "sacct.psv"
    path.write_text("\n".join([HEADER] + rows) + "\n")
    return ghm.read(path)


def _row(name, seconds=3600, start="2026-09-08T15:17:58", tres=TRES):
    return f"1|{name}|COMPLETED|{start}|2026-09-08T16:17:58|{seconds}|{tres}"


def test_the_three_families_whose_names_do_not_say_what_they_are():
    # rt2 is retrain2, the protein GPT-2 re-runs; the name says neither.
    assert ghm.modality("rt2-xl-lr1.5e-4-s1003") == "protein"
    # The cross-document probe and the hERG downstream both ran on compounds.
    assert ghm.modality("mc-crossdoc-W-docmask") == "compounds"
    assert ghm.modality("mc-ds-herg-bert-large") == "compounds"
    assert ghm.modality("mc-ds45k-herg-bert-small") == "compounds"
    assert ghm.modality("mc-du-herg-bert-xl") == "compounds"


def test_the_throughput_probes_follow_the_corpus_they_ran_on():
    # All three were classified the same way or none; protein was the one left out.
    assert ghm.modality("bert-tput-compounds-small-bf16") == "compounds"
    assert ghm.modality("bert-tput-molnl-small") == "molnl"
    assert ghm.modality("bert-tput-protein-large-8x80") == "protein"


def test_the_obvious_families():
    assert ghm.modality("rna-bert-xl-lr1e4") == "rna"
    assert ghm.modality("mc-bert-rna-large-s1") == "rna"
    assert ghm.modality("mc-cmp-bert-xl-b512-lr2p82e5-s4") == "compounds"
    assert ghm.modality("mc-molnl-bert-small-b256") == "molnl"
    assert ghm.modality("mc-prot-bert-small-b256-lr1p9e4-s1") == "protein"
    assert ghm.modality("pg-rescore-small") == "protein"
    assert ghm.modality("mc-gen-bert-large") == "genome"


def test_what_no_rule_claims_is_shared_not_a_modality():
    for name in ("mc-unit-tests", "mc-ruff", "mc-deck-build", "mc-divguard-trial"):
        assert ghm.modality(name) == ghm.SHARED


def test_a_job_with_no_gpu_contributes_nothing(tmp_path):
    rows = _dump(tmp_path, [_row("rna-bert-xl", tres="cpu=4,mem=16G,node=1")])
    totals, jobs, _, _ = ghm.tally(rows)
    assert totals == {} and jobs == {}


def test_hours_are_elapsed_times_gpus(tmp_path):
    rows = _dump(tmp_path, [_row("rna-bert-xl", seconds=7200)])
    totals, jobs, _, _ = ghm.tally(rows)
    assert totals["rna"] == 8.0  # two hours on four GPUs
    assert jobs["rna"] == 1


def test_a_job_is_not_split_across_the_months_it_spanned(tmp_path):
    # The whole job goes to the month it started in. Splitting is what the per-day
    # figure does and is deliberately not done here.
    rows = _dump(tmp_path, [_row("rna-bert-xl", seconds=3600, start="2026-08-31T23:00:00")])
    _, _, by_month, _ = ghm.tally(rows)
    assert by_month == {("rna", "2026-08"): 4.0}


def test_a_job_that_never_started_has_no_month(tmp_path):
    rows = _dump(tmp_path, [_row("rna-bert-xl", seconds=0, start="Unknown")])
    totals, _, by_month, _ = ghm.tally(rows)
    assert totals == {} and by_month == {}


def test_the_audit_names_a_big_job_no_rule_claimed(tmp_path):
    rows = _dump(tmp_path, [_row("mc-mystery-run", seconds=36000),
                            _row("mc-tiny", seconds=1)])
    loose = ghm.audit(rows, threshold=1.0)
    assert [n for n, _ in loose] == ["mc-mystery-run"]


def test_every_label_in_the_rules_has_a_place_in_the_printed_order():
    assert {label for label, _ in ghm.RULES} | {ghm.SHARED} == set(ghm.ORDER)
