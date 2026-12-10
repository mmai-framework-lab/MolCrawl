"""What the arm-output table must not get wrong.

The table is meant to be re-run as the grids grow, so the tests check the rules rather
than today's numbers: every grid config in the tree resolves to a directory of its own,
a root is counted from where arms were found and not from a list, an arm with no
output is left out, and the adopted checkpoint is the lowest judged value among the
checkpoints the run still holds -- not the lowest value in the history.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts import batch_sweep_arm_outputs as bao  # noqa: E402

PKG = "molcrawl.tasks.pretrain.configs"


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def fake_configs(tmp: Path) -> Path:
    """Three styles the four grids use: a self-contained BERT arm, a GPT-2 arm on a
    star-imported base, and an rna-style GPT-2 arm that joins its own root."""
    configs = tmp / "molcrawl" / "tasks" / "pretrain" / "configs"
    write(configs / "compounds" / "bert_small_b256_lr1p11e4.py", """
        from molcrawl.core.paths import get_bert_output_path
        model_size = "small"
        model_path = get_bert_output_path("compounds", model_size) + "-b256-lr1p11e4"
        learning_rate = 0.000111
        expected_global_batch = 256
    """)
    write(configs / "molecule_nat_lang" / "gpt2_xl.py", """
        out_dir = "/somewhere/else"
        learning_rate = 6e-4
    """)
    write(configs / "molecule_nat_lang" / "gpt2_xl_b256_lr6p32e5.py", f"""
        from {PKG}.molecule_nat_lang.gpt2_xl import *  # noqa
        from molcrawl.core.paths import get_gpt2_output_path
        out_dir = get_gpt2_output_path("molecule_nat_lang", "xl") + "-gpt2-b256-lr6p32e5-m16"
        learning_rate = 0.0000632
    """)
    write(configs / "rna" / "gpt2_small_b512_lr2e4.py", """
        import os as _os
        learning_rate = 2e-4
        _runs_root = _os.environ.get("MODEL_OUTPUT_ROOT")
        if not _runs_root:
            raise SystemExit("set MODEL_OUTPUT_ROOT")
        out_dir = _os.path.join(_runs_root, "rna-gpt2-small-b512-lr2e4")
    """)
    write(configs / "rna" / "bert_small_lr3e4.py", 'model_path = "not an arm"\n')
    return configs


def test_lr_slug():
    assert bao.lr_from_slug("1p11e4") == 1.11e-4
    assert bao.lr_from_slug("1e3") == 1e-3


def test_fake_configs_resolve_to_their_back_half(tmp_path):
    configs = fake_configs(tmp_path)
    arms = {a.name: a for a in bao.discover_arms(configs, tmp_path)}
    assert set(arms) == {"bert_small_b256_lr1p11e4", "gpt2_xl_b256_lr6p32e5",
                         "gpt2_small_b512_lr2e4"}
    assert arms["bert_small_b256_lr1p11e4"].rel == \
        "compounds/bert-output/compounds-small-b256-lr1p11e4"
    # The base's out_dir must not survive: the arm replaced it, and xl is "ex-large".
    assert arms["gpt2_xl_b256_lr6p32e5"].rel == \
        "molecule_nat_lang/gpt2-output/molecule_nat_lang-ex-large-gpt2-b256-lr6p32e5-m16"
    assert arms["gpt2_xl_b256_lr6p32e5"].lr == 6.32e-5
    assert arms["gpt2_small_b512_lr2e4"].rel == "rna-gpt2-small-b512-lr2e4"
    assert all(not a.problem for a in arms.values())


def test_every_grid_config_in_the_tree_resolves_to_its_own_directory():
    arms = bao.discover_arms()
    assert arms, "no grid config found: the name pattern no longer matches the tree"
    unresolved = [a.config for a in arms if a.rel is None]
    assert not unresolved, unresolved
    rels = [a.rel for a in arms]
    assert len(set(rels)) == len(rels), "two configs write to one directory"
    mismatched = [a.config for a in arms if "expected_global_batch" in a.problem]
    assert not mismatched, mismatched


def bert_run(out: Path, held: dict, history: dict):
    """A BERT arm holding checkpoints ``held`` {step: _}, history {step: value}."""
    log = [{"step": s, "eval_loss_mask": v} for s, v in sorted(history.items())]
    for step in held:
        state = {"log_history": [e for e in log if e["step"] <= step]}
        write(out / f"checkpoint-{step}" / "trainer_state.json", json.dumps(state))


def gpt2_run(out: Path, held: dict):
    for step, value in held.items():
        write(out / f"checkpoint-{step}" / "training_args.json",
              json.dumps({"iteration": step, "val_loss": value}))
    write(out / "logging_20261120_000000.csv", "iter, train_loss, val_loss\n")
    write(out / "logging_20261121_000000.csv", "iter, train_loss, val_loss\n")


def test_bert_adopts_the_lowest_held_checkpoint_not_the_lowest_logged_step(tmp_path):
    out = tmp_path / "arm"
    # Step 3000 is the lowest in the history but its checkpoint is not held.
    bert_run(out, {2000: 0, 4000: 0, 6000: 0},
             {2000: 0.9, 3000: 0.1, 4000: 0.5, 5000: 0.4, 6000: 0.6})
    got = bao.adopt_bert(out)
    assert (got.checkpoint, got.step, got.value) == ("checkpoint-4000", 4000, 0.5)
    assert got.history == [str(out / "checkpoint-6000" / "trainer_state.json")]


def test_gpt2_adopts_from_training_args_and_names_every_log(tmp_path):
    out = tmp_path / "arm"
    gpt2_run(out, {43040: 0.54325, 43840: 0.54323, 46800: 0.5436})
    got = bao.adopt_gpt2(out)
    assert (got.checkpoint, got.step, got.value) == ("checkpoint-43840", 43840, 0.54323)
    assert len(got.history) == 2


def test_an_arm_that_has_not_written_a_checkpoint_has_empty_cells(tmp_path):
    out = tmp_path / "arm"
    out.mkdir()
    assert bao.adopt_bert(out) == bao.Adopted()
    assert bao.adopt_gpt2(out).checkpoint is None


def test_roots_are_found_and_counted_and_unlaunched_arms_left_out(tmp_path):
    configs = fake_configs(tmp_path / "repo")
    base = tmp_path / "base"
    root_a = base / "checkout" / "runs_a"
    root_b = base / "runs_b"
    bert_run(root_a / "compounds/bert-output/compounds-small-b256-lr1p11e4",
             {2000: 0}, {2000: 0.7})
    gpt2_run(root_b / "rna-gpt2-small-b512-lr2e4", {100: 3.2})
    # An abandoned directory beside an arm, which no config writes to.
    (root_a / "compounds/bert-output/compounds-small-b256-lr9e9").mkdir(parents=True)
    # A symlink to a root is the same root, not a second one.
    os.symlink(root_a, base / "alias_a")

    arms = bao.discover_arms(configs, tmp_path / "repo")
    bao.locate(arms, bao.candidate_roots([base], 2))
    rows = bao.rows_for(arms)

    assert [r["arm"] for r in rows] == ["bert_small_b256_lr1p11e4", "gpt2_small_b512_lr2e4"]
    assert {r["root"] for r in rows} == {os.path.realpath(root_a), os.path.realpath(root_b)}
    assert rows[0]["checkpoint"] == "checkpoint-2000" and rows[0]["metric"] == "eval_loss_mask"
    assert rows[1]["metric"] == "val_loss" and rows[1]["metric_value"] == "3.2"
    assert all(r["other_locations"] is None for r in rows)
    assert bao.root_summary(rows)[0] == "roots: 2"
    assert bao.unclaimed_directories(arms) == [
        os.path.realpath(root_a / "compounds/bert-output/compounds-small-b256-lr9e9")]


def test_a_copy_does_not_displace_the_run_that_wrote_it(tmp_path):
    configs = fake_configs(tmp_path / "repo")
    base = tmp_path / "base"
    rel = "rna-gpt2-small-b512-lr2e4"
    # The copy's name sorts first, so it would win if order decided.
    own, copy = base / "z_own" / rel, base / "a_copy" / rel
    for out in (own, copy):
        gpt2_run(out, {100: 3.2})
        write(out / "run_manifest.json", json.dumps({"run": {"out_dir": str(own)}}))

    arms = bao.discover_arms(configs, tmp_path / "repo")
    bao.locate(arms, bao.candidate_roots([base], 1))
    (row,) = bao.rows_for(arms)
    assert row["output_dir"] == os.path.realpath(own)
    assert row["other_locations"] == os.path.realpath(copy)


def test_the_file_is_named_for_the_day_it_ran_in_jst():
    import datetime as dt

    late_utc = dt.datetime(2026, 12, 10, 16, 0, tzinfo=dt.timezone.utc)
    assert bao.out_name(late_utc) == "rt1-batch-sweep-arm-outputs-2026-12-11.tsv"
