"""What the 2,560 arm table must not get wrong.

The table is re-run as arms are added, so these check the rules on a small fake tree
rather than today's numbers: a run is tied to the config its job log names, or to the
config that names its directory; the batch and the seed are decided by the config and
vetoed by what the run recorded; genome keeps every seed; the adopted mark comes from
the ladder file; a setting the config does not write is an empty cell.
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

from scripts import batch2560_arm_outputs as b  # noqa: E402

PKG = "molcrawl/tasks/pretrain/configs"


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def make_configs(repo: Path) -> Path:
    configs = repo / PKG
    # Names its own directory; declares batch and seed.
    write(configs / "compounds" / "bert_small_lr1e3.py", """
        from molcrawl.core.paths import get_bert_output_path
        model_path = get_bert_output_path("compounds", "small") + "-lr1e3"
        learning_rate = 1e-3
        batch_size = 160
        gradient_accumulation_steps = 4
        expected_global_batch = 2560
        max_steps = 30000
        warmup_steps = 3000
        log_interval = 100
        save_steps = 1000
        seed = 42
    """)
    # A base config the next one inherits its directory from.
    write(configs / "molecule_nat_lang" / "gpt2_small.py", """
        from molcrawl.core.paths import get_gpt2_output_path
        out_dir = get_gpt2_output_path("molecule_nat_lang", "small")
        batch_size = 64
        gradient_accumulation_steps = 40
        max_iters = 1500
        learning_rate = 6e-4
    """)
    write(configs / "molecule_nat_lang" / "gpt2_small_1500_fixedval.py", f"""
        from {PKG.replace('/', '.')}.molecule_nat_lang.gpt2_small import *  # noqa
        eval_interval = 25
    """)
    # A config at another batch, and one at another seed.
    write(configs / "rna" / "bert_small_b256_lr1e4.py", """
        from molcrawl.core.paths import get_bert_output_path
        model_path = get_bert_output_path("rna", "small") + "-b256-lr1e4"
        expected_global_batch = 256
    """)
    write(configs / "rna" / "bert_small_lr3e4_seed17.py", """
        from molcrawl.core.paths import get_bert_output_path
        model_path = get_bert_output_path("rna", "small") + "-lr3e4-s17"
        expected_global_batch = 2560
        seed = 17
    """)
    # genome: one config, many launcher-named runs, run at other seeds.
    write(configs / "genome_sequence" / "gpt2_small_subset.py", """
        out_dir = "unused"
        batch_size = 64
        gradient_accumulation_steps = 40
        seed = 42
    """)
    return configs


def bert_run(out: Path, history: dict, manifest: dict | None = None):
    log = [{"step": s, "eval_loss_mask": v} for s, v in sorted(history.items())]
    for step in history:
        write(out / f"checkpoint-{step}" / "trainer_state.json",
              json.dumps({"log_history": [e for e in log if e["step"] <= step]}))
    if manifest is not None:
        write(out / "run_manifest.json", json.dumps(manifest))


def gpt2_run(out: Path, held: dict, manifest: dict | None = None):
    for step, value in held.items():
        write(out / f"checkpoint-{step}" / "training_args.json",
              json.dumps({"iteration": step, "val_loss": value}))
    write(out / "logging_20261101_000000.csv", "iter, train_loss, val_loss\n")
    if manifest is not None:
        write(out / "run_manifest.json", json.dumps(manifest))


def manifest(out: Path, job: str, batch: int = 2560, seed: int = 42) -> dict:
    return {"run": {"job_id": job, "output_dir": str(out)},
            "batch": {"effective_global_batch": batch}, "seed": {"seed": seed}}


def scene(tmp: Path):
    repo = tmp / "base" / "checkout"
    configs = make_configs(repo)
    logs = repo / "workflows" / "slurm-logs"
    base = tmp / "base"

    # Named by its config; no manifest at all (the old generation).
    cmp_run = base / "runs_c" / "compounds" / "bert-output" / "compounds-small-lr1e3"
    bert_run(cmp_run, {1000: 0.9, 2000: 0.5, 3000: 0.6})

    # Launcher-named after the config; tied by the job log.
    mnl = base / "train_m" / "molecule_nat_lang" / "gpt2-output-grid" / "gpt2_small_1500_fixedval"
    gpt2_run(mnl, {500: 0.70, 1000: 0.58, 1500: 0.586}, manifest(mnl, "11"))
    write(logs / "mc-molnl-11.out",
          f"config: {PKG}/molecule_nat_lang/gpt2_small_1500_fixedval.py\n")

    # genome, launcher-named after a subset, seed 45: kept.
    gen = base / "genome_runs" / "gpt2-small-mammal_centered-ep9"
    gpt2_run(gen, {100: 1.2, 200: 1.1}, manifest(gen, "12", seed=45))
    write(logs / "mc-gen-12.out",
          f"Overriding config with {PKG}/genome_sequence/gpt2_small_subset.py:\n")

    # A probe whose config says 2,560 but which ran at 640: left out.
    probe = base / "probes" / "A-head-m42"
    bert_run(probe, {}, manifest(probe, "13", batch=640))
    write(logs / "mc-probe-13.out", f"config: {PKG}/compounds/bert_small_lr1e3.py\n")

    # Another batch, another seed, and a run nothing names.
    bert_run(base / "runs_r" / "rna" / "bert-output" / "rna-small-b256-lr1e4", {100: 3.0})
    bert_run(base / "runs_r" / "rna" / "bert-output" / "rna-small-lr3e4-s17", {100: 3.0})
    bert_run(base / "runs_r" / "loose-run", {100: 3.0})

    # The aborted attempt moved aside: its manifest names the directory still in use.
    aside = base / "runs_c" / "compounds" / "bert-output-aborted" / "compounds-small-lr1e3"
    bert_run(aside, {1000: 0.9}, manifest(cmp_run, "14"))

    ladder = write(tmp / "ladder.tsv", """\
        # adopted runs
        modality\tarch\tsize\trun\ton_ladder\tsource\tnote
        molecule_nat_lang\tgpt2\tsmall\tgpt2_small_1500_fixedval\tyes\tx\t
        genome_sequence\tgpt2\tsmall\tgpt2-small-mammal_centered-ep9\tyes\tx\t
        compounds\tbert\tsmall\tcompounds-small-lr1e3\tno\tx\t
    """)
    return repo, configs, base, ladder


def run_scene(tmp: Path):
    repo, configs, base, ladder = scene(tmp)
    runs, logs = b.walk([base], 6)
    result = b.build(runs, logs, b.load_configs(configs, repo), 2560, {"genome_sequence"},
                     b.read_ladder(ladder))
    return result, base


def test_the_rows_are_the_runs_at_2560_and_seed_42_and_genome_at_any_seed(tmp_path):
    result, base = run_scene(tmp_path)
    by_arm = {r["arm"]: r for r in result.rows}
    assert set(by_arm) == {"compounds-small-lr1e3", "gpt2_small_1500_fixedval",
                           "gpt2-small-mammal_centered-ep9"}
    assert result.off_batch == 1 and result.off_seed == 1
    assert [p.split(" ")[0] for p in result.ran_otherwise] == [
        os.path.realpath(base / "probes" / "A-head-m42")]
    assert result.unlinked == [os.path.realpath(base / "runs_r" / "loose-run")]
    assert result.elsewhere == [os.path.realpath(
        base / "runs_c" / "compounds" / "bert-output-aborted" / "compounds-small-lr1e3")]


def test_links_and_roots(tmp_path):
    result, base = run_scene(tmp_path)
    by_arm = {r["arm"]: r for r in result.rows}
    cmp_row = by_arm["compounds-small-lr1e3"]
    assert cmp_row["link"] == "config_path"
    assert cmp_row["root"] == os.path.realpath(base / "runs_c")
    mnl = by_arm["gpt2_small_1500_fixedval"]
    assert mnl["link"] == "job_log"
    assert mnl["config"] == f"{PKG}/molecule_nat_lang/gpt2_small_1500_fixedval.py"
    assert mnl["root"] == os.path.realpath(base / "train_m")
    gen = by_arm["gpt2-small-mammal_centered-ep9"]
    assert gen["root"] == os.path.realpath(base / "genome_runs")
    assert gen["run_seed"] == 45 and gen["seed"] == 42


def test_adopted_checkpoint_metric_and_mark(tmp_path):
    result, _ = run_scene(tmp_path)
    by_arm = {r["arm"]: r for r in result.rows}
    cmp_row = by_arm["compounds-small-lr1e3"]
    assert (cmp_row["checkpoint"], cmp_row["step"], cmp_row["metric"]) == \
        ("checkpoint-2000", 2000, "eval_loss_mask")
    assert cmp_row["adopted"] == "no"  # on_ladder is "no" for that rung
    mnl = by_arm["gpt2_small_1500_fixedval"]
    assert (mnl["checkpoint"], mnl["metric"], mnl["metric_value"]) == \
        ("checkpoint-1000", "val_loss", "0.58")
    assert mnl["adopted"] == "yes"
    assert by_arm["gpt2-small-mammal_centered-ep9"]["adopted"] == "yes"


def test_settings_are_the_configs_own_and_empty_when_not_written(tmp_path):
    result, _ = run_scene(tmp_path)
    by_arm = {r["arm"]: r for r in result.rows}
    cmp_row = by_arm["compounds-small-lr1e3"]
    assert (cmp_row["batch_size"], cmp_row["gradient_accumulation_steps"],
            cmp_row["expected_global_batch"], cmp_row["steps"], cmp_row["warmup"],
            cmp_row["eval_interval"], cmp_row["save_interval"], cmp_row["seed"]) == \
        (160, 4, 2560, 30000, 3000, 100, 1000, 42)
    assert cmp_row["degenerate_loss_threshold"] is None
    mnl = by_arm["gpt2_small_1500_fixedval"]
    # Inherited from the base it star-imports, and computed for the selection only.
    assert (mnl["batch_size"], mnl["steps"], mnl["eval_interval"]) == (64, 1500, 25)
    assert mnl["expected_global_batch"] is None and mnl["seed"] is None
    assert mnl["warmup"] is None


def test_a_run_without_a_checkpoint_says_why(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    assert b.no_checkpoint_reason("bert", out) == "no checkpoint directory"
    write(out / "checkpoint-5" / "training_args.json", json.dumps({"best_val_loss": 1.0}))
    assert "val_loss" in b.no_checkpoint_reason("gpt2", out)


def test_every_config_in_the_tree_is_read():
    configs = b.load_configs()
    assert configs
    frameworks = {c.framework for c in configs.values()}
    assert frameworks == {"bert", "gpt2"}


def test_the_file_is_named_for_the_batch_and_the_day_in_jst():
    import datetime as dt

    late_utc = dt.datetime(2026, 12, 11, 16, 0, tzinfo=dt.timezone.utc)
    assert b.out_name(2560, late_utc) == "rt1-batch2560-arm-outputs-2026-12-12.tsv"


def test_diagnostic_is_judged_on_the_run_name_not_on_bert_output(tmp_path):
    result, _ = run_scene(tmp_path)
    assert all(r["diagnostic"] == "no" for r in result.rows)
