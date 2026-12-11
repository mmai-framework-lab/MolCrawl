"""Every arm trained at one effective batch (2,560 by default): its output, its adopted
checkpoint, and the settings its config writes, as one TSV.

The batch-size grids have one config per arm and that config names its own output
directory, so ``batch_sweep_arm_outputs.py`` could start from the configs. The arms at
2,560 do not all work that way. Some configs name their directory; some launchers name
the directory after the config file (molecule_nat_lang); and the genome launchers run
one size config over 21 subsets and name each directory after the subset. So this
starts from the other end, the run directories, and asks each one which config it ran.

    batch2560_arm_outputs.py --out-dir <dir> [--batch 2560] [--search <dir> ...]
        [--depth 6] [--any-seed-modality genome_sequence] [--ladder <tsv>]

It writes ``rt1-batch<N>-arm-outputs-<YYYY-MM-DD>.tsv`` under --out-dir, dated by the
day it was run (JST), one row per arm.

Run directories. Every directory down to --depth levels under each --search directory
(default: the directory the checkout sits in) that holds a ``checkpoint-<step>``
directory, a ``run_manifest.json``, a ``trainer_state.json`` or nanoGPT's
``logging_*.csv``. The walk does not descend into a run directory, a checkpoint,
``slurm-logs``, a dot-directory, ``__pycache__`` or ``site-packages``, and visits a
directory reached through a symlink once.

A run directory whose ``run_manifest.json`` names a different directory that exists is
a copy of that run and is left out (and listed on stdout).

Which config a run ran. Two links, tried in order, and the row says which one held:

    job_log      the job id in ``run_manifest.json`` names a Slurm log
                 ``<name>-<job id>.out`` in a ``slurm-logs`` directory found by the same
                 walk, and the first config path that log prints is the config. Every
                 launcher prints it (``config:``, ``Overriding config with``), so this
                 needs nothing per launcher.
    config_path  the config itself assigns ``model_path`` (BERT) or ``out_dir`` (GPT-2)
                 -- in its own file, not inherited from a base -- and that path, with
                 MODEL_OUTPUT_ROOT as a placeholder, is the tail of the run directory.
                 This covers runs older than the manifest, and runs whose log is gone.

A run linked to neither is not in the table; the run directories with no link are
counted in the TSV's notes and listed on stdout.

Which arms are in the table. Decided by the linked config's values:

    the effective batch is the config's ``expected_global_batch``; a GPT-2 config that
    does not declare one is ``batch_size`` x ``gradient_accumulation_steps`` (nanoGPT's
    global batch does not depend on the GPU count); a BERT config that declares neither
    has no batch in the config at all -- its GPU count is the launcher's -- and only
    then the run's recorded ``batch.effective_global_batch`` decides.
    the seed is 42 in every place it is written: the config's ``seed``, the seed the
    run recorded as asked for (``sources.seed.value``) and the seed it ran with
    (``seed.seed``). A config rewritten to 42 after its run, or a run whose seed was
    set on the command line, is caught by the run's own record. The
    --any-seed-modality modalities (genome_sequence by default) keep every seed.

and a run that recorded another effective batch than its config's is left out: it did
not train at that batch, whatever the config says now (the evaluation-set probes ran
genome and rna configs at 640, for example). These are listed on stdout.

``diagnostic`` is ``yes`` for a run whose directory name matches the pattern
``audit_checkpoint_metric_match.DIAGNOSTIC`` uses for runs that stand behind no result
(smoke tests, throughput probes, aborted runs and the like). The row is kept; the
column lets it be filtered out.

``no_checkpoint_reason`` says why the adopted-checkpoint cells are empty: no
checkpoint directory yet, a BERT history without ``eval_loss_mask`` (runs from before
the position breakdown was logged), or GPT-2 checkpoints whose ``training_args.json``
carries only the running ``best_val_loss`` and not their own ``val_loss`` (nanoGPT
before it wrote that key). Those are not filled from the four-place ``logging_*.csv``,
where rounding makes ties that are not ties.

The adopted checkpoint and its metric are read exactly as in
``batch_sweep_arm_outputs.py``: the held checkpoint with the lowest ``eval_loss_mask``
(BERT) or ``val_loss`` (GPT-2).

``adopted`` marks the run that ``scripts/ladder_runs.tsv`` names, with ``on_ladder``
``yes``, for the modality, framework and size: that file is where the size ladder's
rung -- the one run adopted per modality and size -- is recorded with its source.

The settings columns are the linked config's values, star-imported base included, and
are empty where the config does not write the key; nothing is filled from a default.
The ``run_*`` columns are what the run recorded in ``run_manifest.json``, because a
launcher can override a config on the command line (the genome launchers set the rate,
the step count and the seed that way), and then the config's value is not what ran.

Read-only over the runs: it writes one TSV and launches nothing.
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from audit_checkpoint_metric_match import DIAGNOSTIC  # noqa: E402
from batch_sweep_arm_outputs import (  # noqa: E402
    ADOPT,
    CHECKPOINT,
    CONFIGS,
    JUDGED,
    OUTPUT_KEY,
    ROOT_TOKEN,
    SIZE_ORDER,
    read_config,
    root_summary,
)
from report_tsv import JST, stamp, write_tsv  # noqa: E402

LADDER = REPO / "scripts" / "ladder_runs.tsv"

#: A config file of the two frameworks, and the size it is for.
CONFIG_NAME = re.compile(r"^(?P<framework>bert|gpt2)_(?P<size>[a-z]+)")

#: A config path as a launcher prints it.
CONFIG_IN_LOG = re.compile(r"molcrawl/tasks/pretrain/configs/([A-Za-z0-9_]+)/([A-Za-z0-9_]+)\.py")

#: A Slurm log named ``<job name>-<job id>.out``.
LOG_NAME = re.compile(r"-(\d+)\.out$")

#: How much of a log is searched for the config path. Every launcher prints it in the
#: header; the bound keeps a multi-gigabyte log from being read whole.
LOG_HEAD_BYTES = 4 * 1024 * 1024

PRUNE = {"__pycache__", "site-packages"}

#: The settings columns: column -> the config key per framework.
SETTINGS = [
    ("batch_size", {"bert": "batch_size", "gpt2": "batch_size"}),
    ("gradient_accumulation_steps", {"bert": "gradient_accumulation_steps",
                                     "gpt2": "gradient_accumulation_steps"}),
    ("expected_global_batch", {"bert": "expected_global_batch",
                               "gpt2": "expected_global_batch"}),
    ("steps", {"bert": "max_steps", "gpt2": "max_iters"}),
    ("warmup", {"bert": "warmup_steps", "gpt2": "warmup_iters"}),
    ("eval_interval", {"bert": "log_interval", "gpt2": "eval_interval"}),
    ("save_interval", {"bert": "save_steps", "gpt2": "save_checkpoint_steps"}),
    ("seed", {"bert": "seed", "gpt2": "seed"}),
    ("degenerate_loss_threshold", {"bert": "degenerate_loss_threshold",
                                   "gpt2": "degenerate_loss_threshold"}),
    ("degenerate_grace_steps", {"bert": "degenerate_grace_steps",
                                "gpt2": "degenerate_grace_steps"}),
    ("degenerate_patience", {"bert": "degenerate_patience", "gpt2": "degenerate_patience"}),
]

#: What the run recorded: column -> manifest path per framework.
RUN_FIELDS = [
    ("run_global_batch", {"bert": ("batch", "effective_global_batch"),
                          "gpt2": ("batch", "effective_global_batch")}),
    ("run_seed", {"bert": ("seed", "seed"), "gpt2": ("seed", "seed")}),
    ("run_lr", {"bert": ("schedule", "learning_rate"), "gpt2": ("schedule", "learning_rate")}),
    ("run_steps", {"bert": ("schedule", "max_steps"), "gpt2": ("schedule", "max_iters")}),
]

COLUMNS = (
    ["modality", "framework", "size", "lr", "arm", "config", "link", "root", "output_dir",
     "checkpoint", "step", "metric", "metric_value", "history_file", "adopted",
     "diagnostic", "no_checkpoint_reason"]
    + [name for name, _ in SETTINGS]
    + [name for name, _ in RUN_FIELDS]
)


# ------------------------------------------------------------------------------ walk


@dataclass
class Run:
    path: str  # real path
    manifest: dict | None


def _is_run(names: set, subdirs: list) -> bool:
    if any(CHECKPOINT.match(d) for d in subdirs):
        return True
    if names & {"run_manifest.json", "trainer_state.json"}:
        return True
    return any(n.startswith("logging_") and n.endswith(".csv") for n in names)


def _read_manifest(directory: str) -> dict | None:
    try:
        data = json.loads(Path(directory, "run_manifest.json").read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def walk(bases, depth: int):
    """(run directories, {job id: log path}) under the bases."""
    runs, logs, seen = [], {}, set()
    stack = [(str(b), 0) for b in bases]
    while stack:
        directory, level = stack.pop()
        real = os.path.realpath(directory)
        if real in seen:
            continue
        seen.add(real)
        try:
            with os.scandir(real) as entries:
                entries = list(entries)
        except OSError:
            continue
        names = {e.name for e in entries}
        subdirs = []
        for e in entries:
            try:
                if e.is_dir():
                    subdirs.append(e.name)
            except OSError:
                continue
        if os.path.basename(real) == "slurm-logs":
            for name in names:
                match = LOG_NAME.search(name)
                if match:
                    logs.setdefault(match[1], os.path.join(real, name))
            continue
        if _is_run(names, subdirs):
            runs.append(Run(real, _read_manifest(real)))
            continue
        if level >= depth:
            continue
        for name in subdirs:
            if name.startswith(".") or CHECKPOINT.match(name):
                continue
            if name in PRUNE:
                continue
            stack.append((os.path.join(real, name), level + 1))
    runs.sort(key=lambda r: r.path)
    return runs, logs


def _dig(data, *keys):
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def recorded_dir(manifest: dict | None) -> str | None:
    got = _dig(manifest, "run", "output_dir") or _dig(manifest, "run", "out_dir")
    return os.path.realpath(got) if got else None


def is_elsewhere(run: Run) -> bool:
    """The manifest names another directory that exists: this one is a copy of it."""
    other = recorded_dir(run.manifest)
    return bool(other) and other != run.path and os.path.isdir(other)


# --------------------------------------------------------------------------- configs


@dataclass
class Config:
    path: Path
    modality: str
    framework: str
    size: str
    values: dict
    own_rel: str | None = None  # the output path the file itself assigns, below the root
    shown: str = ""


def _assigns_itself(path: Path, key: str) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else \
            [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == key for t in targets):
            return True
    return False


def load_configs(configs: Path = CONFIGS, repo: Path = REPO) -> dict[str, Config]:
    """Every BERT and GPT-2 config, keyed by its repository-relative path."""
    out = {}
    for path in sorted(configs.glob("*/*.py")):
        match = CONFIG_NAME.match(path.name)
        if not match:
            continue
        framework = match["framework"]
        values = read_config(path, configs)
        key = OUTPUT_KEY[framework]
        own = None
        target = values.get(key)
        if isinstance(target, str) and target.startswith(ROOT_TOKEN + "/") \
                and _assigns_itself(path, key):
            own = os.path.normpath(target[len(ROOT_TOKEN) + 1:])
        try:
            shown = str(path.relative_to(repo))
        except ValueError:
            shown = str(path)
        out[shown] = Config(path, path.parent.name, framework, match["size"], values, own,
                            shown)
    return out


def config_from_log(log: str, configs: dict[str, Config]) -> str | None:
    """The first config the log names that is still in the tree."""
    try:
        with open(log, "rb") as handle:
            head = handle.read(LOG_HEAD_BYTES).decode("utf-8", "replace")
    except OSError:
        return None
    for match in CONFIG_IN_LOG.finditer(head):
        shown = f"molcrawl/tasks/pretrain/configs/{match[1]}/{match[2]}.py"
        if shown in configs:
            return shown
    return None


def link(run: Run, logs: dict, configs: dict[str, Config], by_tail: dict):
    """(config key, how it was linked) for a run, or (None, None)."""
    job = _dig(run.manifest, "run", "job_id")
    if job is not None and str(job) in logs:
        found = config_from_log(logs[str(job)], configs)
        if found:
            return found, "job_log"
    parts = run.path.split(os.sep)
    for n in range(1, len(parts)):
        tail = os.sep.join(parts[-n:])
        if tail in by_tail and len(by_tail[tail]) == 1:
            return by_tail[tail][0], "config_path"
    return None, None


def root_of(run_path: str, config: Config) -> str:
    """The directory MODEL_OUTPUT_ROOT stood for.

    When the config names the directory, everything before that name. When a launcher
    named it, everything before the modality's own directory if the path has one (the
    layout ``get_*_output_path`` builds), else the run's parent.
    """
    if config.own_rel and run_path.endswith(os.sep + config.own_rel):
        return run_path[: -len(config.own_rel) - 1]
    parts = run_path.split(os.sep)
    if config.modality in parts[:-1]:
        cut = len(parts) - 1 - parts[:-1][::-1].index(config.modality) - 1
        return os.sep.join(parts[:cut])
    return os.path.dirname(run_path)


def effective_batch(config: Config, manifest: dict | None):
    """(batch, where it came from)."""
    values = config.values
    declared = values.get("expected_global_batch")
    if isinstance(declared, int):
        return declared, "config"
    micro, accum = values.get("batch_size"), values.get("gradient_accumulation_steps")
    if config.framework == "gpt2" and isinstance(micro, int) and isinstance(accum, int):
        return micro * accum, "config"
    recorded = _dig(manifest, "batch", "effective_global_batch")
    return (recorded, "run") if isinstance(recorded, int) else (None, None)


def seeds_of(config: Config, manifest: dict | None) -> set:
    """Every seed written for this run: the config's, the one the run was asked for,
    and the one it ran with."""
    found = [config.values.get("seed"), _dig(manifest, "sources", "seed", "value"),
             _dig(manifest, "seed", "seed")]
    return {s for s in found if isinstance(s, int) and not isinstance(s, bool)}


def no_checkpoint_reason(framework: str, output_dir: Path) -> str:
    held = [n for n in os.listdir(output_dir) if CHECKPOINT.match(n)] \
        if output_dir.is_dir() else []
    if not held:
        return "no checkpoint directory"
    if framework == "bert":
        if not any((output_dir / n / "trainer_state.json").is_file() for n in held):
            return "no trainer_state.json in any checkpoint"
        return f"history has no {JUDGED['bert']} at a held checkpoint"
    return f"no checkpoint's training_args.json carries {JUDGED['gpt2']}"


def read_ladder(path: Path) -> set:
    """{(modality, framework, size, run)} for every rung on the ladder."""
    rungs = set()
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return rungs
    lines = [line for line in lines if line and not line.startswith("#")]
    header = lines[0].split("\t") if lines else []
    for line in lines[1:]:
        row = dict(zip(header, line.split("\t")))
        if row.get("on_ladder") == "yes":
            size = "xl" if row.get("size") == "ex-large" else row.get("size")
            rungs.add((row.get("modality"), row.get("arch"), size, row.get("run")))
    return rungs


# ------------------------------------------------------------------------------ table


def _cell(value):
    if value is None or isinstance(value, bool):
        return None if value is None else str(value)
    if isinstance(value, (int, float, str)):
        return value
    return None


@dataclass
class Result:
    rows: list = field(default_factory=list)
    unlinked: list = field(default_factory=list)
    elsewhere: list = field(default_factory=list)
    off_batch: int = 0
    off_seed: int = 0
    ran_otherwise: list = field(default_factory=list)
    unknown: list = field(default_factory=list)


def build(runs, logs, configs, batch: int, any_seed: set, rungs: set) -> Result:
    by_tail: dict = {}
    for key, config in configs.items():
        if config.own_rel:
            by_tail.setdefault(config.own_rel, []).append(key)
    result = Result()
    for run in runs:
        if is_elsewhere(run):
            result.elsewhere.append(run.path)
            continue
        key, how = link(run, logs, configs, by_tail)
        if key is None:
            result.unlinked.append(run.path)
            continue
        config = configs[key]
        got, _ = effective_batch(config, run.manifest)
        if got is None:
            result.unknown.append(run.path)
            continue
        if got != batch:
            result.off_batch += 1
            continue
        recorded = _dig(run.manifest, "batch", "effective_global_batch")
        if isinstance(recorded, int) and recorded != batch:
            result.ran_otherwise.append(f"{run.path} (ran at {recorded})")
            continue
        if config.modality not in any_seed and seeds_of(config, run.manifest) - {42}:
            result.off_seed += 1
            continue
        adopted = ADOPT[config.framework](Path(run.path))
        name = os.path.basename(run.path)
        row = {
            "modality": config.modality, "framework": config.framework, "size": config.size,
            "lr": _cell(config.values.get("learning_rate")), "arm": name,
            "config": config.shown, "link": how, "root": root_of(run.path, config),
            "output_dir": run.path, "checkpoint": adopted.checkpoint, "step": adopted.step,
            "metric": JUDGED[config.framework],
            "metric_value": None if adopted.value is None else repr(adopted.value),
            "history_file": ";".join(adopted.history) or None,
            "adopted": "yes" if (config.modality, config.framework, config.size, name)
            in rungs else "no",
        }
        # On the run's own name, as the audit applies it: on the whole path "tput"
        # would match every "bert-output".
        row["diagnostic"] = "yes" if DIAGNOSTIC.search(name) else "no"
        row["no_checkpoint_reason"] = None if adopted.checkpoint else \
            no_checkpoint_reason(config.framework, Path(run.path))
        for column, keys in SETTINGS:
            row[column] = _cell(config.values.get(keys[config.framework]))
        for column, path in RUN_FIELDS:
            row[column] = _cell(_dig(run.manifest, *path[config.framework]))
        result.rows.append(row)
    result.rows.sort(key=lambda r: (r["modality"], r["framework"],
                                    SIZE_ORDER.get(r["size"], 99), r["arm"]))
    return result


def out_name(batch: int, now: _dt.datetime) -> str:
    return f"rt1-batch{batch}-arm-outputs-{now.astimezone(JST).date().isoformat()}.tsv"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="directory the dated TSV is written to")
    ap.add_argument("--batch", type=int, default=2560, help="the effective batch to list")
    ap.add_argument("--search", action="append",
                    help="directory walked for run directories and Slurm logs "
                         "(repeatable; default: the directory holding this checkout)")
    ap.add_argument("--depth", type=int, default=6,
                    help="how many levels below a --search directory a run may sit")
    ap.add_argument("--any-seed-modality", action="append",
                    help="a modality whose arms are kept at every seed "
                         "(repeatable; default: genome_sequence)")
    ap.add_argument("--ladder", default=str(LADDER),
                    help="the TSV naming each modality and size's adopted run")
    args = ap.parse_args(argv)

    bases = args.search or [str(REPO.parent)]
    any_seed = set(args.any_seed_modality or ["genome_sequence"])
    configs = load_configs()
    runs, logs = walk(bases, args.depth)
    rungs = read_ladder(Path(args.ladder))
    result = build(runs, logs, configs, args.batch, any_seed, rungs)
    rows = result.rows

    marked = {(r["modality"], r["framework"], r["size"], r["arm"]) for r in rows
              if r["adopted"] == "yes"}
    missing_rungs = sorted(rungs - marked)
    notes = root_summary(rows) + [
        f"arms: {len(rows)}; run directories walked: {len(runs)}; Slurm logs indexed: "
        f"{len(logs)}",
        f"left out: {result.off_batch} whose config is at another batch, "
        f"{len(result.ran_otherwise)} that recorded another batch than the config's, "
        f"{result.off_seed} with a seed other than 42, {len(result.unknown)} whose batch "
        f"neither config nor run states, {len(result.unlinked)} linked to no config, "
        f"{len(result.elsewhere)} whose run_manifest.json names another existing "
        "directory (moved aside or copied)",
        f"diagnostic: {sum(r['diagnostic'] == 'yes' for r in rows)} rows; no adopted "
        f"checkpoint: {sum(not r['checkpoint'] for r in rows)} rows",
        "seed kept at every value in: " + ", ".join(sorted(any_seed)),
        f"adopted: {len(marked)} rows marked from {args.ladder}; "
        f"{len(missing_rungs)} rungs not among the rows",
        f"searched: {', '.join(os.path.realpath(b) for b in bases)} to depth {args.depth}",
    ]
    now = _dt.datetime.now(JST)
    out = Path(args.out_dir) / out_name(args.batch, now)
    write_tsv(out, COLUMNS, rows, {
        "model": f"arms at effective batch {args.batch}, every modality with BERT or "
                 "GPT-2 configs",
        "source": "run directories with their run_manifest.json and Slurm logs; the "
                  "linked config under molcrawl/tasks/pretrain/configs; "
                  "checkpoint-*/trainer_state.json (bert), checkpoint-*/training_args.json "
                  "(gpt2)",
        "job": os.environ.get("SLURM_JOB_ID"),
        "generated": stamp("scripts/batch2560_arm_outputs.py", now),
        "note": notes,
    })

    print(f"wrote {out} ({len(rows)} rows)")
    for line in notes:
        print(line)
    for rung in missing_rungs:
        print("rung not among the rows: " + " ".join(rung))
    for path in result.unknown:
        print(f"batch unknown: {path}")
    for path in result.unlinked:
        print(f"no config: {path}")
    for path in result.ran_otherwise:
        print(f"recorded another batch: {path}")
    for path in result.elsewhere:
        print(f"named elsewhere: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
