"""Where every batch-size-grid arm writes, and which checkpoint it adopts, as one TSV.

A grid config names only the back half of its output directory. The front half is
MODEL_OUTPUT_ROOT, which the submitter exports at launch time and which is not written
in the config, so the directory an arm actually wrote to cannot be read off the
repository alone. This finds it, and reads from what the run wrote which checkpoint the
arm adopts, so that an arm's output can be pointed at without asking anyone where it
was launched from.

    batch_sweep_arm_outputs.py --out-dir <dir> [--search <dir> ...] [--depth 2]

It writes ``rt1-batch-sweep-arm-outputs-<YYYY-MM-DD>.tsv`` under --out-dir, dated by
the day it was run (JST), one row per arm. Run it again and the table is the state of
that moment: nothing about the grids is written into this file.

What is an arm. Every file under ``molcrawl/tasks/pretrain/configs/<modality>/``
whose name has the grid's shape, ``<bert|gpt2>_<size>_b<batch>_lr<rate>[_<variant>].py``
-- the four grids' generators all write that shape, and nothing else in the config tree
has it. No modality, size, batch or count is listed here, so an arm added to any grid,
or a grid added for another modality, is in the next run's table without an edit.

Where it writes. The config is read with ``ast`` -- importing one builds tokenizers
and touches the data tree -- following its star-import of a base config, and the
assignment of ``model_path`` (BERT) or ``out_dir`` (GPT-2) is evaluated with the real
``molcrawl.core.paths`` helpers and with MODEL_OUTPUT_ROOT replaced by a placeholder.
What follows the placeholder is the back half.

Which root. Every directory down to --depth levels under each --search directory
(default: the directory the repository checkout sits in, which holds the main checkout,
its worktrees and the run trees beside them) is a candidate root, and an arm's root is
every candidate under which its back half exists as a directory. Two candidates that
are the same directory through a symlink count once. The roots are then counted from
the rows, so the number of roots is a result of the search, not an input to it.

Which arms are in the table. An arm whose output directory exists, finished or still
running. A config whose directory exists under no candidate root is left out -- it has
not been launched, or it was launched under a root outside the search -- and is listed
on stdout so the two cases can be told apart by someone who knows which arms were
submitted.

The adopted checkpoint is the one whose judged metric is lowest, among the checkpoints
the run still holds; for a running arm, the lowest so far.

    bert   eval_loss_mask. The history is the ``log_history`` of the newest checkpoint's
           ``trainer_state.json``, which the HF Trainer carries over a resume, so one
           file is the whole history up to that checkpoint. Each held checkpoint takes
           the value logged at its own step.
    gpt2   val_loss. nanoGPT writes the value into each checkpoint's
           ``training_args.json`` at full precision; the ``logging_*.csv`` files (one
           per segment) are the history, rounded to four places, and are named in the
           table but not used to choose -- rounding makes ties that are not ties.

Read-only over the runs: it writes one TSV and launches nothing.
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from report_tsv import JST, stamp, write_tsv  # noqa: E402

CONFIGS = REPO / "molcrawl" / "tasks" / "pretrain" / "configs"

#: The shape every grid generator gives an arm's config file name.
ARM_NAME = re.compile(
    r"^(?P<framework>bert|gpt2)_(?P<size>[a-z]+)_b(?P<batch>\d+)"
    r"_lr(?P<lr>\d+(?:p\d+)?e\d+)(?:_(?P<variant>[A-Za-z0-9]+))?\.py$"
)

#: What each framework's arm is judged on (the 2026-11-20 directives).
JUDGED = {"bert": "eval_loss_mask", "gpt2": "val_loss"}

#: The assignment that names an arm's output directory, per framework.
OUTPUT_KEY = {"bert": "model_path", "gpt2": "out_dir"}

#: Stands in for MODEL_OUTPUT_ROOT while a config's output path is evaluated.
ROOT_TOKEN = "/@MODEL_OUTPUT_ROOT@"

#: A directory name that looks like a grid arm's output, for the unclaimed check.
ARM_DIR = re.compile(r"-b\d+-lr\d")

CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")

SIZE_ORDER = {"small": 0, "medium": 1, "large": 2, "xl": 3}

COLUMNS = [
    "modality", "framework", "size", "batch", "lr", "arm", "config", "root",
    "output_dir", "checkpoint", "step", "metric", "metric_value", "history_file",
    "other_locations",
]


# --------------------------------------------------------------------------- configs


class Unresolved(Exception):
    """An expression this reader does not evaluate."""


def lr_from_slug(slug: str) -> float:
    """``1p11e4`` -> 1.11e-4. The grids write the exponent's sign implicitly."""
    mantissa, exponent = slug.split("e")
    return float(f"{mantissa.replace('p', '.')}e-{exponent}")


def _dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    raise Unresolved(ast.dump(node))


def _paths_module():
    import molcrawl.core.paths as paths

    return paths


def _call_path_helper(name: str, args):
    """Call the real ``molcrawl.core.paths`` helper with the root replaced."""
    paths = _paths_module()
    helper = getattr(paths, name, None)
    if helper is None or not callable(helper):
        raise Unresolved(name)
    saved = paths.MODEL_OUTPUT_ROOT
    paths.MODEL_OUTPUT_ROOT = ROOT_TOKEN
    try:
        return helper(*args)
    finally:
        paths.MODEL_OUTPUT_ROOT = saved


def evaluate(node, ns: dict):
    """The value of the expressions a config uses to name its output and its rate."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in ns:
            return ns[node.id]
        raise Unresolved(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = evaluate(node.operand, ns)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = evaluate(node.left, ns), evaluate(node.right, ns)
        ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
               ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}
        for op, fn in ops.items():
            if isinstance(node.op, op):
                return fn(left, right)
        raise Unresolved(ast.dump(node.op))
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.FormattedValue):
                if value.format_spec is not None:
                    raise Unresolved("format spec")
                parts.append(str(evaluate(value.value, ns)))
            else:
                parts.append(str(evaluate(value, ns)))
        return "".join(parts)
    if isinstance(node, ast.Subscript):
        # os.environ["MODEL_OUTPUT_ROOT"]
        if _dotted(node.value).endswith("environ"):
            key = evaluate(node.slice, ns)
            if key == "MODEL_OUTPUT_ROOT":
                return ROOT_TOKEN
        raise Unresolved("subscript")
    if isinstance(node, ast.Call):
        if node.keywords:
            raise Unresolved("keyword arguments")
        name = _dotted(node.func)
        if name.endswith("environ.get"):
            key = evaluate(node.args[0], ns)
            if key == "MODEL_OUTPUT_ROOT":
                return ROOT_TOKEN
            if len(node.args) > 1:
                return evaluate(node.args[1], ns)
            raise Unresolved(f"environment variable {key}")
        args = [evaluate(a, ns) for a in node.args]
        if name.endswith("path.join"):
            return os.path.join(*args)
        if name in ("float", "int", "str"):
            return {"float": float, "int": int, "str": str}[name](*args)
        if name.startswith("get_") and name.endswith("_path"):
            return _call_path_helper(name, args)
        raise Unresolved(name)
    raise Unresolved(type(node).__name__)


def _module_file(module: str, configs: Path) -> Path | None:
    parts = (module or "").split(".")
    if "configs" not in parts:
        return None
    return configs.joinpath(*parts[parts.index("configs") + 1:]).with_suffix(".py")


def read_config(path: Path, configs: Path = CONFIGS, _seen=None) -> dict:
    """The top-level assignments of a config that can be evaluated, in file order.

    A star-import of another config is read in place, so an arm's own assignments
    override its base's. An assignment that cannot be evaluated removes the name,
    so a base's value is never reported for an arm that replaced it.
    """
    seen = _seen if _seen is not None else set()
    if path in seen or not path.exists():
        return {}
    seen.add(path)
    ns: dict = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            base = _module_file(node.module, configs)
            if base is not None:
                ns.update(read_config(base, configs, seen))
            continue
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.value is not None:
            targets, value_node = [node.target.id], node.value
        else:
            continue
        try:
            value = evaluate(value_node, ns)
        except Exception:  # noqa: BLE001 -- anything not evaluable is "not known"
            for name in targets:
                ns.pop(name, None)
            continue
        for name in targets:
            ns[name] = value
    return ns


@dataclass
class Arm:
    modality: str
    framework: str
    size: str
    batch: int
    lr: float
    config: str  # repository-relative
    rel: str | None  # the output directory below MODEL_OUTPUT_ROOT
    problem: str = ""
    locations: list = field(default_factory=list)  # [(root, output_dir)], real paths

    @property
    def name(self) -> str:
        return Path(self.config).stem


def discover_arms(configs: Path = CONFIGS, repo: Path = REPO) -> list[Arm]:
    arms = []
    for path in sorted(configs.glob("*/*.py")):
        match = ARM_NAME.match(path.name)
        if not match:
            continue
        framework = match["framework"]
        ns = read_config(path, configs)
        problems = []
        out = ns.get(OUTPUT_KEY[framework])
        rel = None
        if not isinstance(out, str):
            problems.append(f"{OUTPUT_KEY[framework]} could not be evaluated")
        elif not out.startswith(ROOT_TOKEN + "/"):
            problems.append(f"{OUTPUT_KEY[framework]} is not under MODEL_OUTPUT_ROOT: {out}")
        else:
            rel = os.path.normpath(out[len(ROOT_TOKEN) + 1:])
        lr = ns.get("learning_rate")
        if not isinstance(lr, (int, float)):
            lr = lr_from_slug(match["lr"])
            problems.append("learning_rate not read from the config; taken from the name")
        batch = int(match["batch"])
        declared = ns.get("expected_global_batch")
        if isinstance(declared, int) and declared != batch:
            problems.append(f"name says batch {batch}, expected_global_batch is {declared}")
        try:
            shown = str(path.relative_to(repo))
        except ValueError:
            shown = str(path)
        arms.append(Arm(path.parent.name, framework, match["size"], batch, float(lr),
                        shown, rel, "; ".join(problems)))
    return arms


# ----------------------------------------------------------------------------- roots


def candidate_roots(bases, depth: int) -> list[Path]:
    """Every directory from each base down to ``depth`` levels below it."""
    out, frontier = [], [Path(b) for b in bases]
    for level in range(depth + 1):
        out.extend(frontier)
        if level == depth:
            break
        below = []
        for directory in frontier:
            try:
                with os.scandir(directory) as entries:
                    below.extend(Path(e.path) for e in entries if e.is_dir())
            except OSError:
                continue
        frontier = below
    return out


def _manifest_dir(output_dir: Path) -> str | None:
    """The output directory the run recorded for itself, if it wrote a manifest."""
    try:
        run = json.loads((output_dir / "run_manifest.json").read_text())["run"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    got = run.get("output_dir") or run.get("out_dir")
    return os.path.realpath(got) if got else None


def locate(arms: list[Arm], candidates: list[Path]) -> None:
    """Fill each arm's ``locations`` with every real directory its back half names."""
    by_first = defaultdict(list)
    for arm in arms:
        if arm.rel:
            by_first[arm.rel.split(os.sep)[0]].append(arm)
    seen = defaultdict(set)
    for candidate in candidates:
        try:
            names = set(os.listdir(candidate))
        except OSError:
            continue
        for first in names & set(by_first):
            for arm in by_first[first]:
                path = candidate / arm.rel
                if not path.is_dir():
                    continue
                real = os.path.realpath(path)
                if real in seen[arm.config]:
                    continue
                seen[arm.config].add(real)
                suffix = os.sep + arm.rel
                root = real[: -len(suffix)] if real.endswith(suffix) else os.path.realpath(candidate)
                arm.locations.append((root, real))
    for arm in arms:
        arm.locations.sort()
        if len(arm.locations) > 1:
            # A copy carries the manifest of the run it was copied from; the run's own
            # directory is the one whose manifest names it.
            own = [loc for loc in arm.locations if _manifest_dir(Path(loc[1])) == loc[1]]
            if len(own) == 1:
                arm.locations.remove(own[0])
                arm.locations.insert(0, own[0])
            else:
                arm.problem = "; ".join(filter(None, [
                    arm.problem, f"{len(arm.locations)} output directories, none singled "
                    "out by its run_manifest.json"]))


def unclaimed_directories(arms: list[Arm]) -> list[str]:
    """Arm-shaped directories beside the found arms that no config here writes to."""
    claimed = {loc[1] for arm in arms for loc in arm.locations}
    parents = {os.path.dirname(loc[1]) for arm in arms for loc in arm.locations}
    out = []
    for parent in sorted(parents):
        try:
            names = os.listdir(parent)
        except OSError:
            continue
        for name in sorted(names):
            path = os.path.join(parent, name)
            if ARM_DIR.search(name) and path not in claimed and os.path.isdir(path):
                out.append(path)
    return out


# ------------------------------------------------------------------------ checkpoints


@dataclass
class Adopted:
    checkpoint: str | None = None
    step: int | None = None
    value: float | None = None
    history: list = field(default_factory=list)


def _checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    try:
        names = os.listdir(output_dir)
    except OSError:
        return []
    found = [(int(m[1]), output_dir / n) for n in names if (m := CHECKPOINT.match(n))]
    return sorted(found)


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def adopt_bert(output_dir: Path, metric: str = JUDGED["bert"]) -> Adopted:
    held = _checkpoints(output_dir)
    state, history = None, None
    for _, path in reversed(held):
        try:
            state = json.loads((path / "trainer_state.json").read_text())
            history = path / "trainer_state.json"
            break
        except (OSError, ValueError):
            continue
    if state is None:
        return Adopted()
    logged = {}
    for entry in state.get("log_history", []):
        if metric in entry and "step" in entry:
            value = _finite(entry[metric])
            if value is not None:
                logged[int(entry["step"])] = value
    scored = [(logged[step], step, path) for step, path in held if step in logged]
    if not scored:
        return Adopted(history=[str(history)])
    value, step, path = min(scored, key=lambda t: (t[0], t[1]))
    return Adopted(path.name, step, value, [str(history)])


def adopt_gpt2(output_dir: Path, metric: str = JUDGED["gpt2"]) -> Adopted:
    scored = []
    for step, path in _checkpoints(output_dir):
        try:
            args = json.loads((path / "training_args.json").read_text())
        except (OSError, ValueError):
            continue
        value = _finite(args.get(metric))
        if value is not None:
            scored.append((value, int(args.get("iteration", step)), path))
    history = [str(p) for p in sorted(output_dir.glob("logging_*.csv"))]
    if not scored:
        return Adopted(history=history)
    value, step, path = min(scored, key=lambda t: (t[0], t[1]))
    return Adopted(path.name, step, value, history)


ADOPT = {"bert": adopt_bert, "gpt2": adopt_gpt2}


# ------------------------------------------------------------------------------ table


def rows_for(arms: list[Arm]) -> list[dict]:
    rows = []
    for arm in arms:
        if not arm.locations:
            continue
        root, output_dir = arm.locations[0]
        adopted = ADOPT[arm.framework](Path(output_dir))
        rows.append({
            "modality": arm.modality, "framework": arm.framework, "size": arm.size,
            "batch": arm.batch, "lr": f"{arm.lr:g}", "arm": arm.name, "config": arm.config,
            "root": root, "output_dir": output_dir, "checkpoint": adopted.checkpoint,
            "step": adopted.step, "metric": JUDGED[arm.framework],
            "metric_value": None if adopted.value is None else repr(adopted.value),
            "history_file": ";".join(adopted.history) or None,
            "other_locations": ";".join(loc[1] for loc in arm.locations[1:]) or None,
        })
    rows.sort(key=lambda r: (r["modality"], r["framework"], SIZE_ORDER.get(r["size"], 99),
                             r["batch"], float(r["lr"]), r["arm"]))
    return rows


def root_summary(rows: list[dict]) -> list[str]:
    """One line per root: how many arms of which modality and framework it holds."""
    per_root = defaultdict(Counter)
    for row in rows:
        per_root[row["root"]][(row["modality"], row["framework"])] += 1
    lines = [f"roots: {len(per_root)}"]
    for root in sorted(per_root):
        held = ", ".join(f"{m} {f} {n}" for (m, f), n in sorted(per_root[root].items()))
        lines.append(f"root {root}: {held}")
    return lines


def out_name(now: _dt.datetime) -> str:
    return f"rt1-batch-sweep-arm-outputs-{now.astimezone(JST).date().isoformat()}.tsv"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="directory the dated TSV is written to")
    ap.add_argument("--search", action="append",
                    help="directory under which output roots are searched for "
                         "(repeatable; default: the directory holding this checkout)")
    ap.add_argument("--depth", type=int, default=2,
                    help="how many levels below each --search directory a root may sit")
    args = ap.parse_args(argv)

    bases = args.search or [str(REPO.parent)]
    arms = discover_arms()
    locate(arms, candidate_roots(bases, args.depth))
    rows = rows_for(arms)
    unclaimed = unclaimed_directories(arms)
    missing = [a for a in arms if a.rel and not a.locations]
    broken = [a for a in arms if a.problem]

    summary = root_summary(rows)
    notes = summary + [
        f"arms with an output directory: {len(rows)} of {len(arms)} grid configs",
        f"grid configs with no output directory under the search: {len(missing)}",
        f"arm-shaped directories that no config here writes to: {len(unclaimed)}",
        f"searched: {', '.join(os.path.realpath(b) for b in bases)} to depth {args.depth}",
    ]
    now = _dt.datetime.now(JST)
    out = Path(args.out_dir) / out_name(now)
    write_tsv(out, COLUMNS, rows, {
        "model": "batch-size grid arms, every modality with grid configs, bert and gpt2",
        "source": "configs molcrawl/tasks/pretrain/configs/*/<bert|gpt2>_<size>_b<batch>_lr<rate>"
                  "[_<variant>].py; checkpoint-*/trainer_state.json (bert) and "
                  "checkpoint-*/training_args.json (gpt2) in each arm's output directory",
        "job": os.environ.get("SLURM_JOB_ID"),
        "generated": stamp("scripts/batch_sweep_arm_outputs.py", now),
        "note": notes,
    })

    print(f"wrote {out} ({len(rows)} rows)")
    for line in notes:
        print(line)
    for arm in missing:
        print(f"no output directory: {arm.config} -> <root>/{arm.rel}")
    for path in unclaimed:
        print(f"unclaimed: {path}")
    for arm in broken:
        print(f"PROBLEM {arm.config}: {arm.problem}", file=sys.stderr)
    unresolved = [a for a in arms if a.rel is None]
    return 1 if unresolved or any("output directories" in a.problem for a in arms) else 0


if __name__ == "__main__":
    raise SystemExit(main())
