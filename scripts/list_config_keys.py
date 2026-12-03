"""List the keys a pretraining config can set, per training entry point.

A config file is not imported: the entry point's configurator ``exec``s it into the
entry point's globals. So which names a config can usefully set is decided by the
entry point, in two ways, and this script finds both by parsing the source:

- **Declared** keys: assigned, with a default, in the block that ends at the
  ``config_keys = [...]`` line. These are the names ``--key=value`` on the command
  line may override (the configurator refuses any other name), and those whose
  default is an ``int`` / ``float`` / ``bool`` / ``str`` are the ones recorded in the
  run's config and manifest.
- **Config-only** keys: read later through ``globals().get("name", ...)``,
  ``globals()["name"]`` or ``"name" in globals()`` without a declaration. A config
  file can set them; the command line cannot.

Any other name a config assigns is executed and then never read.

``--check-configs`` also reads every config under ``molcrawl/tasks/pretrain/configs``,
assigns each to its entry point by file name, and reports the names it sets that
the entry point neither declares nor reads -- assignments that do nothing.

Usage::

    python scripts/list_config_keys.py                 # TSV of every key, per entry point
    python scripts/list_config_keys.py --check-configs # names configs set that nothing reads

Parsing only; nothing is imported or run, so it is safe on the login node.
"""

from __future__ import annotations

import argparse
import builtins
import ast
import collections
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Entry point -> source file. The config file name prefix picks the entry point
# (see entry_point_of_config).
ENTRY_POINTS = {
    "gpt2": "molcrawl/models/gpt2/train.py",
    "bert": "molcrawl/models/bert/main.py",
    "llama": "molcrawl/models/llama/train.py",
    "roberta": "molcrawl/models/roberta/main.py",
    "dnabert2": "molcrawl/models/dnabert2/main.py",
    "esm2": "molcrawl/models/esm2/main.py",
    "chemberta2": "molcrawl/models/chemberta2/main.py",
}
CONFIG_DIR = REPO_ROOT / "molcrawl/tasks/pretrain/configs"


def _find_config_keys_block(tree: ast.Module) -> tuple[list[ast.stmt], int]:
    """The statement list that holds ``config_keys = ...`` and that line's index in it."""
    for node in ast.walk(tree):
        for field in ("body", "orelse"):
            body = getattr(node, field, None)
            if not isinstance(body, list):
                continue
            for i, stmt in enumerate(body):
                if isinstance(stmt, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "config_keys" for t in stmt.targets
                ):
                    return body, i
    raise ValueError("no config_keys assignment")


def _default_kind(value: ast.expr | None) -> str:
    """'recorded' if the default is a literal int/float/bool/str, 'none' for None, else 'other'."""
    if value is None:
        return "other"
    if isinstance(value, ast.Constant):
        if value.value is None:
            return "none"
        if isinstance(value.value, (int, float, bool, str)):
            return "recorded"
    if isinstance(value, ast.UnaryOp) and isinstance(value.operand, ast.Constant):
        return "recorded"
    if isinstance(value, ast.BinOp):  # 5 * 8
        return "recorded"
    return "other"


def _rank(default: str) -> int:
    """Which of two readings of one config-only key states its default best.

    A ``globals().get(name, x)`` gives the default outright; ``"name" in globals()``
    shows the key is optional; ``globals()["name"]`` alone would make it required.
    """
    return {"(required)": 0, "(unset)": 1, "": 0}.get(default, 2)


def scan(path: Path) -> dict[str, dict]:
    """key -> {"how": "declared" | "config-only", "default": source text, "kind": ..., "line": int}."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    body, end = _find_config_keys_block(tree)
    keys: dict[str, dict] = {}
    for stmt in body[:end]:
        targets: list[ast.expr] = []
        value = None
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        for t in targets:
            if isinstance(t, ast.Name) and not t.id.startswith("_") and t.id not in ("config_keys", "config_defaults"):
                keys[t.id] = {
                    "how": "declared",
                    "default": ast.get_source_segment(src, value) or "",
                    "kind": _default_kind(value),
                    "line": stmt.lineno,
                }

    def _is_globals_call(n: ast.AST) -> bool:
        return isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "globals" and not n.args

    for node in ast.walk(tree):
        name, default = None, ""
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "setdefault")
            and _is_globals_call(node.func.value)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            name = node.args[0].value
            default = ast.get_source_segment(src, node.args[1]) if len(node.args) > 1 else "None"
        elif (
            isinstance(node, ast.Subscript)
            and _is_globals_call(node.value)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            name, default = node.slice.value, "(required)"
        elif (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
            and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops)
            and any(_is_globals_call(c) for c in node.comparators)
        ):
            name, default = node.left.value, "(unset)"
        if name and name not in keys:
            keys[name] = {"how": "config-only", "default": default or "", "kind": "config-only", "line": node.lineno}
        elif name and keys[name]["how"] == "config-only" and _rank(default) > _rank(keys[name]["default"]):
            keys[name]["default"] = default

    # Names read as plain variables that nothing in the file binds: they can only
    # arrive through the exec'd config, and the run stops with NameError without one.
    bound: set[str] = set(dir(builtins))
    first_load: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                bound.add(node.id)
            else:
                first_load.setdefault(node.id, node.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            pass
    for name, line in first_load.items():
        if name not in bound and name not in keys and not name.startswith("__"):
            keys[name] = {"how": "config-only", "default": "(required)", "kind": "config-only", "line": line}
    return keys


def entry_point_of_config(path: Path) -> str | None:
    name = path.name
    for ep in ("llama", "roberta", "dnabert2", "esm2", "chemberta2"):
        if name.startswith(ep):
            return ep
    if name.startswith("gpt2"):
        return "gpt2"
    if name.startswith("bert"):
        return "bert"
    return None


def names_set_by_config(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for stmt in tree.body:
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
        for t in targets:
            if isinstance(t, ast.Name) and not t.id.startswith("_"):
                out.add(t.id)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-configs", action="store_true")
    args = ap.parse_args()
    scans = {ep: scan(REPO_ROOT / p) for ep, p in ENTRY_POINTS.items()}

    if not args.check_configs:
        print("entry_point\tkey\thow\tdefault_kind\tdefault\tline")
        for ep, keys in scans.items():
            for k, v in keys.items():
                print(f"{ep}\t{k}\t{v['how']}\t{v['kind']}\t{' '.join(str(v['default']).split())}\t{v['line']}")
        return 0

    unread = collections.defaultdict(list)
    unassigned = []
    for p in sorted(CONFIG_DIR.glob("*/*.py")):
        if p.name == "__init__.py":
            continue
        ep = entry_point_of_config(p)
        if ep is None:
            unassigned.append(p.relative_to(CONFIG_DIR))
            continue
        for name in sorted(names_set_by_config(p) - set(scans[ep])):
            unread[(ep, name)].append(str(p.relative_to(CONFIG_DIR)))
    for (ep, name), files in sorted(unread.items()):
        print(f"{ep}\t{name}\t{len(files)}\t{files[0]}")
    for p in unassigned:
        print(f"unassigned\t{p}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
