"""Rebuild the [GRID] summary rows of the parameter-history artifact from a git commit.

Reads config sources with `git show <rev>:path` and parses them with ast; nothing is imported
or executed. Usage: python -I scripts/param_history_grid_rows.py <repo> <rev> <out.json>
"""
import ast
import json
import re
import subprocess
import sys

REPO, REV, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ROOT = "molcrawl/tasks/pretrain/configs/"
MOD = {"protein_sequence": "protein", "rna": "rna", "molecule_nat_lang": "molnl", "compounds": "compounds"}
TRACK = ["learning_rate", "batch_size", "gradient_accumulation_steps", "expected_global_batch", "max_steps", "max_iters",
         "lr_decay_iters", "warmup_steps", "warmup_iters", "min_lr", "lr_scheduler_type", "log_interval", "eval_interval",
         "save_steps", "save_checkpoint_steps", "seed", "dtype", "bf16", "early_stopping", "max_grad_norm", "stop_at_step",
         "metric_for_best_model", "judge_on"]


def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, check=True).stdout


FILES = [p[len(ROOT):] for p in git("ls-tree", "-r", "--name-only", REV, ROOT).split() if p.endswith(".py")]
_cache = {}


def parse(rel):
    if rel in _cache:
        return _cache[rel]
    src = git("show", f"{REV}:{ROOT}{rel}")
    tree = ast.parse(src)
    vals, parents = {}, []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("molcrawl.tasks.pretrain.configs.") \
                and any(a.name == "*" for a in node.names):
            parent = node.module[len("molcrawl.tasks.pretrain.configs."):].replace(".", "/") + ".py"
            pv, pp = parse(parent)
            vals.update(pv)
            parents += pp + [parent]
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            vals[node.targets[0].id] = ast.get_source_segment(src, node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            vals[node.target.id] = ast.get_source_segment(src, node.value)
    _cache[rel] = (vals, parents)
    return _cache[rel]


def num(s):
    try:
        v = ast.literal_eval(s)
    except Exception:
        return None
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def fmt(v):
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def summarize(files, base, numeric):
    per = [parse(f)[0] for f in files]
    varies, const = [], []
    bvals = parse(base)[0]
    for k in TRACK:
        raw = [p.get(k) for p in per]
        if all(r is None for r in raw) and k not in bvals:
            continue
        if len(set(raw)) > 1:
            if numeric and all(num(r) is not None for r in raw):
                ds = sorted({num(r) for r in raw})
                shown = [fmt(x) for x in ds]
            else:
                ds = sorted({("(unset)" if r is None else r) for r in raw})
                shown = ds
            if len(ds) > 3:
                varies.append(f"{k}: {len(ds)} distinct: {shown[0]} .. {shown[-1]} ({', '.join(shown)})")
            else:
                varies.append(f"{k}: {', '.join(sorted(shown))}")
        else:
            g = raw[0]
            b = bvals.get(k)
            if g is not None and g != b:
                const.append(f"{k}: {g} (base {'(unset)' if b is None else b})")
    return varies, const


def grids():
    out = []
    for rel in FILES:
        m = re.match(r"(protein_sequence|rna|molecule_nat_lang|compounds)/(bert|gpt2)_(small|medium|large|xl)_b\d+_lr[0-9p]+e\d+\.py$", rel)
        if m:
            out.append((m.group(1), m.group(2), m.group(3), rel))
    keys = sorted({(a, b, c) for a, b, c, _ in out})
    rows = []
    for mod, arch, size in keys:
        fs = sorted(r for a, b, c, r in out if (a, b, c) == (mod, arch, size))
        base = f"{mod}/{arch}_{size}.py"
        varies, const = summarize(fs, base, numeric=True)
        inh = sorted({p for f in fs for p in parse(f)[1]})
        names = [f.split("/")[1] for f in fs]
        desc = f"batch-size x lr grid (_b<N>_lr<X>): {mod}/{arch}_{size}_* ({len(fs)} files: {names[0]} .. {names[-1]})"
        if inh:
            desc += "; inherits from " + ", ".join("configs/" + p for p in inh)
        rows.append([MOD[mod], arch, f"{size} [GRID]", "grid_varies", "; ".join(varies) or "(nothing among tracked params)", desc])
        rows.append([MOD[mod], arch, f"{size} [GRID]", "grid_constant_differs_from_base", "; ".join(const) or "(none)",
                     f"batch-size x lr grid (_b<N>_lr<X>): vs configs/{base}"])
    return rows


rows = grids()
json.dump(rows, open(OUT, "w"), ensure_ascii=False, indent=0)
print(len(rows), "rows")
