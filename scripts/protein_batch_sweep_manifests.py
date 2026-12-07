"""Read every protein arm's run_manifest.json and compare it, value by value, with the plan.

The 2026-11-20 directive asks that each arm's settings be read out of what the run itself
recorded, listed, and compared one at a time against the plan, with the number of
disagreements stated. The expectation comes from the derived arm inventory
(scripts/protein_batch_sweep_arms.py, already checked against the directive's tables), so
a disagreement means the run and the plan differ, not that two hand-copied tables differ.

    protein_batch_sweep_manifests.py --arms rt1-...arms.tsv --runs <runs root> \
        --out rt1-...manifests.tsv [--configs molcrawl/tasks/pretrain/configs/protein_sequence]

One row per arm and key. ``checked`` says whether the row carries an expectation: a few
values are read out without one, because the plan asks for them but fixes no single value
(the GPT-2 validation description, the collapse threshold the grid leaves off).

Three BERT values live in the config, not the manifest -- per_device_eval_batch_size,
adam_beta2, and the collator's mlm_probability (the manifest records
objective/mlm_probability as None because the masking is done by the collator). Their
source column names the config they were read from.

Read-only: it opens manifests and configs and writes one TSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from report_tsv import check_name, stamp, write_tsv  # noqa: E402

SEED = 42
EVAL_ROWS = 10_000
MASK_RATE = 0.2
ADAM_BETA2 = 0.999
GPT2_EVAL_SEQUENCES = 3200
WORLD_SIZE = 4

GPT2_DIR_SIZE = {"small": "small", "medium": "medium", "large": "large",
                 "xl": "ex-large"}

COLUMNS = ["arch", "size", "batch", "lr", "arm", "key", "source", "expected",
           "observed", "checked", "agrees", "note"]


def dig(blob, path):
    node = blob
    for part in path.split("/"):
        if not isinstance(node, dict) or part not in node:
            return KeyError
        node = node[part]
    return node


def same(expected, observed) -> bool:
    if expected is None:
        return True
    if isinstance(expected, bool) or isinstance(observed, bool):
        return bool(expected) == bool(observed)
    if isinstance(expected, float) or isinstance(observed, float):
        try:
            return math.isclose(float(expected), float(observed), rel_tol=1e-9,
                                abs_tol=0.0)
        except (TypeError, ValueError):
            return False
    return str(expected) == str(observed)


def cell(value) -> str:
    if value is KeyError or value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def read_arms(path):
    with open(path, newline="", encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    rows = list(csv.DictReader(lines, delimiter="\t"))
    if not rows:
        raise SystemExit(f"{path}: no arm rows")
    return rows


def run_dir(arm, runs_root):
    slug = f"-b{arm['batch']}-lr{arm['lr_slug']}"
    if arm["arch"] == "bert":
        return os.path.join(runs_root, "protein_sequence", "bert-output",
                            f"protein_sequence-{arm['size']}{slug}")
    return os.path.join(runs_root, "protein_sequence", "gpt2-output",
                        f"protein_sequence-{GPT2_DIR_SIZE[arm['size']]}{slug}")


def config_path(arm, configs_dir):
    return os.path.join(configs_dir, os.path.basename(arm["config"]))


def config_assignment(path, name):
    """The value of a top-level ``name = value`` in the config, or KeyError."""
    if not os.path.exists(path):
        return KeyError
    pat = re.compile(rf"^{re.escape(name)}\s*=\s*([^#\n]+)")
    for line in open(path, encoding="utf-8"):
        m = pat.match(line)
        if m:
            text = m.group(1).strip()
            try:
                return int(text)
            except ValueError:
                try:
                    return float(text)
                except ValueError:
                    return text
    return KeyError


def config_mlm_probability(path):
    """mlm_probability out of the collator call, where the masking rate lives."""
    if not os.path.exists(path):
        return KeyError
    m = re.search(r"mlm_probability\s*=\s*([\d.]+)", open(path, encoding="utf-8").read())
    return float(m.group(1)) if m else KeyError


def bert_checks(arm, cfg_path):
    """(key, source, expected, note[, observed]) for one BERT arm."""
    eval_batch = config_assignment(cfg_path, "per_device_eval_batch_size")
    adam_beta2 = config_assignment(cfg_path, "adam_beta2")
    mlm = config_mlm_probability(cfg_path)
    cfg = os.path.basename(cfg_path)
    return [
        ("seed", "seed/seed", SEED, "seed 42"),
        ("fixed_eval_mask", "eval/fixed_mask/enabled", True, "fixed eval mask"),
        ("eval_mask_seed", "eval/fixed_mask/seed", SEED, "fixed eval mask seed"),
        ("judge_on", "selection/judge_on", "eval_loss_mask", "judged metric"),
        ("metric_for_best_model", "selection/metric_for_best_model", "eval_loss_mask",
         "judged metric"),
        ("retention_metric", "selection/retention/metric", "eval_loss_mask",
         "what the keeper ranks on"),
        ("gpus", "placement/world_size", WORLD_SIZE, "world size"),
        ("eval_rows", "eval/rows", EVAL_ROWS, "evaluation rows"),
        ("eval_subset_random", "eval/subset_random", False,
         "protein evaluates the head 10,000 rows, not a random subset"),
        ("eval_subset_seed", "eval/subset_seed", SEED, "evaluation subset seed"),
        ("batch_size", "batch/per_device_train_batch_size", int(arm["micro_batch"]),
         "micro-batch"),
        ("gradient_accumulation_steps", "batch/gradient_accumulation_steps",
         int(arm["grad_accum"]), "micro-batch"),
        ("expected_global_batch", "batch/expected_global_batch", int(arm["batch"]),
         "global batch"),
        ("effective_global_batch", "batch/effective_global_batch", int(arm["batch"]),
         "what the run actually built"),
        ("max_steps", "schedule/max_steps", int(arm["steps"]), "budget"),
        ("warmup_steps", "schedule/warmup_steps", int(arm["warmup_steps"]), "warmup"),
        ("eval_steps", "selection/eval_steps", int(arm["eval_interval"]),
         "evaluation interval"),
        ("save_steps", "selection/save_steps", int(arm["save_interval"]),
         "save interval"),
        ("learning_rate", "schedule/learning_rate", float(arm["lr"]), "learning rate"),
        ("per_device_eval_batch_size", f"config:{cfg}", int(arm["eval_batch"]),
         "the manifest does not record it", eval_batch),
        ("adam_beta2", f"config:{cfg}", ADAM_BETA2,
         "protein needs 0.999 (0.95 diverged); the manifest does not record it",
         adam_beta2),
        ("mlm_probability", f"config:{cfg}", MASK_RATE,
         "masking rate; done by the collator, so the manifest records objective/"
         "mlm_probability as None", mlm),
        ("degenerate_loss_threshold", "collapse_detection/degenerate_loss_threshold",
         None, "read out only: the grid leaves the collapse detector off (None)"),
    ]


def gpt2_checks(arm):
    return [
        ("seed", "seed/seed", SEED, "seed 42"),
        ("gpus", "placement/world_size", WORLD_SIZE,
         "nanoGPT's global batch is GPU-independent; world size recorded"),
        ("batch_size", "batch/batch_size", int(arm["micro_batch"]), "micro-batch"),
        ("gradient_accumulation_steps", "batch/gradient_accumulation_steps_configured",
         int(arm["grad_accum"]), "micro-batch (configured)"),
        ("effective_global_batch", "batch/effective_global_batch", int(arm["batch"]),
         "global batch; train.py refuses to start on a mismatch"),
        ("max_iters", "schedule/max_iters", int(arm["steps"]), "budget"),
        ("warmup_iters", "schedule/warmup_iters", int(arm["warmup_steps"]), "warmup"),
        ("lr_decay_iters", "schedule/lr_decay_iters", int(arm["lr_decay_iters"]),
         "decay horizon"),
        ("min_lr", "schedule/min_lr", float(arm["min_lr"]), "final learning rate"),
        ("learning_rate", "schedule/learning_rate", float(arm["lr"]), "learning rate"),
        ("eval_interval", "eval/eval_interval", int(arm["eval_interval"]),
         "evaluation interval"),
        ("eval_sequences", "eval/eval_sequences", GPT2_EVAL_SEQUENCES,
         "evaluation sequences"),
        ("judge_on", "eval/judge_on", None,
         "read out only: validation loss, written as a description"),
        ("deterministic_val_eval", "eval/deterministic_val_eval", None,
         "read out only"),
    ]


def rows_for(arms, runs_root, configs_dir):
    rows, missing, problems = [], [], 0
    for arm in arms:
        where = run_dir(arm, runs_root)
        manifest = os.path.join(where, "run_manifest.json")
        name = os.path.basename(where)
        if not os.path.exists(manifest):
            missing.append((arm, manifest))
            continue
        blob = json.load(open(manifest, encoding="utf-8"))
        checks = (bert_checks(arm, config_path(arm, configs_dir))
                  if arm["arch"] == "bert" else gpt2_checks(arm))
        for check in checks:
            key, path, expected, note = check[:4]
            observed = check[4] if len(check) > 4 else (
                dig(blob, path) if path and not path.startswith("config:") else KeyError)
            checked = expected is not None
            agrees = same(expected, observed) if checked else None
            if checked and not agrees:
                problems += 1
            rows.append({
                "arch": arm["arch"], "size": arm["size"], "batch": int(arm["batch"]),
                "lr": arm["lr"], "arm": name, "key": key, "source": path or "n/a",
                "expected": cell(expected), "observed": cell(observed),
                "checked": "yes" if checked else "no",
                "agrees": "" if agrees is None else ("yes" if agrees else "NO"),
                "note": note,
            })
    return rows, missing, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--configs", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "molcrawl", "tasks", "pretrain", "configs", "protein_sequence"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    check_name(args.out)

    arms = read_arms(args.arms)
    rows, missing, problems = rows_for(arms, args.runs, args.configs)
    read = len({r["arm"] for r in rows})
    print(f"=== {len(arms)} arms; {read} with a manifest, {len(missing)} without ===")
    for arm, path in missing:
        print(f"  -- no manifest for {arm['arch']} {arm['size']} b{arm['batch']} "
              f"lr {arm['lr']}  ({path})")

    for arch in ("bert", "gpt2"):
        sel = [r for r in rows if r["arch"] == arch]
        if not sel:
            continue
        done = [r for r in sel if r["checked"] == "yes"]
        bad = [r for r in done if r["agrees"] == "NO"]
        print(f"\n  {arch}: {len({r['arm'] for r in sel})} arms, {len(done)} values "
              f"compared, {len(bad)} disagreement(s)")
        for r in bad:
            print(f"    ** {r['arm']}  {r['key']}: manifest/config {r['observed']!r} "
                  f"against the plan {r['expected']!r}")

    write_tsv(args.out, COLUMNS, rows, {
        "model": "several (columns: arch,size,batch,lr) -- every arm of the protein "
                 "batch-size grid",
        "source": "each arm's own run_manifest.json, except the three config rows "
                  "(per_device_eval_batch_size, adam_beta2, mlm_probability), whose "
                  "source column names the config they were read from",
        "generated": stamp("scripts/protein_batch_sweep_manifests.py"),
        "note": [
            "one row per arm and key; expected comes from the derived arm inventory, "
            "itself checked against the directive's tables",
            "checked=no is a value read out without a fixed expectation",
            f"{sum(1 for r in rows if r['checked'] == 'yes')} values compared, "
            f"{problems} disagreement(s)",
        ],
        "job": os.environ.get("SLURM_JOB_ID") or None,
    })
    print(f"\n{len(rows)} rows -> {args.out}")
    print(f"disagreements: {problems}")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
