"""The protein batch-size grid's loss curves and per-arm summary, read from the runs.

For every arm this reports the lowest validation loss and where it sits (step, rows,
tokens, fraction of the budget), the value at the budget, the step reached, and the gap
the arm has come back up by the end. Curves and summary come from one pass over what the
runs wrote, so the summary cannot disagree with the curve it is read off. The arm's
identity comes from the derived inventory (scripts/protein_batch_sweep_arms.py, already
checked against the 2026-11-20 directive's tables), not from a log header, so an arm
cannot be mislabelled.

    protein_batch_sweep_curves.py --arms rt1-...arms.tsv --runs <runs root> \
        --logs <slurm-logs dir> --arch bert \
        --curves-out rt1-...curves.tsv --summary-out rt1-...summary.tsv

Two readers, one per architecture, each reading the place that architecture writes:

  bert  -- the evaluation history in the newest checkpoint's trainer_state.json, which
           the HF Trainer fills with the whole history (including the part written
           before a resume), merged by step so eval_loss and eval_loss_mask are two
           columns of one row rather than two rows.
  gpt2  -- the logging_*.csv files nanoGPT writes in the arm's output directory
           (iter, train_loss, val_loss). A resumed arm has one CSV per segment, so they
           are concatenated and merged by iter; the slurm log is not used, because it
           prints only the final evaluation line of each segment.

The collapse detector is off on this grid (degenerate_loss_threshold is None in every
arm's manifest), so no arm is stopped for collapse and the ``collapsed`` column is left
empty unless a measured floor is supplied with --bert-floor / --gpt2-floor. The protein
masked-token unigram floor has not been measured on this build yet; until it is, this
pass states the reached losses and leaves the collapse call to a floor passed in.

Read-only over the runs: it writes two TSVs and launches nothing.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from report_tsv import check_name, stamp, write_tsv  # noqa: E402

SEQUENCE_LENGTH = 1024
SEED = 42

#: What a BERT arm is judged on, and the series shown beside it (2026-11-20 §2).
#: eval_loss averages over every position, including the copyable ones; eval_loss_mask
#: is the masked positions alone.
BERT_JUDGED = "eval_loss_mask"
BERT_BESIDE = "eval_loss"

#: nanoGPT's output tree uses "ex-large" where the inventory says "xl".
GPT2_DIR_SIZE = {"small": "small", "medium": "medium", "large": "large",
                 "xl": "ex-large"}

CURVE_COLUMNS = ["arch", "size", "batch", "lr", "seed", "step", "metric", "value",
                 "rows_seen", "tokens_seen", "source"]
SUMMARY_COLUMNS = ["arch", "size", "batch", "lr", "steps_planned", "steps_reached",
                   "eval_points", "judged_metric", "best_value", "best_step",
                   "best_rows", "best_tokens", "best_fraction_of_budget",
                   "final_value", "final_step", "final_minus_best",
                   "beside_metric", "beside_at_best", "beside_final",
                   "collapsed", "ended", "source"]


def read_arms(path, arch):
    with open(path, newline="", encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    rows = [r for r in csv.DictReader(lines, delimiter="\t") if r["arch"] == arch]
    if not rows:
        raise SystemExit(f"{path}: no {arch} arm")
    return rows


def run_dir(arm, runs_root):
    """The arm's output directory, built from size/batch/lr_slug.

    The inventory's out_dir column carries an -arch- infix the output tree does not
    use ("protein_sequence-bert-small-..." against the real "protein_sequence-small-
    ..."), and GPT-2 writes "ex-large" for xl, so the directory is built here rather
    than read from that column.
    """
    slug = f"-b{arm['batch']}-lr{arm['lr_slug']}"
    if arm["arch"] == "bert":
        return os.path.join(runs_root, "protein_sequence", "bert-output",
                            f"protein_sequence-{arm['size']}{slug}")
    return os.path.join(runs_root, "protein_sequence", "gpt2-output",
                        f"protein_sequence-{GPT2_DIR_SIZE[arm['size']]}{slug}")


# ----- GPT-2: nanoGPT's logging CSVs ---------------------------------------------

def gpt2_series(run_dir_path):
    """Every (iter, train_loss, val_loss) in the arm's logging_*.csv, merged by iter.

    A resumed arm writes one CSV per segment; a later segment's row for a repeated
    iter wins. The header is "iter, train_loss, val_loss" (with spaces), so fields
    are stripped before use.
    """
    points = {}
    for path in sorted(glob.glob(os.path.join(run_dir_path, "logging_*.csv"))):
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            reader.fieldnames = [f.strip() for f in (reader.fieldnames or [])]
            for row in reader:
                try:
                    it = int(row["iter"].strip())
                    train = float(row["train_loss"].strip())
                    val = float(row["val_loss"].strip())
                except (KeyError, ValueError, AttributeError):
                    continue
                points[it] = (train, val)
    return [(s, *points[s]) for s in sorted(points)]


# ----- BERT: the newest checkpoint's trainer_state.json --------------------------

def newest_state(run_dir_path):
    """The newest checkpoint's trainer_state.json (largest step), which holds the
    whole history. Picked by step, not mtime: a resume touches older directories."""
    best = None
    for path in glob.glob(os.path.join(run_dir_path, "checkpoint-*")):
        match = re.search(r"checkpoint-(\d+)$", path)
        state = os.path.join(path, "trainer_state.json")
        if match and os.path.exists(state):
            step = int(match.group(1))
            if best is None or step > best[0]:
                best = (step, state)
    return best[1] if best else None


def bert_series(state_path):
    """The evaluation history in that file, merged by step: eval_loss* metrics only."""
    with open(state_path, encoding="utf-8") as handle:
        state = json.load(handle)
    points = {}
    for entry in state.get("log_history", []):
        metrics = {k: v for k, v in entry.items()
                   if k.startswith("eval_loss") and isinstance(v, (int, float))}
        if not metrics or "step" not in entry:
            continue
        points.setdefault(int(entry["step"]), {}).update(metrics)
    return state, points


def collapsed_cell(final_val, floor):
    if floor is None:
        return ""
    return "yes" if final_val >= floor else "no"


def rows_for(arms, runs_root, bert_floor, gpt2_floor):
    curves, summary, missing = [], [], []
    for arm in arms:
        where = run_dir(arm, runs_root)
        batch = int(arm["batch"])
        if arm["arch"] == "gpt2":
            points = gpt2_series(where)
            if not points:
                missing.append(arm)
                continue
            source = os.path.relpath(
                os.path.join(where, "logging_*.csv"), runs_root)
            for step, train, val in points:
                for metric, value in (("train_loss", train), ("val_loss", val)):
                    curves.append(_curve(arm, batch, step, metric, value, source))
            best_val, best_step = min((v, s) for s, _, v in points)
            final_step, _, final_val = points[-1]
            eval_points = len(points)
            beside_metric = beside_at_best = beside_final = ""
            floor = gpt2_floor
        else:
            state_path = newest_state(where)
            if not state_path:
                missing.append(arm)
                continue
            state, pts = bert_series(state_path)
            judged = {s: m[BERT_JUDGED] for s, m in pts.items() if BERT_JUDGED in m}
            if not judged:
                missing.append(arm)
                continue
            source = os.path.relpath(state_path, runs_root)
            for step in sorted(pts):
                for metric, value in sorted(pts[step].items()):
                    curves.append(_curve(arm, batch, step, metric, value, source))
            best_val, best_step = min((v, s) for s, v in judged.items())
            final_step = max(judged)
            final_val = judged[final_step]
            eval_points = len(judged)
            beside_metric = BERT_BESIDE
            b = pts.get(best_step, {}).get(BERT_BESIDE)
            bf = pts.get(final_step, {}).get(BERT_BESIDE)
            beside_at_best = "" if b is None else f"{b:.6f}"
            beside_final = "" if bf is None else f"{bf:.6f}"
            floor = bert_floor

        summary.append({
            "arch": arm["arch"], "size": arm["size"], "batch": batch, "lr": arm["lr"],
            "steps_planned": int(arm["steps"]), "steps_reached": final_step,
            "eval_points": eval_points, "judged_metric": arm["judge_metric"],
            "best_value": f"{best_val:.6f}", "best_step": best_step,
            "best_rows": best_step * batch,
            "best_tokens": best_step * batch * SEQUENCE_LENGTH,
            "best_fraction_of_budget": f"{best_step / int(arm['steps']):.4f}",
            "final_value": f"{final_val:.6f}", "final_step": final_step,
            "final_minus_best": f"{final_val - best_val:+.6f}",
            "beside_metric": beside_metric, "beside_at_best": beside_at_best,
            "beside_final": beside_final,
            "collapsed": collapsed_cell(final_val, floor),
            "ended": ("budget" if final_step >= int(arm["steps"]) else "short"),
            "source": source,
        })
    return curves, summary, missing


def _curve(arm, batch, step, metric, value, source):
    return {
        "arch": arm["arch"], "size": arm["size"], "batch": batch, "lr": arm["lr"],
        "seed": SEED, "step": step, "metric": metric, "value": f"{value:.6f}",
        "rows_seen": step * batch, "tokens_seen": step * batch * SEQUENCE_LENGTH,
        "source": source,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--runs", required=True,
                    help="the runs root (holds protein_sequence/{bert,gpt2}-output)")
    ap.add_argument("--arch", default="bert", choices=["bert", "gpt2"])
    ap.add_argument("--bert-floor", type=float, default=None,
                    help="measured masked-token unigram floor; without it the "
                         "collapsed column is left empty")
    ap.add_argument("--gpt2-floor", type=float, default=None,
                    help="measured next-token degenerate floor for GPT-2")
    ap.add_argument("--curves-out", required=True)
    ap.add_argument("--summary-out", required=True)
    args = ap.parse_args(argv)
    check_name(args.curves_out)
    check_name(args.summary_out)

    arms = read_arms(args.arms, args.arch)
    curves, summary, missing = rows_for(arms, args.runs, args.bert_floor,
                                        args.gpt2_floor)
    summary.sort(key=lambda r: (r["size"], r["batch"], r["lr"]))
    print(f"=== {len(arms)} {args.arch} arm(s); {len(summary)} read, "
          f"{len(missing)} without output ===")
    for arm in missing:
        print(f"  ** no evaluation point for {arm['size']} batch {arm['batch']} "
              f"lr {arm['lr']}")

    print(f"\n{'size':9s} {'batch':>5s} {'lr':>9s} {'reached':>8s} {'pts':>4s} "
          f"{'best':>9s} {'at step':>8s} {'of budget':>9s} {'final':>9s} "
          f"{'final-best':>10s}")
    for row in summary:
        print(f"{row['size']:9s} {row['batch']:>5d} {row['lr']:>9s} "
              f"{row['steps_reached']:>8,} {row['eval_points']:>4d} "
              f"{row['best_value']:>9s} {row['best_step']:>8,} "
              f"{float(row['best_fraction_of_budget']) * 100:>8.1f}% "
              f"{row['final_value']:>9s} {row['final_minus_best']:>10s}"
              + ("   above-floor" if row["collapsed"] == "yes" else ""))
    short = [r for r in summary if r["ended"] == "short"]
    if short:
        print(f"\n** {len(short)} arm(s) ended short of the budget: "
              + ", ".join(f"{r['size']}/b{r['batch']}/{r['lr']}" for r in short))

    shared = {"generated": stamp("scripts/protein_batch_sweep_curves.py"),
              "job": os.environ.get("SLURM_JOB_ID") or None}
    read_from = ("nanoGPT's logging_*.csv in each arm's output directory, merged by "
                 "iter" if args.arch == "gpt2" else
                 "the evaluation history in each arm's newest checkpoint "
                 "(trainer_state.json), merged by step")
    write_tsv(args.curves_out, CURVE_COLUMNS, curves, dict(shared, **{
        "model": f"several (columns: size,batch,lr) -- the protein batch-size grid's "
                 f"{args.arch} arms",
        "source": f"{read_from}; the arm's identity comes from the derived inventory",
        "note": [
            "one row per step and metric; rows_seen = step x batch and tokens_seen = "
            f"rows_seen x {SEQUENCE_LENGTH} (seq_len)",
            f"seed {SEED} on every arm",
        ],
    }))
    write_tsv(args.summary_out, SUMMARY_COLUMNS, summary, dict(shared, **{
        "model": f"several (columns: size,batch,lr) -- one row per {args.arch} arm",
        "source": "read off the same evaluation series as the curve file, in one pass",
        "note": [
            "best_value is the lowest value of the judged metric over the arm's own "
            "evaluation points; best_rows and best_tokens are where it sits",
            "final_value is the last evaluation point; it is the value at the budget "
            "for an arm whose steps_reached equals steps_planned",
            "best_fraction_of_budget = best_step / steps_planned; "
            "final_minus_best = final_value - best_value",
            ("beside_metric is the series reported next to the judged one "
             f"({BERT_BESIDE} beside {BERT_JUDGED}); beside_at_best / beside_final are "
             "its values at best_step / final_step"
             if args.arch == "bert" else
             "beside_metric is empty: nothing is reported beside val_loss for GPT-2"),
            "collapsed is empty unless a measured floor is passed (--bert-floor / "
            "--gpt2-floor); the collapse detector is off on this grid "
            "(degenerate_loss_threshold None), so no arm was stopped for collapse",
        ],
    }))
    print(f"\n{len(curves)} curve rows -> {args.curves_out}")
    print(f"{len(summary)} arm rows -> {args.summary_out}")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
