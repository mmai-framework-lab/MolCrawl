"""The protein batch-size grid's batch-vs-reached-loss relationship, per size.

The directive's headline is a relationship, not a curve: for each model size, how the
reached loss moves with the batch size. This reads the per-arm summary (itself read off
the loss curves in one pass) and, for each size and batch, takes the best reached loss
over the learning rates run at that batch, then ranks the batches within the size and
states the gap to the size's best.

    protein_batch_sweep_spread.py --summary rt1-...summary.tsv --out rt1-...spread.tsv

"reached loss" is the per-arm minimum of the judged metric (BERT: eval_loss_mask;
GPT-2: val loss). For BERT every arm of this grid reached its budget, so the reached
loss is at the budget; the summary's steps_reached / best_fraction_of_budget are carried
through so a reader can see where each minimum sits.

Read-only: it reads one summary TSV and writes one TSV.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from report_tsv import check_name, stamp, write_tsv  # noqa: E402

SIZE_ORDER = {"small": 0, "medium": 1, "large": 2, "xl": 3}

COLUMNS = ["arch", "size", "batch", "n_rates", "best_reached", "best_lr", "best_step",
           "best_fraction_of_budget", "rank_in_size", "gap_to_best_in_size",
           "all_ended_at_budget"]


def read_summary(path):
    with open(path, newline="", encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    rows = list(csv.DictReader(lines, delimiter="\t"))
    if not rows:
        raise SystemExit(f"{path}: no arm rows")
    return rows


def build(rows):
    """One record per (arch, size, batch): the best arm at that batch.

    best_reached is the lowest reached loss over the rates run at the batch; n_rates
    counts every rate there; all_budget is true only if every rate reached its budget.
    """
    best = {}
    for r in rows:
        key = (r["arch"], r["size"], int(r["batch"]))
        val = float(r["best_value"])
        rec = best.get(key)
        if rec is None:
            best[key] = {
                "arch": r["arch"], "size": r["size"], "batch": int(r["batch"]),
                "best_reached": val, "best_lr": r["lr"], "best_step": r["best_step"],
                "best_fraction_of_budget": r["best_fraction_of_budget"],
                "n_rates": 1, "all_budget": r["ended"] == "budget",
            }
            continue
        rec["n_rates"] += 1
        rec["all_budget"] = rec["all_budget"] and (r["ended"] == "budget")
        if val < rec["best_reached"]:
            rec["best_reached"] = val
            rec["best_lr"] = r["lr"]
            rec["best_step"] = r["best_step"]
            rec["best_fraction_of_budget"] = r["best_fraction_of_budget"]
    return list(best.values())


def rank_within_size(recs):
    out = []
    sizes = sorted({(r["arch"], r["size"]) for r in recs},
                   key=lambda t: (t[0], SIZE_ORDER.get(t[1], 9)))
    for arch, size in sizes:
        group = sorted((r for r in recs if r["arch"] == arch and r["size"] == size),
                       key=lambda r: r["best_reached"])
        best_in_size = group[0]["best_reached"]
        for rank, r in enumerate(group, start=1):
            out.append({
                "arch": r["arch"], "size": r["size"], "batch": r["batch"],
                "n_rates": r["n_rates"], "best_reached": f"{r['best_reached']:.6f}",
                "best_lr": r["best_lr"], "best_step": r["best_step"],
                "best_fraction_of_budget": r["best_fraction_of_budget"],
                "rank_in_size": rank,
                "gap_to_best_in_size": f"{r['best_reached'] - best_in_size:+.6f}",
                "all_ended_at_budget": "yes" if r["all_budget"] else "no",
            })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    check_name(args.out)

    rows = read_summary(args.summary)
    recs = build(rows)
    out = rank_within_size(recs)
    out.sort(key=lambda r: (r["arch"], SIZE_ORDER.get(r["size"], 9),
                            int(r["batch"])))

    print(f"=== {len(rows)} arms -> {len(out)} (size, batch) points ===\n")
    for arch, size in sorted({(r["arch"], r["size"]) for r in out},
                             key=lambda t: (t[0], SIZE_ORDER.get(t[1], 9))):
        group = [r for r in out if r["arch"] == arch and r["size"] == size]
        by_batch = sorted(group, key=lambda r: int(r["batch"]))
        print(f"  {arch} {size}:")
        for r in by_batch:
            star = "  <- best" if r["rank_in_size"] == "1" or r["rank_in_size"] == 1 else ""
            print(f"    batch {r['batch']:>5} ({r['n_rates']} rate) "
                  f"best {r['best_reached']} at lr {r['best_lr']} "
                  f"(gap {r['gap_to_best_in_size']}){star}")
        values = [float(r["best_reached"]) for r in by_batch]
        if len(values) >= 2:
            lo_b = min(by_batch, key=lambda r: float(r["best_reached"]))
            hi_b = max(by_batch, key=lambda r: float(r["best_reached"]))
            print(f"    spread: best batch {lo_b['batch']} at {lo_b['best_reached']}, "
                  f"worst batch {hi_b['batch']} at {hi_b['best_reached']}, "
                  f"range {max(values) - min(values):.6f}\n")

    write_tsv(args.out, COLUMNS, out, {
        "model": "several (columns: arch,size,batch) -- one row per (size, batch) of "
                 "the protein batch-size grid, the best arm at that batch",
        "source": f"read from {os.path.basename(args.summary)} (the per-arm summary, "
                  "itself read off the loss curves in one pass)",
        "generated": stamp("scripts/protein_batch_sweep_spread.py"),
        "note": [
            "best_reached is the lowest reached loss over the learning rates run at "
            "that batch; best_lr is the rate that reached it",
            "rank_in_size ranks the batches within a size by best_reached (1 = lowest); "
            "gap_to_best_in_size is best_reached minus the size's lowest",
            "all_ended_at_budget = yes when every rate at that batch reached its budget",
        ],
        "job": os.environ.get("SLURM_JOB_ID") or None,
    })
    print(f"{len(out)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
