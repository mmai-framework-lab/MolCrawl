"""Cumulative GPU-hours per modality, from Slurm's own accounting.

``scripts/plot_gpu_usage_by_day.py`` answers "what did the last fortnight go on"
and splits a job across the days it occupied. This answers "what has each modality
cost since the beginning", where that splitting is not wanted: a job belongs to one
modality whole, and the only reason to cut it is to put it in a month.

A job's modality is read off its name, because nothing else in sacct carries it.
The names were not designed for this and three families need their own rule:

    rt2-*            retrain2, the protein GPT-2 re-runs of 2026-09
    mc-crossdoc-*    the cross-document attention probe, run on compounds
    mc-ds-*/mc-ds45k the hERG downstream, run on compounds

Whatever matches nothing is SHARED, not a modality: unit tests, ruff, the deck
build, the collapse-rollback trials that span compounds and protein, the B200
bring-up. That bucket is meant to stay small and ``--audit`` is how it is kept so:
any single job above the threshold that lands there is printed, so a name family
worth real GPU time cannot slip in unnoticed.
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_tsv import stamp, write_tsv  # noqa: E402

SHARED = "shared"

#: Ordered; the first prefix that matches wins, so a longer name family must come
#: before the shorter one it starts with.
RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("protein", ("mc-prot", "mc-bert-protein", "mc-gpt2-protein", "rt2-", "pg-",
                 "mc-pg", "mc-ppl-protein", "memmap-prot", "q7-prot",
                 "check-protein", "protein-grid", "bert-tput-protein")),
    ("rna", ("rna-", "mc-rna", "mc-bert-rna", "mc-ppl-rna")),
    ("compounds", ("mc-cmp", "mc-bert-cmp", "mc-bert-compounds", "compounds-bert",
                   "mc-crossdoc", "mc-zinc22", "mc-formB-cmp", "mc-ds-", "mc-ds45k",
                   "bert-tput-compounds", "mc-du-herg", "mc-tdc", "mc-molnet", "mc-scaffold",
                   "mc-fingerprint", "rows-cmp")),
    ("molnl", ("mc-molnl", "molnl-", "mc-bert-molecule", "mc-chebi20", "mc-molinst",
               "mc-ppl-molnl", "bert-tput-molnl")),
    ("genome", ("mc-gen", "genome-", "hum-")),
)

ORDER = ["rna", "protein", "compounds", "molnl", "genome", SHARED]

GPUS = re.compile(r"gres/gpu=(\d+)")


def modality(name: str) -> str:
    for label, prefixes in RULES:
        if name.startswith(prefixes):
            return label
    return SHARED


def gpu_hours(row: dict[str, str]) -> float:
    got = GPUS.search(row.get("AllocTRES") or "")
    if not got:
        return 0.0
    try:
        seconds = float(row.get("ElapsedRaw") or 0)
    except ValueError:
        return 0.0
    return seconds / 3600.0 * int(got.group(1))


def month_of(row: dict[str, str]) -> str:
    start = row.get("Start") or ""
    # "Unknown" is a job that never started; it has no elapsed time either.
    return start[:7] if len(start) >= 7 and start[0].isdigit() else ""


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="|"))


def tally(rows: list[dict[str, str]]):
    totals: dict[str, float] = collections.Counter()
    jobs: dict[str, int] = collections.Counter()
    by_month: dict[tuple[str, str], float] = collections.Counter()
    month_jobs: dict[tuple[str, str], int] = collections.Counter()
    for row in rows:
        hours = gpu_hours(row)
        if hours <= 0:
            continue
        label = modality(row["JobName"])
        totals[label] += hours
        jobs[label] += 1
        month = month_of(row)
        if month:
            by_month[(label, month)] += hours
            month_jobs[(label, month)] += 1
    return totals, jobs, by_month, month_jobs


def audit(rows: list[dict[str, str]], threshold: float) -> list[tuple[str, float]]:
    """Jobs above the threshold that no rule claimed. Meant to come back empty."""
    loose: dict[str, float] = collections.Counter()
    for row in rows:
        hours = gpu_hours(row)
        if hours > 0 and modality(row["JobName"]) == SHARED:
            loose[row["JobName"]] += hours
    return sorted(((n, h) for n, h in loose.items() if h >= threshold),
                  key=lambda item: -item[1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sacct", required=True, type=Path,
                    help="pipe-separated dump with JobName, Start, ElapsedRaw, AllocTRES")
    ap.add_argument("--out", required=True, type=Path, help="the rt1- TSV to write")
    ap.add_argument("--audit", type=float, default=1.0,
                    help="print unclassified jobs at or above this many GPU-hours")
    args = ap.parse_args(argv)

    rows = read(args.sacct)
    totals, jobs, by_month, month_jobs = tally(rows)
    grand = sum(totals.values())

    out_rows = []
    for label in ORDER:
        if label not in totals:
            continue
        out_rows.append({
            "modality": label, "period": "cumulative",
            "gpu_hours": f"{totals[label]:.1f}", "jobs": str(jobs[label]),
            "share_of_total": f"{totals[label] / grand:.4f}" if grand else "",
            "source": args.sacct.name,
        })
    for (label, month), hours in sorted(by_month.items(), key=lambda i: (i[0][1], ORDER.index(i[0][0]))):
        out_rows.append({
            "modality": label, "period": month,
            "gpu_hours": f"{hours:.1f}", "jobs": str(month_jobs[(label, month)]),
            "share_of_total": "", "source": args.sacct.name,
        })

    write_tsv(args.out, list(out_rows[0]), out_rows, {
        "model": "several (column: modality) -- GPU-hours per modality",
        "source": f"{args.sacct.name}, a sacct dump of this account's jobs",
        "generated": stamp("scripts/gpu_hours_by_modality.py"),
        "note": "gpu_hours is ElapsedRaw x gres/gpu, the whole job to one modality; "
                "a cumulative row is the sum of that modality's month rows; "
                "share_of_total is against every job, shared included",
    })

    print(f"{'modality':10}  {'GPU-hours':>12}  {'jobs':>6}  share")
    for label in ORDER:
        if label in totals:
            print(f"{label:10}  {totals[label]:12,.1f}  {jobs[label]:6,}  "
                  f"{totals[label] / grand:6.1%}")
    print(f"{'total':10}  {grand:12,.1f}  {sum(jobs.values()):6,}")

    loose = audit(rows, args.audit)
    print(f"\nunclassified jobs at or above {args.audit} GPU-h: {len(loose)}")
    for name, hours in loose:
        print(f"  {hours:9,.1f}  {name}")
    print(f"\nwrote {args.out} ({len(out_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
