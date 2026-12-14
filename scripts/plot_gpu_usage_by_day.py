"""How much GPU time each modality used on each day, from Slurm's own accounting.

A job that runs for four days is not four days of work on the day it ended, and
a report that asks "how much did this fortnight cost" has to say which day each
hour fell on. ``sacct`` gives a start, an end and an allocation; this splits each
job across the calendar days it actually occupied and adds the pieces up:

    gpu-hours on day d = (overlap of [Start, End] with d) x allocated GPUs

Totalling ``ElapsedRaw`` per job instead charges a job that straddles the window's
first day entirely to the window, which over 2026-12-02..13 is 37,546 gpu-hours
against the 32,437 that actually fell inside it.

Input is a ``sacct -P`` dump with JobID, JobName, State, Start, End, ElapsedRaw
and AllocTRES, one row per job (``-X``). A job still running has no end; ``--now``
says how far to count it.

    sacct -S <from> -E now -X -P \
          -o JobID,JobName,State,Start,End,ElapsedRaw,AllocTRES > <dump.psv>
    python scripts/plot_gpu_usage_by_day.py --sacct <dump.psv> --config <file.json>
                                            --out-dir <dir> [--from <date> --to <date>]

The caption is not drawn into the image; ``finish`` writes it beside the PNG.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401  (registers a CJK font)
import matplotlib.pyplot as plt

from plot_eval_loss_series import INK, INK_2, INK_3, SERIES, finish, style

GPUS = re.compile(r"gres/gpu=(\d+)")

#: Which modality a job belongs to, decided from its name alone, as
#: (modality, prefixes, substrings). Tried in this order, which is not the
#: figure's: the prefixed names are settled first so that a substring rule as
#: broad as "rna" cannot claim a job another modality already names.
RULES = [
    ("molnl", (), ("molnl", "chebi")),
    ("compounds", ("mc-cmp",), ()),
    ("protein", ("mc-prot", "mc-pg", "pg-"), ()),
    ("rna", (), ("rna",)),
]
#: Drawn in this order, bottom to top, whatever the rules' order is.
ORDER = ["rna", "compounds", "protein", "molnl", "other"]
COLOR = dict(zip(ORDER, SERIES))
COLOR["other"] = INK_3


def modality(name: str) -> str:
    n = name.lower()
    for label, prefixes, substrings in RULES:
        if n.startswith(prefixes) or any(k in n for k in substrings):
            return label
    return "other"


def by_day(rows, now: dt.datetime):
    """{date: {modality: gpu_hours}}, each job split over the days it occupied.

    A row with no allocated GPU contributes nothing and is not an error: the unit
    tests, the watchers and the daily checks all run without one.
    """
    out: dict[dt.date, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in rows:
        got = GPUS.search(r.get("AllocTRES") or "")
        if not got:
            continue
        gpus = int(got.group(1))
        try:
            start = dt.datetime.fromisoformat(r["Start"])
        except (ValueError, KeyError):
            continue  # never started: queued, or cancelled before it ran
        try:
            end = dt.datetime.fromisoformat(r["End"])
        except (ValueError, KeyError):
            end = now  # still running
        label, t = modality(r["JobName"]), start
        while t < end:
            midnight = dt.datetime.combine(t.date() + dt.timedelta(days=1), dt.time())
            piece = min(midnight, end)
            out[t.date()][label] += (piece - t).total_seconds() / 3600.0 * gpus
            t = piece
    return out


def write_tsv(days, path: Path, order):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["date", *order, "total"])
        for d in sorted(days):
            row = [days[d][m] for m in order]
            w.writerow([d.isoformat(), *(f"{v:.1f}" for v in row), f"{sum(row):.1f}"])
    print(f"  wrote {path.name}")


def draw(days, cfg, out_dir: Path, caption: str):
    dates = sorted(days)
    present = [m for m in ORDER if any(days[d][m] > 0 for d in dates)]
    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    bottom = [0.0] * len(dates)
    for m in present:
        vals = [days[d][m] for d in dates]
        ax.bar(range(len(dates)), vals, bottom=bottom, width=.74, color=COLOR[m],
               edgecolor="white", linewidth=.7, zorder=3, label=m)
        bottom = [b + v for b, v in zip(bottom, vals)]

    totals = {m: sum(days[d][m] for d in dates) for m in present}
    grand = sum(totals.values())
    ax.set_xticks(range(len(dates)))
    ax.set_xticklabels([d.strftime("%m-%d") for d in dates], fontsize=8.5)
    style(ax, "", "GPU 時間／日")
    ax.set_axisbelow(True)
    ax.grid(axis="x", linewidth=0)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1],
              [f"{m}  {totals[m]:,.0f} GPU-h（{totals[m] / grand * 100:.0f} %）"
               for m in labels][::-1],
              frameon=False, fontsize=9.5, labelcolor=INK_2, loc="upper left")
    ax.annotate(f"合計 {grand:,.0f} GPU-h", (len(dates) - 1, max(bottom)),
                textcoords="offset points", xytext=(0, 14), ha="right",
                fontsize=10.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, .04, 1, .94))

    out = out_dir / cfg.get("filenames", {}).get("gpu_usage", "gpu-usage-by-day.png")
    finish(fig, cfg.get("titles", {}).get("gpu_usage", ""), caption, out)
    return totals, grand


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sacct", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--from", dest="start", default=None, help="first day to draw, YYYY-MM-DD")
    p.add_argument("--to", dest="stop", default=None, help="last day to draw, inclusive")
    p.add_argument("--now", default=None, help="how far to count a running job; default: now")
    a = p.parse_args()

    now = dt.datetime.fromisoformat(a.now) if a.now else dt.datetime.now().replace(microsecond=0)
    rows = list(csv.DictReader(open(a.sacct, encoding="utf-8"), delimiter="|"))
    days = by_day(rows, now)
    if a.start:
        days = {d: v for d, v in days.items() if d >= dt.date.fromisoformat(a.start)}
    if a.stop:
        days = {d: v for d, v in days.items() if d <= dt.date.fromisoformat(a.stop)}
    if not days:
        raise SystemExit("no job with an allocated GPU falls in the requested days")

    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    order = [m for m in ORDER]
    write_tsv(days, a.out_dir / cfg.get("filenames", {}).get("gpu_usage_tsv",
                                                             "gpu-usage-by-day.tsv"), order)
    totals, grand = draw(days, cfg, a.out_dir, cfg.get("captions", {}).get("gpu_usage", ""))
    for m, v in totals.items():
        print(f"  {m}: {v:.0f} GPU-h")
    print(f"  total: {grand:.0f} GPU-h over {len(days)} days")


if __name__ == "__main__":
    main()
