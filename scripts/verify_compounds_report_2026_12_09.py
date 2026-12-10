"""Re-derive every figure quoted in the 2026-12-09 compounds progress report.

Written for that one report, as the 2026-12-07 judgment (item 4) directs: the
figures are derived again from the aggregation TSVs the report was built from, and
each derived figure must appear in the report's text. There is no general checker to
keep in step with a changing report -- the next report gets its own script, next to
this one.

The report and its TSVs live outside every checkout, so the directory holding them
is read from ``REPORT_DIR``. It has no default: this repository is public, and the
report directory is not a path to write into tracked source.

Run on a compute node (compute on the login node is not allowed here)::

    sbatch --job-name=mc-cmp-verify-1209 --partition=gpu --cpus-per-task=4 \\
           --time=00:10:00 --output=workflows/slurm-logs/%x-%j.out \\
           --error=workflows/slurm-logs/%x-%j.out \\
           --wrap "REPORT_DIR=<report dir> <main checkout>/miniconda/bin/python -I \\
                   scripts/verify_compounds_report_2026_12_09.py"

Exit status is 0 when every derived figure was found in the report, 1 otherwise.
"""

import collections
import csv
import decimal
import io
import os
import sys

REPORT_DIR = os.environ.get("REPORT_DIR")
if not REPORT_DIR:
    sys.exit("set REPORT_DIR to the directory holding the report and its TSVs")


def path(name):
    return os.path.join(REPORT_DIR, name)


REPORT = path("compounds-batch-sweep-progress-2026-12-09.md")
CURVES = path("rt1-compounds-batch-sweep-curves-bert-2026-12-09.tsv")
SUMMARY = path("rt1-compounds-batch-sweep-summary-bert-2026-12-09.tsv")
CELLS = path("rt1-compounds-batch-sweep-cells-bert-2026-12-09.tsv")
ARMTABLE = path("rt1-compounds-batch-sweep-armtable-bert-2026-12-09.tsv")
SPREAD = path("rt1-compounds-batch-sweep-spread-bert-2026-12-09.tsv")
INVENTORIES = [
    path("rt1-compounds-batch-sweep-arms-2026-11-20b.tsv"),
    path("rt1-compounds-batch-sweep-added-arms-2026-11-27.tsv"),
    path("rt1-compounds-batch-sweep-added-arms-xl-2026-12-02.tsv"),
]

JUDGED = "eval_loss_mask"
THRESHOLD = 2.4733
GPUS_PER_ARM = 4

#: Rows in the training split, from any arm's run_manifest.json ("data.rows.train").
#: The epochs in section 6 are step * batch / this.
TRAIN_ROWS = 398_917

#: Read from each arm's own log, not derivable from the TSVs: the evaluation that
#: fires the collapse detector writes no checkpoint, so the step it stopped at is
#: past the last checkpoint and the series in the TSV ends before it. Jobs 466820,
#: 466825 and 466829. Only the arithmetic derived from these is checked here.
STOPS = {
    ("medium", 256, 2.48e-04): (222_000, 3.5507),
    ("medium", 512, 3.51e-04): (89_000, 2.7227),
    ("medium", 1024, 4.96e-04): (90_500, 3.0160),
}

#: Elapsed wall-clock of those three jobs, in hours, from sacct.
ELAPSED_H = {
    ("medium", 256, 2.48e-04): 34.0406,
    ("medium", 512, 3.51e-04): 26.9603,
    ("medium", 1024, 4.96e-04): 54.0650,
}

#: Section 10: step reached and hours remaining, read at 20:30 off the progress line
#: the training loop itself prints. Not in any TSV.
REMAINING = {
    ("xl", 256): (265_592, 450_000, 97 + 11 / 60 + 38 / 3600),
    ("xl", 512): (137_907, 225_000, 89 + 8 / 60 + 22 / 3600),
    ("xl", 1024): (70_143, 112_500, 85 + 6 / 60 + 40 / 3600),
}
#: Hours left in segment s3 at the same reading (it ends 12-13 06:57).
SEGMENT_LEFT_H = 82.5

#: Section 11, from sacct over 2026-12-08T15:06 to 2026-12-09T20:27.
CONSUMPTION = {
    "medium b1024": 112.2,
    "xl b512": 94.3,
    "xl b1024": 94.2,
    "xl b256": 93.5,
    "medium b256": 31.9,
    "medium b512": 3.8,
    "refused segments": 0.3,
}

# Compare values, not typography: the report sets the minus sign as U+2212 and puts
# some figures inside bold markers, neither of which changes the number.
TEXT = io.open(REPORT, encoding="utf-8").read().lstrip("﻿")
TEXT = TEXT.replace("−", "-").replace("**", "")

FAILS = []


def rows(tsv):
    lines = [ln for ln in io.open(tsv, encoding="utf-8") if not ln.startswith("#")]
    return list(csv.DictReader(io.StringIO("".join(lines)), delimiter="\t"))


def check(label, text):
    """The derived string must occur in the report."""
    ok = text in TEXT
    print(f"  {'ok  ' if ok else 'MISS'}  {label}: {text}")
    if not ok:
        FAILS.append((label, text))


def thousands(n):
    return f"{n:,}"


def half_up(value, places=1):
    """Round the way the report's tables do, not the way floats do.

    430.2 / 4 is 107.55, which Python prints as 107.5 because the nearest double is
    a hair below the halfway point. The report says 107.6.
    """
    quantum = decimal.Decimal(1).scaleb(-places)
    rounded = decimal.Decimal(repr(value)).quantize(quantum, decimal.ROUND_HALF_UP)
    return f"{rounded}"


def series():
    out = collections.defaultdict(list)
    for row in rows(CURVES):
        if row["metric"] != JUDGED:
            continue
        key = (row["size"], int(row["batch"]), float(row["lr"]))
        out[key].append((int(row["step"]), float(row["value"])))
    for key in out:
        out[key].sort()
    return out


def arm(size, batch, lr, table):
    """The one row for an arm, matched on the rate's value not its spelling."""
    return next(
        row for row in table
        if (row["size"], int(row["batch"])) == (size, batch)
        and abs(float(row["lr"]) - lr) < 1e-12
    )


def cell(size, batch):
    return next(c for c in rows(CELLS)
                if (c["size"], int(c["batch"])) == (size, batch))


SER = series()
SUM = rows(SUMMARY)
CEL = rows(CELLS)

MEDIUM_28 = [("medium", 256, 2.48e-04), ("medium", 512, 3.51e-04),
             ("medium", 1024, 4.96e-04)]
#: Each medium 2.8 arm and the rate its cell's best ran at.
MEDIUM_RIVAL = {("medium", 256): 1.77e-04, ("medium", 512): 2.50e-04,
                ("medium", 1024): 3.54e-04}
XL_LIVE = [("xl", 256, 1.99e-05), ("xl", 512, 2.82e-05), ("xl", 1024, 3.98e-05)]
XL_RIVAL = {("xl", 256): 1.42e-05, ("xl", 512): 2.01e-05, ("xl", 1024): 2.85e-05}

print("### 1. how many arms are in each state (section 5)")
ended = collections.Counter(row["ended"] for row in SUM)
inventory = [r for f in INVENTORIES for r in rows(f) if r.get("arch") == "bert"]
check("arms in the inventory", str(len(inventory)))
check("reached budget", str(ended["budget"]))
check("collapse-stopped", str(ended["collapse-stop"]))
check("running", str(ended["running"]))
check("never started", str(len(inventory) - len(SUM)))
check("collapse-stopped since 12-08", f"+{ended['collapse-stop'] - 7}")
check("running since 12-08", f"-{6 - ended['running']}")

print("\n### 2. the grid's lowest value, and how the cells stand (section 5)")
best = min(float(c["value"]) for c in CEL)
holder = next(c for c in CEL if abs(float(c["value"]) - best) < 1e-12)
check("grid minimum", f"{best:.6f}")
check("its cell", f"{holder['size']} b{holder['batch']}")
check("its multiplier", f"倍率 {float(holder['best_lr_multiplier']):.1f}")
check("its rate", holder["best_lr"])
check("cells in all", f"{len(CEL)} セル")
settled = [c for c in CEL if float(c["fraction_of_budget"]) >= 1.0]
check("cells settled", f"{len(settled)} セル")
check("cells still running", f"{len(CEL) - len(settled)} セル")

print("\n### 3. the three medium arms at multiplier 2.8 that stopped (section 6)")
for key in MEDIUM_28:
    size, batch, lr = key
    row = arm(size, batch, lr, SUM)
    stop_step, stop_value = STOPS[key]
    planned = int(row["steps_planned"])
    tag = f"{size} b{batch}"
    check(f"{tag} stop step", f"{thousands(stop_step)} / {thousands(planned)}")
    check(f"{tag} stop fraction", f"{stop_step / planned * 100:.1f} %")
    check(f"{tag} epoch", f"{stop_step * batch / TRAIN_ROWS:.1f}")
    check(f"{tag} stop value", f"{stop_value:.4f}")
    # the last checkpoint is behind the stop, which is why the stop is read from the log
    reached = int(row["steps_reached"])
    assert reached < stop_step, (tag, reached, stop_step)
    check(f"{tag} last checkpoint", thousands(reached))
    low = float(row["best_value"])
    low_step = int(row["best_step"])
    check(f"{tag} minimum", f"{low:.6f}")
    check(f"{tag} minimum at", thousands(low_step))
    check(f"{tag} minimum fraction", f"{low_step / planned * 100:.1f} %")
    rival = arm(size, batch, MEDIUM_RIVAL[(size, batch)], SUM)
    check(f"{tag} cell best", f"{float(rival['best_value']):.6f}")
    check(f"{tag} gap to it", f"+{low - float(rival['best_value']):.6f}")

cost = {k: ELAPSED_H[k] * GPUS_PER_ARM for k in MEDIUM_28}
for key in MEDIUM_28:
    check(f"{key[0]} b{key[1]} GPU hours", f"{cost[key]:.1f}")
check("the three together", f"{sum(cost.values()):.1f}")

print("\n### 4. medium b1024's run of points above the threshold (section 7)")
P = SER[("medium", 1024, 4.96e-04)]
tail = [(s, v) for s, v in P if s >= 86_000]
for step, value in tail:
    check(f"b1024 step {step}", f"| {thousands(step)} | {value:.6f} |")
# the stop's own point is past the last checkpoint, so it is not in the series
stop_step, stop_value = STOPS[("medium", 1024, 4.96e-04)]
check("b1024 stopping point", f"| {thousands(stop_step)} | {stop_value:.6f} |")
above = [(s, v) for s, v in tail if v > THRESHOLD] + [(stop_step, stop_value)]
check("points in the window", f"{len(tail) + 1} 点中")
check("of them above", f"{len(above)} 点")
# where a total count rather than a run of five would have stopped
fifth = above[4][0]
check("a total count would stop at", thousands(fifth))
check("steps earlier", f"{thousands(stop_step - fifth)} step")
rate = ELAPSED_H[("medium", 1024, 4.96e-04)] / stop_step
check("and that much GPU time",
      f"{(stop_step - fifth) * rate * GPUS_PER_ARM:.1f}\n")

print("\n### 5. no further rate is called for medium (section 8)")
for batch in (256, 512, 1024, 2048, 4096):
    c = cell("medium", batch)
    tag = f"medium b{batch}"
    check(f"{tag} best multiplier", f"| {float(c['best_lr_multiplier']):.1f} |")
    check(f"{tag} best value", f"{float(c['value']):.6f}")
    assert c["lr_position"] == "middle", (tag, c["lr_position"])

print("\n### 6. the three xl arms against their cells (section 9)")
for size, batch, lr in XL_LIVE:
    row = arm(size, batch, lr, SUM)
    planned, reached = int(row["steps_planned"]), int(row["steps_reached"])
    low = float(row["best_value"])
    rival = arm(size, batch, XL_RIVAL[(size, batch)], SUM)
    tag = f"{size} b{batch}"
    check(f"{tag} step", f"{thousands(reached)} / {thousands(planned)}")
    check(f"{tag} fraction", f"{reached / planned * 100:.1f} %")
    check(f"{tag} running minimum", f"{low:.6f}")
    check(f"{tag} cell's reached best", f"{float(rival['best_value']):.6f}")
    check(f"{tag} gap", f"-{float(rival['best_value']) - low:.6f}")
    assert cell(size, batch)["lr_position"] == "highest", tag

print("\n### 7. the xl arms that reached the budget (section 9)")
for batch in (256, 512, 1024, 2048, 4096):
    done = [r for r in SUM if r["size"] == "xl" and int(r["batch"]) == batch
            and r["ended"] != "running"]
    for row in sorted(done, key=lambda r: float(r["lr"])):
        check(f"xl b{batch} {row['lr']}", f"{float(row['best_value']):.6f}")

print("\n### 8. what is left to run, and when (section 10)")
total = 0.0
for (size, batch), (step, planned, hours) in REMAINING.items():
    tag = f"{size} b{batch}"
    check(f"{tag} progress", f"{thousands(step)} / {thousands(planned)}")
    check(f"{tag} GPU hours left", f"{hours * GPUS_PER_ARM:.1f}")
    check(f"{tag} beyond the segment", f"{hours - SEGMENT_LEFT_H:.1f}")
    total += hours * GPUS_PER_ARM
check("all three", f"{round(total, -1):,.0f}")

print("\n### 9. consumption (section 11)")
for label, value in CONSUMPTION.items():
    check(label, f"{value:.1f}")
check("consumption total", f"{sum(CONSUMPTION.values()):.1f}")
check("in node-hours", half_up(sum(CONSUMPTION.values()) / GPUS_PER_ARM))

print("\n### 10. attachment row counts (section 14)")
check("curves rows", thousands(len(rows(CURVES))))
check("summary rows", f"{len(SUM)} 行")
check("armtable rows", f"{len(rows(ARMTABLE))} 行")
check("cells rows", f"{len(CEL)} 行")
check("spread rows", f"{len(rows(SPREAD))} 行")

print(f"\nmismatches: {len(FAILS)}")
for label, text in FAILS:
    print(f"  MISSING  {label}: {text}")
sys.exit(1 if FAILS else 0)
