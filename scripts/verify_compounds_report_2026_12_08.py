"""Re-derive every figure quoted in the 2026-12-08 compounds progress report.

Written for that one report, as the 2026-12-07 judgment (item 4) directs: the
figures are derived again from the aggregation TSVs the report was built from, and
each derived figure must appear in the report's text. There is no general checker to
keep in step with a changing report -- the next report gets its own script, next to
this one.

The report and its TSVs live outside every checkout, so the directory holding them
is read from ``REPORT_DIR``. It has no default: this repository is public, and the
report directory is not a path to write into tracked source.

Run on a compute node (compute on the login node is not allowed here)::

    sbatch --job-name=mc-cmp-verify-1208 --partition=gpu --cpus-per-task=4 \\
           --time=00:10:00 --output=workflows/slurm-logs/%x-%j.out \\
           --error=workflows/slurm-logs/%x-%j.out \\
           --wrap "REPORT_DIR=<report dir> <main checkout>/miniconda/bin/python -I \\
                   scripts/verify_compounds_report_2026_12_08.py"

Exit status is 0 when every derived figure was found in the report, 1 otherwise.
"""

import collections
import csv
import datetime
import io
import os
import sys

REPORT_DIR = os.environ.get("REPORT_DIR")
if not REPORT_DIR:
    sys.exit("set REPORT_DIR to the directory holding the report and its TSVs")


def path(name):
    return os.path.join(REPORT_DIR, name)


REPORT = path("compounds-batch-sweep-progress-2026-12-08.md")
CURVES = path("rt1-compounds-batch-sweep-curves-bert-2026-12-08.tsv")
SUMMARY = path("rt1-compounds-batch-sweep-summary-bert-2026-12-08.tsv")
SUMMARY7 = path("rt1-compounds-batch-sweep-summary-bert-2026-12-07.tsv")
CELLS = path("rt1-compounds-batch-sweep-cells-bert-2026-12-08.tsv")
ARMTABLE = path("rt1-compounds-batch-sweep-armtable-bert-2026-12-08.tsv")
SPREAD = path("rt1-compounds-batch-sweep-spread-bert-2026-12-08.tsv")

JUDGED = "eval_loss_mask"
THRESHOLD = 2.4733

#: The consumption window the report's section 10 quotes, pinned to the minute so
#: the figure is reproducible: a window that ends at "now" gives a different number
#: every time it is checked.
WINDOW_FROM = datetime.datetime(2026, 12, 7, 14, 0, 0)
WINDOW_TO = datetime.datetime(2026, 12, 8, 15, 6, 0)
RUNNING_ARMS = 6
GPUS_PER_NODE = 4

#: When the two summaries were generated. The step rates, and the costs derived from
#: them, are the distance between these two readings.
READ_7 = datetime.datetime.fromisoformat("2026-12-07T13:42:30+09:00")
READ_8 = datetime.datetime.fromisoformat("2026-12-08T15:03:38+09:00")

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
    """The one summary row for an arm, matched on the rate's value not its spelling."""
    return next(
        row for row in table
        if (row["size"], int(row["batch"])) == (size, batch)
        and abs(float(row["lr"]) - lr) < 1e-12
    )


def running_min(key, upto):
    values = [v for step, v in SER[key] if step <= upto]
    return min(values) if values else None


SER = series()
SUM = rows(SUMMARY)
SUM7 = rows(SUMMARY7)

#: (size, batch, rate) of the arms that were still running when the report was
#: written, and for the medium and xl cells the rate each is read against.
LIVE = [
    ("medium", 256, 2.48e-04),
    ("medium", 512, 3.51e-04),
    ("medium", 1024, 4.96e-04),
    ("xl", 256, 1.99e-05),
    ("xl", 512, 2.82e-05),
    ("xl", 1024, 3.98e-05),
]
RIVALS = {
    ("medium", 256): 1.77e-04,
    ("medium", 1024): 3.54e-04,
    ("xl", 256): 1.42e-05,
    ("xl", 512): 2.01e-05,
    ("xl", 1024): 2.85e-05,
}

print("### 1. how many arms are in each state (section 5)")
ended = collections.Counter(row["ended"] for row in SUM)
check("arms with output", thousands(len(SUM)))
check("reached budget", str(ended["budget"]))
check("collapse-stopped", str(ended["collapse-stop"]))
check("running", str(ended["running"]))

print("\n### 2. where each running arm has got to (section 5)")
for size, batch, lr in LIVE:
    row = arm(size, batch, lr, SUM)
    reached, planned = int(row["steps_reached"]), int(row["steps_planned"])
    points = SER[(size, batch, lr)]
    low = min(v for _, v in points)
    tag = f"{size} b{batch}"
    check(f"{tag} step", f"{thousands(reached)} / {thousands(planned)}")
    check(f"{tag} fraction", f"{reached / planned * 100:.1f} %")
    check(f"{tag} running minimum", f"{low:.6f}")
    check(f"{tag} minimum at", thousands(min(s for s, v in points if v == low)))

print("\n### 3. the medium b512 series that is climbing (section 6)")
P512 = SER[("medium", 512, 3.51e-04)]
for step in range(73000, 86000, 1000):
    value = next(v for s, v in P512 if s == step)
    check(f"b512 step {step}", f"| {thousands(step)} | {value:.6f}")
over = [(s, v) for s, v in P512 if v > THRESHOLD]
assert len(over) == 1, f"expected one point over the threshold, got {over}"
check("one point over the threshold", "1 点だけ")
check("the point just under", f"{next(v for s, v in P512 if s == 84000):.6f}")
check("grace steps", f"11,520,000 ブロック ÷ 512 = {thousands(11520000 // 512)}")
check("the step it would stop at", f"step {thousands(over[0][0] + 4000)} で止まる")
check("how far 84,000 sits under", f"{THRESHOLD - next(v for s, v in P512 if s == 84000):.4f}")

print("\n### 4. the gap to the x2.0 arm, and the b2048 precedent (section 7)")
for size, batch in (("medium", 256), ("medium", 1024)):
    lr = next(r for s, b, r in LIVE if (s, b) == (size, batch))
    cur = SER[(size, batch, lr)][-1][0]
    mine = running_min((size, batch, lr), cur)
    theirs = running_min((size, batch, RIVALS[(size, batch)]), cur)
    check(f"{size} b{batch} x2.8 value", f"{mine:.6f}")
    check(f"{size} b{batch} x2.0 at the same step", f"{theirs:.6f}")
    check(f"{size} b{batch} gap", f"+{mine - theirs:.6f}")

HI, LO, BUDGET = ("medium", 2048, 5.01e-04), ("medium", 2048, 3.51e-04), 56250
for fraction in (0.300, 0.373, 0.400, 0.600, 0.800, 1.000):
    step = int(BUDGET * fraction)
    gap = running_min(HI, step) - running_min(LO, step)
    check(f"precedent at {fraction:.1%}", f"| {fraction * 100:.1f} % | {gap:+.6f} |")
flip, previous = None, None
for step, _ in SER[HI]:
    gap = running_min(HI, step) - running_min(LO, step)
    if previous is not None and previous > 0 >= gap:
        flip = step
        break
    previous = gap
check("precedent flip step", f"step {thousands(flip)}")
check("precedent flip fraction", f"{flip / BUDGET * 100:.1f} %")

print("\n### 5. the xl arms against their cells (section 8)")
for batch in (256, 512, 1024):
    lr = next(r for s, b, r in LIVE if (s, b) == ("xl", batch))
    rival = RIVALS[("xl", batch)]
    cur = SER[("xl", batch, lr)][-1][0]
    mine = running_min(("xl", batch, lr), cur)
    same_step = running_min(("xl", batch, rival), cur)
    reached = min(v for _, v in SER[("xl", batch, rival)])
    check(f"xl b{batch} running", f"{mine:.6f}")
    check(f"xl b{batch} cell's reached best", f"{reached:.6f}")
    check(f"xl b{batch} vs reached", f"{mine - reached:+.6f}")
    check(f"xl b{batch} vs same step", f"{mine - same_step:+.6f}")

print("\n### 6. the per-size minimum (section 8)")
best = {}
for row in SUM:
    value = float(row["best_value"])
    if row["size"] not in best or value < best[row["size"]][0]:
        best[row["size"]] = (value, row["batch"], row["lr"])
for size in ("small", "medium", "large", "xl"):
    value, batch, lr = best[size]
    check(f"{size} minimum", f"| {batch} | {lr} | {value:.6f} |")

print("\n### 7. consumption (section 10)")
hours = (WINDOW_TO - WINDOW_FROM).total_seconds() / 3600
node_hours = RUNNING_ARMS * hours
check("window", f"{hours:.2f} 時間")
check("node hours", f"{node_hours:.1f} ノード時間")
check("gpu hours", f"{node_hours * GPUS_PER_NODE:.0f} GPU")

print("\n### 8. step rates and what a further stage would cost (sections 7, 8, 12)")
interval = (READ_8 - READ_7).total_seconds() / 3600
costs, left_hours, rates = {}, {}, {}
for size, batch, lr in LIVE:
    row = arm(size, batch, lr, SUM)
    was = int(arm(size, batch, lr, SUM7)["steps_reached"])
    rate = (int(row["steps_reached"]) - was) / interval
    planned = int(row["steps_planned"])
    rates[(size, batch)] = rate
    left_hours[(size, batch)] = (planned - int(row["steps_reached"])) / rate
    costs[(size, batch)] = planned / rate * GPUS_PER_NODE
check("b512 rate", f"{rates[('medium', 512)]:,.0f} step/時")
for batch in (256, 1024):
    row = arm("medium", batch, next(r for s, b, r in LIVE if (s, b) == ("medium", batch)), SUM)
    check(
        f"medium b{batch} steps left",
        thousands(int(row["steps_planned"]) - int(row["steps_reached"])),
    )
xl_left = sum(left_hours[("xl", b)] for b in (256, 512, 1024)) * GPUS_PER_NODE
check("xl remaining gpu hours", f"{xl_left:,.0f} GPU 時間")
check("xl per-arm hours low", f"{min(left_hours[('xl', b)] for b in (256, 512, 1024)):.0f}")
check("xl per-arm hours high", f"{max(left_hours[('xl', b)] for b in (256, 512, 1024)):.0f}")
check(
    "xl next stage total",
    f"{round(sum(costs[('xl', b)] for b in (256, 512, 1024)), -1):,.0f} GPU 時間",
)
for batch in (256, 512, 1024):
    check(f"xl b{batch} next stage", f"{costs[('xl', batch)]:.0f}")
check(
    "medium next stage total",
    f"{sum(costs[('medium', b)] for b in (256, 512, 1024)):,.0f} GPU 時間",
)
for batch in (256, 512, 1024):
    check(f"medium b{batch} next stage", f"{costs[('medium', batch)]:.0f}")
check(
    "medium next stage without b512",
    f"{costs[('medium', 256)] + costs[('medium', 1024)]:,.0f} GPU 時間",
)

print("\n### 9. attachment row counts (section 11)")
check("curves rows", thousands(len(rows(CURVES))))
check("summary rows", f"{len(SUM)} 行")
check("armtable rows", f"{len(rows(ARMTABLE))} 行")
check("cells rows", f"{len(rows(CELLS))} 行")
check("spread rows", f"{len(rows(SPREAD))} 行")

print("\n### 10. the armtable's mark on medium b512 (section 6)")
marked = arm("medium", 512, 3.51e-04, rows(ARMTABLE))
check("the mark", marked["mark"])
check("band spread", marked["band_spread"])

print(f"\nmismatches: {len(FAILS)}")
for label, text in FAILS:
    print(f"  MISSING  {label}: {text}")
sys.exit(1 if FAILS else 0)
