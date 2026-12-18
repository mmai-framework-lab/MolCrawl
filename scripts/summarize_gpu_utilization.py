"""Reduce nvidia-smi samples taken on running jobs to one row per GPU.

``workflows/sample-gpu-utilization.sh`` writes one CSV per job, one line per GPU
per sample. This turns those into the table a report quotes, and prints the same
figures so a job log carries them without the TSV being opened.

What the columns are for, since the obvious one is the least informative:

    util_gpu      the share of the sampling window with at least one kernel resident.
                  It says the GPU is not idle and nothing more: one SM busy of 148
                  reads 100 the same as all of them. Quoted so a reader who expects
                  it can see it, never as the answer to how much of the GPU is used.
    util_mem      the share of the window spent reading or writing device memory.
    power_frac    power.draw over power.limit. The closest single proxy here for how
                  much of the die is switching, and the one to lead with.
    clock_frac    clocks.sm over clocks.max.sm. Below 1 the card is throttling, and
                  every other figure then has a different cause than the code.

Usage:

    python scripts/summarize_gpu_utilization.py --samples <dir> --out rt1-<name>.tsv
        [--label 520525=protein BERT small b256] ...
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_tsv import stamp, write_tsv  # noqa: E402

# The order sample-gpu-utilization.sh asks nvidia-smi for. Kept here rather than
# inferred: a CSV with no header would otherwise be read with silently shifted
# columns the moment the sampler's field list changes.
FIELDS = (
    "timestamp", "index", "utilization.gpu", "utilization.memory",
    "memory.used", "memory.total", "power.draw", "power.limit",
    "clocks.sm", "clocks.max.sm", "temperature.gpu",
)

# What nvidia-smi writes where it has no number. Treated as a missing sample rather
# than as zero, which would quietly drag a mean down.
ABSENT = {"[N/A]", "[Not Supported]", "[Unknown Error]", "N/A", ""}


def parse(path: Path) -> dict[str, list[dict[str, float]]]:
    """Samples from one job's CSV, grouped by GPU index."""
    by_gpu: dict[str, list[dict[str, float]]] = {}
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        if not raw.strip():
            continue
        cells = [c.strip() for c in raw.split(",")]
        if len(cells) != len(FIELDS):
            raise ValueError(
                f"{path.name}:{lineno} has {len(cells)} fields, not {len(FIELDS)}. "
                "The sampler's field list and FIELDS here have gone out of step; "
                "fix both rather than loosening this."
            )
        row = dict(zip(FIELDS, cells))
        got: dict[str, float] = {}
        for key in FIELDS[2:]:
            if row[key] not in ABSENT:
                got[key] = float(row[key])
        by_gpu.setdefault(row["index"], []).append(got)
    return by_gpu


def _mean(samples: list[dict[str, float]], key: str) -> float | None:
    vals = [s[key] for s in samples if key in s]
    return statistics.fmean(vals) if vals else None


def _min(samples: list[dict[str, float]], key: str) -> float | None:
    vals = [s[key] for s in samples if key in s]
    return min(vals) if vals else None


def _fmt(value: float | None, places: int) -> str:
    # R10: a missing value is an empty cell, not a marker that reads as a number.
    return "" if value is None else f"{value:.{places}f}"


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den in (None, 0):
        return None
    return num / den


def summarize(sample_dir: Path, labels: dict[str, str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(sample_dir.glob("gpu-util-*.csv")):
        job = path.stem[len("gpu-util"):].lstrip("-")
        by_gpu = parse(path)
        if not by_gpu:
            raise ValueError(f"{path.name} holds no samples")
        for gpu in sorted(by_gpu, key=int):
            got = by_gpu[gpu]
            power, limit = _mean(got, "power.draw"), _mean(got, "power.limit")
            clock, clock_max = _mean(got, "clocks.sm"), _mean(got, "clocks.max.sm")
            rows.append({
                "job": job,
                "label": labels.get(job, ""),
                "gpu": gpu,
                "samples": str(len(got)),
                "util_gpu_mean": _fmt(_mean(got, "utilization.gpu"), 1),
                "util_gpu_min": _fmt(_min(got, "utilization.gpu"), 1),
                "util_mem_mean": _fmt(_mean(got, "utilization.memory"), 1),
                "power_w_mean": _fmt(power, 1),
                "power_limit_w": _fmt(limit, 0),
                "power_frac": _fmt(_ratio(power, limit), 3),
                "clock_sm_mean_mhz": _fmt(clock, 0),
                "clock_frac": _fmt(_ratio(clock, clock_max), 3),
                "mem_used_mib": _fmt(_mean(got, "memory.used"), 0),
                "mem_total_mib": _fmt(_mean(got, "memory.total"), 0),
                "temp_c_mean": _fmt(_mean(got, "temperature.gpu"), 1),
                "source": path.name,
            })
    if not rows:
        raise SystemExit(f"no gpu-util-*.csv under {sample_dir}")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label", action="append", default=[],
                    help="JOBID=what the job is, repeatable")
    args = ap.parse_args(argv)

    labels = {}
    for item in args.label:
        job, _, name = item.partition("=")
        labels[job.strip()] = name.strip()

    rows = summarize(args.samples, labels)
    columns = list(rows[0])
    write_tsv(args.out, columns, rows, {
        "model": "several (column: label) -- one row per GPU of a running job",
        "source": f"nvidia-smi samples under {args.samples.name}, "
                  "taken inside each job by workflows/sample-gpu-utilization.sh",
        "generated": stamp("scripts/summarize_gpu_utilization.py"),
        "note": "util_gpu is time with a kernel resident, not how much of the GPU "
                "that kernel used; power_frac is the proxy to read first",
    })

    width = max(len(r["label"] or r["job"]) for r in rows)
    print(f"{'run':{width}}  gpu  util_gpu  util_mem  power/limit   clock")
    for r in rows:
        print(f"{r['label'] or r['job']:{width}}  {r['gpu']:>3}  "
              f"{r['util_gpu_mean']:>7}%  {r['util_mem_mean']:>7}%  "
              f"{r['power_w_mean']:>6}/{r['power_limit_w']:<5}W "
              f"({float(r['power_frac']):.0%})  {r['clock_frac']}")
    print(f"\nwrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
