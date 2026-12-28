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

    energy_kwh    power.draw integrated over the timestamps, trapezoid by trapezoid.
                  Only stretches the samples cover: where two readings are more than
                  MAX_GAP intervals apart the stretch is left out and its length goes
                  in excluded_s, so the figure is a lower bound with its shortfall
                  stated. Files are integrated separately, so the time between the
                  segments of a run is never counted. GPU only -- no CPU, no cooling.

Usage:

    python scripts/summarize_gpu_utilization.py --samples <dir> --out rt1-<name>.tsv
        [--label 520525=protein BERT small b256] ...

    # A run the trainers recorded themselves (molcrawl/core/gpu_monitor.py): writes
    # rt1-gpu-segments.tsv and gpu-summary.json into <output_dir>/gpu-metrics/.
    # The sampler does this when training ends; repeat it by hand for a run whose last
    # job was killed.
    python scripts/summarize_gpu_utilization.py --run <output_dir>

    # Several runs side by side, one row each: energy beside PF-days, model size, batch.
    python scripts/summarize_gpu_utilization.py --run <a> --run <b> --out rt1-<name>.tsv
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime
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
ABSENT = {"N/A", ""}

# In sampling intervals. One dropped sample is bridged; two in a row are a hole.
MAX_GAP = 2.5

# Floating-point operations in one PF-day, and per parameter per token (AGENTS.md).
PF_DAY = 8.64e19
FLOP_PER_PARAM_TOKEN = 6


def _absent(cell: str) -> bool:
    # nvidia-smi brackets every such marker: [N/A], [Not Supported], [GPU is lost], ...
    return cell in ABSENT or cell.startswith("[")


def _seconds(stamp_text: str) -> float:
    """nvidia-smi's local timestamp as seconds; only differences of these are used."""
    return (datetime.fromisoformat(stamp_text.replace("/", "-")) - datetime(1970, 1, 1)).total_seconds()


def parse(path: Path) -> dict[str, list[dict[str, float]]]:
    """Samples from one job's CSV, grouped by GPU index."""
    by_gpu: dict[str, list[dict[str, float]]] = {}
    text = path.read_text()
    lines = text.splitlines()
    if lines and not text.endswith("\n"):
        # The sampler was killed in the middle of a line. Every whole one is good.
        lines.pop()
    for lineno, raw in enumerate(lines, start=1):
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
        got: dict[str, float] = {"timestamp": _seconds(row["timestamp"])}
        for key in FIELDS[2:]:
            if not _absent(row[key]):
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


def energy(samples: list[dict[str, float]], interval: float | None = None,
           span: tuple[float, float] | None = None) -> dict[str, float]:
    """Integrate one GPU's power over one file's samples.

    ``span`` is when the trainer was known to be running. A sampler that died early
    leaves no hole between its samples, only an absence after them.

    Returns the energy, the seconds it covers, the seconds left out because the
    readings around them were too far apart, and how many of each kind of hole.
    """
    # Keyed by time, so a line that is there twice adds nothing.
    by_time = {s["timestamp"]: s for s in samples}
    times = sorted(by_time)
    if interval is None and len(times) > 1:
        interval = statistics.median(b - a for a, b in zip(times, times[1:]))
    out = {
        "energy_kwh": 0.0, "covered_s": 0.0, "excluded_s": 0.0, "gaps": 0,
        "missing_power": sum("power.draw" not in s for s in by_time.values()),
    }
    if not times:
        return out
    begin, end = times[0], times[-1]
    if span is not None:
        begin, end = min(begin, span[0]), max(end, span[1])
    powered = [t for t in times if "power.draw" in by_time[t]]
    if not powered:
        out.update(excluded_s=end - begin, gaps=1)
        return out
    # The first and last interval of a segment are never bracketed by readings. That is
    # ordinary; more than MAX_GAP of it is a hole like any other.
    for edge in (powered[0] - begin, end - powered[-1]):
        if edge > MAX_GAP * (interval or 0):
            out["excluded_s"] += edge
            out["gaps"] += 1
    joules = 0.0
    for a, b in zip(powered, powered[1:]):
        if b - a > MAX_GAP * interval:
            out["excluded_s"] += b - a
            out["gaps"] += 1
            continue
        joules += (by_time[a]["power.draw"] + by_time[b]["power.draw"]) / 2 * (b - a)
        out["covered_s"] += b - a
    out["energy_kwh"] = joules / 3.6e6
    return out


def pf_days(params: float | None, tokens: float | None) -> float | None:
    if not params or tokens is None:
        return None
    return FLOP_PER_PARAM_TOKEN * params * tokens / PF_DAY


def summarize_run(run_dir: Path) -> tuple[list[dict[str, str]], dict]:
    """One row per GPU per segment, and the run's totals, from ``<run_dir>/gpu-metrics``."""
    where = run_dir / "gpu-metrics"
    segments = []
    for path in sorted(where.glob("gpu-segment-*.json")):
        meta = json.loads(path.read_text())
        csv = where / f"gpu-util-{meta['id']}.csv"
        by_gpu = parse(csv) if csv.exists() else {}
        segments.append((meta, csv, by_gpu))
    if not segments:
        raise SystemExit(f"no gpu-segment-*.json under {where}")
    segments.sort(key=lambda s: (s[0]["started"], s[0]["node"]))

    # Global rank 0 opens a segment and records its steps. The other nodes of a job write
    # their samples only, and belong to the segment that started nearest to them.
    leads = [m for m, _csv, _g in segments if "steps_run" in m]

    def number(meta: dict) -> int:
        same = [i for i, m in enumerate(leads) if (m["job"], m["restart"]) == (meta["job"], meta["restart"])]
        if not same:
            return 0
        at = datetime.fromisoformat(meta["started"])
        return 1 + min(same, key=lambda i: abs(datetime.fromisoformat(leads[i]["started"]) - at))

    rows: list[dict[str, str]] = []
    total = {"energy_kwh": 0.0, "covered_s": 0.0, "excluded_s": 0.0, "gaps": 0, "missing_power": 0}
    segments_without_samples = []
    for meta, csv, by_gpu in segments:
        span = (_seconds(meta["alive_from"]), _seconds(meta["alive_until"]))
        if not by_gpu:
            segments_without_samples.append(meta["id"])
        for gpu in sorted(by_gpu, key=int):
            got = by_gpu[gpu]
            used = energy(got, meta.get("interval_s"), span)
            for name in total:
                total[name] += used[name]
            rows.append({
                "job": meta["job"],
                "segment": str(meta.get("segment") or number(meta)),
                "restart": str(meta["restart"]),
                "node": meta["node"],
                "gpu": gpu,
                "started": meta["started"],
                "samples": str(len(got)),
                "missing_power": str(used["missing_power"]),
                "gaps": str(used["gaps"]),
                "covered_s": _fmt(used["covered_s"], 0),
                "excluded_s": _fmt(used["excluded_s"], 0),
                "energy_kwh": _fmt(used["energy_kwh"], 4),
                **_statistics(got),
                "source": csv.name,
            })

    lead = leads[-1] if leads else {}
    n = lead.get("params_non_embedding")
    per_step, last = lead.get("tokens_per_step"), lead.get("last_step")
    tokens = None
    if leads and all(m.get("tokens_per_step") for m in leads):
        tokens = sum(m["tokens_per_step"] * m["steps_run"] for m in leads)
    spent = pf_days(n, tokens)
    one_batch = len({m.get("tokens_per_step") for m in leads}) == 1
    wall = total["covered_s"] + total["excluded_s"]
    complete = not segments_without_samples and total["covered_s"] > 0
    run = {
        "run": run_dir.name,
        "config": lead.get("config"),
        "modality": lead.get("modality"),
        "params_total": lead.get("params_total"),
        "params_non_embedding": n,
        "params_embedding": lead.get("params_embedding"),
        "global_batch": lead.get("global_batch"),
        "seq_len": lead.get("seq_len"),
        "segments": len(leads),
        "last_step": last,
        # The run's position on its own schedule, which is what a figure's axis uses...
        # Not derivable from the last step when the batch changed on the way there.
        "pf_days_cumulative": pf_days(n, per_step * last) if per_step and one_batch else None,
        # ...and what the recorded segments computed, including steps done twice because
        # a job was cut after its last checkpoint. Energy belongs beside this one.
        "pf_days_recorded": spent,
        "gpu_hours_covered": total["covered_s"] / 3600,
        "excluded_s": total["excluded_s"],
        "coverage": _ratio(total["covered_s"], wall),
        "gaps": total["gaps"],
        "missing_power": total["missing_power"],
        "segments_without_samples": segments_without_samples,
        "energy_kwh": total["energy_kwh"] if total["covered_s"] > 0 else None,
        # Left empty when a segment has steps but no samples: the ratio would divide
        # the energy of some of the run by the compute of all of it.
        "kwh_per_pf_day": _ratio(total["energy_kwh"], spent) if complete else None,
    }
    return rows, run


def write_run(run_dir: Path) -> dict:
    rows, run = summarize_run(run_dir)
    where = run_dir / "gpu-metrics"
    if rows:
        write_tsv(where / "rt1-gpu-segments.tsv", list(rows[0]), rows, {
            "model": run["config"] or run["run"],
            "run": run["run"],
            "source": "gpu-util-*.csv beside this file, taken by molcrawl/core/gpu_monitor.py",
            "generated": stamp("scripts/summarize_gpu_utilization.py"),
            "note": "energy_kwh covers covered_s only; excluded_s is time inside the segment "
                    "with no usable power reading",
        })
    tmp = where / "gpu-summary.tmp"
    tmp.write_text(json.dumps(run, indent=2) + "\n")
    os.replace(tmp, where / "gpu-summary.json")
    return run


COMPARE = (
    "run", "modality", "config", "params_total", "params_non_embedding", "global_batch",
    "seq_len", "segments", "last_step", "pf_days_cumulative", "pf_days_recorded",
    "gpu_hours_covered", "excluded_s", "coverage", "gaps", "missing_power", "energy_kwh", "kwh_per_pf_day",
)


def _cells(run: dict) -> dict[str, str | None]:
    return {k: f"{run[k]:.6g}" if isinstance(run[k], float) else run[k] for k in COMPARE}


def _statistics(got: list[dict[str, float]]) -> dict[str, str]:
    """The utilization columns, the same whichever sampler took the samples."""
    power, limit = _mean(got, "power.draw"), _mean(got, "power.limit")
    clock, clock_max = _mean(got, "clocks.sm"), _mean(got, "clocks.max.sm")
    return {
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
        "temp_c_max": _fmt(max((s["temperature.gpu"] for s in got if "temperature.gpu" in s), default=None), 0),
    }


def summarize(sample_dir: Path, labels: dict[str, str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(sample_dir.glob("gpu-util-*.csv")):
        job = path.stem[len("gpu-util"):].lstrip("-")
        by_gpu = parse(path)
        if not by_gpu:
            raise ValueError(f"{path.name} holds no samples")
        for gpu in sorted(by_gpu, key=int):
            got = by_gpu[gpu]
            rows.append({
                "job": job,
                "label": labels.get(job, ""),
                "gpu": gpu,
                "samples": str(len(got)),
                **_statistics(got),
                "source": path.name,
            })
    if not rows:
        raise SystemExit(f"no gpu-util-*.csv under {sample_dir}")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--samples", type=Path, help="directory of gpu-util-<job>.csv")
    what.add_argument("--run", type=Path, action="append",
                      help="output directory of a run that recorded itself, repeatable")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--label", action="append", default=[],
                    help="JOBID=what the job is, repeatable")
    args = ap.parse_args(argv)

    if args.run:
        runs = [write_run(d) for d in args.run]
        for run in runs:
            print(json.dumps(_cells(run)))
        if args.out:
            write_tsv(args.out, list(COMPARE), [_cells(r) for r in runs], {
                "model": "several (column: config)",
                "source": "gpu-metrics/ under each run's output directory",
                "generated": stamp("scripts/summarize_gpu_utilization.py"),
                "note": "PF-days = 6 x params_non_embedding x tokens / 8.64e19; energy is the "
                        "GPUs' alone and covers gpu_hours_covered",
            })
        return 0
    if args.out is None:
        ap.error("--samples needs --out")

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
              f"({float(r['power_frac'] or 'nan'):.0%})  {r['clock_frac']}")
    print(f"\nwrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
