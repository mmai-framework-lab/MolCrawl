# GPU Utilization, Power and Energy of a Training Run

Every training run samples its own GPUs. Nothing has to be started by hand. The seven
trainers under `molcrawl/models/` (GPT-2, BERT, Llama, RoBERTa, ESM-2, DNABERT-2,
ChemBERTa-2) start it just before the first step, so it applies to every launcher and
every modality, and to fine-tuning through the same entry points.

| Environment variable | Default | |
|---|---|---|
| `MOLCRAWL_GPU_MONITOR` | on | `0`, `false`, `no` or `off` turns it off |
| `MOLCRAWL_GPU_MONITOR_INTERVAL` | `30` | seconds between samples, at least 1 |

A job runs the code of the checkout it was submitted from. One submitted from a commit
older than this feature records nothing.

## What is written

`<output_dir>/gpu-metrics/`. Each start of the trainer adds its own files, so resuming
never touches earlier ones. `<id>` is job, restart count, node, UTC start and process.

| File | Contents |
|---|---|
| `gpu-util-<id>.csv` | one line per GPU per sample, no header: timestamp, index, GPU and memory utilization (%), memory used and total (MiB), power draw and limit (W), SM clock and its maximum (MHz), temperature (°C) |
| `gpu-segment-<id>.json` | job, `SEGMENT`, node, config, parameter counts, global batch, steps run |
| `gpu-sampler-<id>.log` | sampling failures; normally empty |
| `rt1-gpu-segments.tsv` | one row per GPU per segment |
| `gpu-summary.json` | totals for the run |

One sampler runs per node. It exits within about a second of the trainer, killed or not.
If sampling fails, the run prints a warning and trains on.

The last two files are rewritten whenever training ends. A job killed at its time limit
may not get that far. Its samples are kept and the next segment's summary includes them;
if there is no next segment, write it by hand:

```bash
python scripts/summarize_gpu_utilization.py --run <output_dir>
```

## Comparing runs

```bash
python scripts/summarize_gpu_utilization.py --run <a> --run <b> --out rt1-<name>.tsv
```

gives one row per run, with energy beside PF-days, model size and global batch.

## Reading the numbers

- **`energy_kwh`** is the GPUs' power integrated over the timestamps. It excludes CPU,
  network and cooling. Time between jobs is not counted. A stretch with readings more
  than 2.5 intervals apart is left out and shown in `gaps` and `excluded_s`. `coverage`
  is the share of the time that was measured; below 1, the energy is a lower bound.
- **`missing_power`** counts samples without a power reading. A single one is bridged.
- **`pf_days_recorded`** is what the recorded segments computed, including steps repeated
  after a resume. `kwh_per_pf_day` uses this one, and is empty if a segment has no samples.
- **`pf_days_cumulative`** is where the run stands on its schedule: its last step. It is
  empty if the batch changed between segments.
- PF-days are `6 x N x D / 8.64e19`. `N` leaves out every embedding table. For GPT-2,
  some existing `compounds` tables subtract the position table only, which gives a larger
  `N`; `params_embedding` lists each table so either can be recomputed. `D` is global
  batch x sequence length x steps, so padding counts as tokens.
- **`util_gpu`** says a GPU was not idle, not how much of it was used. Read `power_frac`
  first.

To look at a job already running without this, use `workflows/sample-gpu-utilization.sh`.
