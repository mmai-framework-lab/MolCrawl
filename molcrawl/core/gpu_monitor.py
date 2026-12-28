"""Record GPU utilization, power and temperature for as long as a training run lasts.

``workflows/sample-gpu-utilization.sh`` samples a job somebody chose to look at. On
2026-12-14 that was three runs, and the modalities nobody chose have nothing to compare
against (issue #462). So the trainers start the sampling themselves. They are the one
thing the hundred-odd launchers under ``workflows/`` have in common, and they already
know what a launcher does not: the output directory, the model's size, the global batch
and the step.

One child process per node, started by local rank 0, runs ``nvidia-smi`` on a timer.
It is a separate process so that a hung driver call cannot hold up a training step.
Each start writes its own files under ``<output_dir>/gpu-metrics/``, so a resumed run
adds to the record and never rewrites it:

    gpu-util-<id>.csv       the samples, in the field order of the shell sampler
    gpu-segment-<id>.json   job, segment, node, model size, batch, steps run
    gpu-sampler-<id>.log    what the sampler had to say, normally nothing

``<id>`` is ``<job>-r<restart>-<node>-<UTC start>-p<pid>``. When training ends the sampler runs
``scripts/summarize_gpu_utilization.py --run <output_dir>``. A job killed outright does
not get that far; its samples are kept and the next summary includes them.

Nothing here may stop or fail a run: every entry point catches, warns and carries on.

    MOLCRAWL_GPU_MONITOR=0              turn it off
    MOLCRAWL_GPU_MONITOR_INTERVAL=30    seconds between samples

Standard library only at import time: the sampler runs this file directly.
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Same order as workflows/sample-gpu-utilization.sh and scripts/summarize_gpu_utilization.py;
# test_gpu_monitor.py holds the three in step.
FIELDS = (
    "timestamp", "index", "utilization.gpu", "utilization.memory",
    "memory.used", "memory.total", "power.draw", "power.limit",
    "clocks.sm", "clocks.max.sm", "temperature.gpu",
)

SUBDIR = "gpu-metrics"
DEFAULT_INTERVAL = 30.0
STOP_TIMEOUT = 20.0
OFF = {"0", "false", "no", "off"}


def _warn(message: str) -> None:
    print(f"⚠️  GPU monitor: {message} (training continues)", flush=True)


def _env_int(name: str, default: int = 0) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def resolve_interval() -> float:
    raw = os.environ.get("MOLCRAWL_GPU_MONITOR_INTERVAL", "")
    if not raw:
        return DEFAULT_INTERVAL
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 1:
        _warn(f"MOLCRAWL_GPU_MONITOR_INTERVAL={raw!r} is not a number >= 1; using {DEFAULT_INTERVAL:g}s")
        return DEFAULT_INTERVAL
    return value


def parameter_counts(model) -> dict:
    """Total parameters, and each embedding table on its own.

    PF-days uses N without embeddings, and this repository has two readings of that for
    GPT-2 (whether the token table, tied to the output, counts). The tables are listed
    so either can be recomputed. Tied weights are counted once.
    """
    from torch import nn

    total = sum(p.numel() for p in model.parameters())
    seen: set[int] = set()
    tables = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding) and id(module.weight) not in seen:
            seen.add(id(module.weight))
            tables[name] = module.weight.numel()
    return {
        "params_total": total,
        "params_embedding": tables,
        "params_non_embedding": total - sum(tables.values()),
    }


def _config_identity() -> dict:
    """The config file on the command line, and the modality its directory names."""
    for arg in sys.argv[1:]:
        if arg.endswith(".py") and not arg.startswith("-"):
            parts = Path(arg).parts
            modality = parts[parts.index("configs") + 1] if "configs" in parts[:-2] else None
            return {"config": arg, "modality": modality}
    return {"config": None, "modality": None}


class GpuMonitor:
    """Handle on one segment's sampler. Inert unless :func:`start` gave it something to do."""

    def __init__(self):
        self._proc = None
        self._sidecar = None
        self._meta: dict = {}
        self._last_step = 0
        self._next_write = 0.0
        self._interval = DEFAULT_INTERVAL

    def _write_sidecar(self) -> None:
        # Local time without a zone, as nvidia-smi writes it, because it is compared
        # with those: samples that stop well before this did not cover the segment.
        self._meta["alive_until"] = datetime.now().isoformat(timespec="seconds")
        tmp = self._sidecar.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._meta, indent=2) + "\n")
        os.replace(tmp, self._sidecar)

    def progress(self, step: int) -> None:
        """Note that ``step`` optimizer steps are done. Called every step; writes on the timer."""
        if self._sidecar is None or "steps_run" not in self._meta:
            return
        try:
            step = int(step)
            # A trainer that gives up on a checkpoint goes back to step 0. The steps
            # already run were still run, so count forward moves rather than subtract.
            if step > self._last_step:
                self._meta["steps_run"] += step - self._last_step
            self._last_step = self._meta["last_step"] = step
            now = time.monotonic()
            if now >= self._next_write:
                self._next_write = now + self._interval
                self._write_sidecar()
        except Exception as e:
            self._sidecar = None
            _warn(f"could not record progress: {e}")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if self._sidecar is not None:
                self._meta["ended"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                self._write_sidecar()
            proc.terminate()
            proc.wait(timeout=STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            # It has its signal and leaves by itself once the summary is written.
            _warn("the sampler is still finishing")
        except Exception as e:
            _warn(f"could not stop the sampler cleanly: {e}")


def start(output_dir, *, model=None, global_batch=None, seq_len=None, step=0) -> GpuMonitor:
    """Start sampling this node's GPUs for a run. Never raises.

    Safe to call on every rank: only local rank 0 starts a sampler, and only global rank
    0 records steps, so several nodes do not each claim the same training compute.
    """
    monitor = GpuMonitor()
    try:
        if os.environ.get("MOLCRAWL_GPU_MONITOR", "1").strip().lower() in OFF:
            if _env_int("RANK") == 0:
                print("GPU monitor: off (MOLCRAWL_GPU_MONITOR)", flush=True)
            return monitor
        if _env_int("LOCAL_RANK") != 0:
            return monitor
        if shutil.which("nvidia-smi") is None:
            _warn("no nvidia-smi on this node, nothing is recorded")
            return monitor

        interval = monitor._interval = resolve_interval()
        where = Path(output_dir).resolve() / SUBDIR
        where.mkdir(parents=True, exist_ok=True)

        started = datetime.now(timezone.utc)
        job = os.environ.get("SLURM_JOB_ID") or "local"
        restart = _env_int("SLURM_RESTART_COUNT")
        node = os.environ.get("SLURMD_NODENAME") or os.uname().nodename
        segment_id = re.sub(
            r"[^A-Za-z0-9_.-]", "_",
            f"{job}-r{restart}-{node}-{started:%Y%m%dT%H%M%SZ}-p{os.getpid()}")

        meta = {
            "id": segment_id,
            "job": job,
            # Set by the launchers that chain segments; the others leave it empty and
            # the summary numbers segments by when they started.
            "segment": os.environ.get("SEGMENT") or None,
            "restart": restart,
            "node": node,
            "started": started.isoformat(timespec="seconds"),
            "alive_from": datetime.now().isoformat(timespec="seconds"),
            "interval_s": interval,
            **_config_identity(),
        }
        if _env_int("RANK") == 0:
            if model is not None:
                meta.update(parameter_counts(model))
            meta.update({
                "global_batch": global_batch,
                "seq_len": seq_len,
                "tokens_per_step": global_batch * seq_len if global_batch and seq_len else None,
                "first_step": int(step),
                "last_step": int(step),
                "steps_run": 0,
            })
        monitor._meta = meta
        monitor._last_step = int(step)
        monitor._sidecar = where / f"gpu-segment-{segment_id}.json"
        monitor._write_sidecar()

        csv = where / f"gpu-util-{segment_id}.csv"
        command = [
            sys.executable, "-I", os.path.abspath(__file__),
            "--csv", str(csv), "--interval", str(interval), "--parent", str(os.getpid()),
        ]
        # Slurm sets this to the job's own GPUs. On a machine without Slurm it is what
        # keeps somebody else's GPU out of this run's energy.
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if devices:
            command += ["--devices", devices]
        if _env_int("RANK") == 0:
            command += ["--summarize", str(Path(output_dir).resolve())]
        with open(where / f"gpu-sampler-{segment_id}.log", "x") as log:
            # Its own session, so a signal sent to the trainer's group leaves the
            # sampler to notice by itself and write the summary. Its own output file,
            # because an inherited pipe would keep torchrun waiting on it.
            monitor._proc = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        atexit.register(monitor.stop)
        print(f"GPU monitor: every {interval:g}s -> {csv}", flush=True)
    except Exception as e:
        _warn(f"could not start: {e}")
    return monitor


def install_on_trainer(trainer, seq_len=None) -> None:
    """Attach the monitor to a HuggingFace ``Trainer``. Never raises."""
    try:
        from transformers import TrainerCallback

        class GpuMonitorCallback(TrainerCallback):
            monitor = None

            def on_train_begin(self, args, state, control, **kwargs):
                # A second begin is a restart after a checkpoint failed to load; the
                # sampler from the first is still running and covers it.
                if self.monitor is None:
                    self.monitor = start(
                        args.output_dir,
                        model=trainer.model,
                        global_batch=args.train_batch_size * args.gradient_accumulation_steps * args.world_size,
                        seq_len=seq_len,
                        step=state.global_step,
                    )
                else:
                    self.monitor.progress(state.global_step)

            def on_step_end(self, args, state, control, **kwargs):
                if self.monitor is not None:
                    self.monitor.progress(state.global_step)

            def on_train_end(self, args, state, control, **kwargs):
                if self.monitor is not None:
                    self.monitor.stop()

        trainer.add_callback(GpuMonitorCallback())
    except Exception as e:
        _warn(f"could not attach to the trainer: {e}")


# --- the sampler process -----------------------------------------------------------


def valid_rows(text: str) -> list[str]:
    """The lines that are samples. nvidia-smi reports a lost GPU on stdout, as prose."""
    rows = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) == len(FIELDS) and cells[1].isdigit():
            rows.append(line.strip())
    return rows


def sample_loop(csv_path: Path, interval: float, parent: int, devices: str = "") -> None:
    """Append one line per GPU every ``interval`` seconds until told to stop or orphaned."""
    stopping = False

    def _stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    # A launcher may forward its time-limit warning; the default action would end us.
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)

    command = ["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"]
    if devices:
        command += ["-i", devices]

    failures = 0
    due = time.monotonic()
    # "x": a segment's file is written by the segment that made it and by nothing else.
    with open(csv_path, "x") as out:
        while not stopping and os.getppid() == parent:
            problem = ""
            try:
                got = subprocess.run(command, capture_output=True, text=True, timeout=max(10.0, interval))
                rows = valid_rows(got.stdout)
                if rows:
                    out.write("\n".join(rows) + "\n")
                    out.flush()
                if got.returncode != 0 or not rows:
                    problem = f"nvidia-smi rc={got.returncode}: {(got.stderr or got.stdout).strip()[:300]}"
            except (OSError, subprocess.SubprocessError) as e:
                problem = str(e)
            if problem:
                failures += 1
                if failures == 1 or failures % 100 == 0:
                    print(f"{datetime.now().isoformat(timespec='seconds')} failure {failures}: {problem}", flush=True)
            # Skip ticks that a slow call has already used up rather than bunching them.
            due = max(due + interval, time.monotonic())
            while not stopping and os.getppid() == parent and time.monotonic() < due:
                time.sleep(min(0.5, max(0.0, due - time.monotonic())))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sampler process; started by the trainers.")
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--interval", required=True, type=float)
    ap.add_argument("--parent", required=True, type=int)
    ap.add_argument("--devices", default="")
    ap.add_argument("--summarize", default="")
    args = ap.parse_args(argv)
    sample_loop(args.csv, args.interval, args.parent, args.devices)
    script = Path(__file__).resolve().parents[2] / "scripts" / "summarize_gpu_utilization.py"
    if args.summarize and script.exists():
        return subprocess.run([sys.executable, "-I", str(script), "--run", args.summarize]).returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
