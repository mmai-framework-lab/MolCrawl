"""GPU sampling that the trainers start themselves (issue #462).

What has to hold: a segment adds files and never rewrites one, the sampler does not
outlive the trainer, energy leaves out what was not measured, and no failure in any of
it reaches the training process. A stub ``nvidia-smi`` on PATH stands in for a GPU.
"""

import ast
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from molcrawl.core import gpu_monitor  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "summarize_gpu_utilization", ROOT / "scripts" / "summarize_gpu_utilization.py")
sgu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sgu)

STUB = """#!/bin/sh
now=$(date '+%Y/%m/%d %H:%M:%S.%3N')
echo "$now, 0, 90, 20, 1000, 2000, 600.00, 1200.00, 2000, 2000, 50"
echo "$now, 1, 90, 20, 1000, 2000, [N/A], 1200.00, 2000, 2000, 51"
"""


@pytest.fixture
def env(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "nvidia-smi"
    stub.write_text(STUB)
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("MOLCRAWL_GPU_MONITOR_INTERVAL", "1")
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.setenv("SLURMD_NODENAME", "node1")
    for name in ("RANK", "LOCAL_RANK", "SEGMENT", "SLURM_RESTART_COUNT", "CUDA_VISIBLE_DEVICES",
                 "MOLCRAWL_GPU_MONITOR"):
        monkeypatch.delenv(name, raising=False)
    return stub


def _wait(condition, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.1)
    return False


def _samples(run):
    return sorted((run / "gpu-metrics").glob("gpu-util-*.csv"))


def test_field_lists_agree():
    assert gpu_monitor.FIELDS == sgu.FIELDS


def test_a_run_records_itself_and_is_summarized_on_stop(env, tmp_path):
    run = tmp_path / "run"
    m = gpu_monitor.start(run, global_batch=8, seq_len=16, step=0)
    assert _wait(lambda: _samples(run) and _samples(run)[0].read_text().count("\n") >= 4)
    for step in range(1, 6):
        m.progress(step)
    proc = m._proc
    m.stop()
    assert proc.poll() == 0
    summary = json.loads((run / "gpu-metrics/gpu-summary.json").read_text())
    assert summary["last_step"] == 5
    assert summary["segments"] == 1
    assert summary["energy_kwh"] > 0
    assert summary["missing_power"] >= 2  # GPU 1 never reports power
    assert (run / "gpu-metrics/rt1-gpu-segments.tsv").exists()


def test_a_resumed_run_keeps_the_earlier_samples(env, tmp_path, monkeypatch):
    run = tmp_path / "run"
    first = gpu_monitor.start(run, global_batch=8, seq_len=16)
    assert _wait(lambda: _samples(run) and _samples(run)[0].stat().st_size)
    first.progress(10)
    first.stop()
    before = {p: p.read_bytes() for p in _samples(run)}
    monkeypatch.setenv("SLURM_JOB_ID", "112")
    second = gpu_monitor.start(run, global_batch=8, seq_len=16, step=10)
    assert _wait(lambda: len(_samples(run)) == 2 and all(p.stat().st_size for p in _samples(run)))
    second.progress(15)
    second.stop()
    assert all(p.read_bytes() == b for p, b in before.items())
    summary = json.loads((run / "gpu-metrics/gpu-summary.json").read_text())
    assert (summary["segments"], summary["last_step"]) == (2, 15)


def test_the_sampler_leaves_when_the_trainer_is_killed(env, tmp_path):
    run = tmp_path / "run"
    code = (
        "import sys, time; sys.path.insert(0, sys.argv[1])\n"
        "from molcrawl.core import gpu_monitor\n"
        "m = gpu_monitor.start(sys.argv[2]); print('PID', m._proc.pid, flush=True); time.sleep(60)\n"
    )
    trainer = subprocess.Popen([sys.executable, "-c", code, str(ROOT), str(run)],
                               stdout=subprocess.PIPE, text=True)
    try:
        pid = next(int(line.split()[1]) for line in trainer.stdout if line.startswith("PID"))
        assert _wait(lambda: _samples(run) and _samples(run)[0].stat().st_size)
    finally:
        trainer.send_signal(signal.SIGKILL)
        trainer.wait()

    def gone():
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
        except FileNotFoundError:
            return True

    assert _wait(gone)


@pytest.mark.parametrize("value", ["0", "false", "OFF"])
def test_opt_out(env, tmp_path, monkeypatch, value):
    monkeypatch.setenv("MOLCRAWL_GPU_MONITOR", value)
    m = gpu_monitor.start(tmp_path / "run")
    m.progress(1)
    m.stop()
    assert not (tmp_path / "run").exists()


def test_one_sampler_per_node(env, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("RANK", "1")
    assert gpu_monitor.start(tmp_path / "run")._proc is None
    assert not (tmp_path / "run").exists()


def test_failures_warn_and_do_not_raise(env, tmp_path, monkeypatch, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("")
    m = gpu_monitor.start(blocker / "run")
    m.progress(1)
    m.stop()
    assert "training continues" in capsys.readouterr().out
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert gpu_monitor.start(tmp_path / "run")._proc is None
    assert "no nvidia-smi" in capsys.readouterr().out


def test_a_failing_nvidia_smi_does_not_end_the_sampler(env, tmp_path):
    env.write_text("#!/bin/sh\necho 'Unable to determine the device handle: GPU is lost'\nexit 15\n")
    run = tmp_path / "run"
    m = gpu_monitor.start(run)
    log = next((run / "gpu-metrics").glob("*.log"))
    assert _wait(lambda: "GPU is lost" in log.read_text())
    assert m._proc.poll() is None
    m.stop()
    assert _samples(run)[0].read_text() == ""


@pytest.mark.parametrize("raw", ["abc", "0", "nan", "-5"])
def test_a_bad_interval_falls_back(monkeypatch, raw):
    monkeypatch.setenv("MOLCRAWL_GPU_MONITOR_INTERVAL", raw)
    assert gpu_monitor.resolve_interval() == gpu_monitor.DEFAULT_INTERVAL


def test_steps_count_forward_only():
    m = gpu_monitor.GpuMonitor()
    m._sidecar, m._meta, m._last_step = Path("/unused"), {"steps_run": 0}, 100
    m._next_write = float("inf")
    for step in (101, 102, 0, 1, 2):  # the checkpoint was given up on after 102
        m.progress(step)
    assert m._meta["steps_run"] == 4
    assert m._meta["last_step"] == 2


def test_parameter_counts_take_embeddings_out_and_tied_weights_once():
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = torch.nn.Embedding(10, 4)
            self.wpe = torch.nn.Embedding(5, 4)
            self.body = torch.nn.Linear(4, 4)
            self.head = torch.nn.Linear(4, 10, bias=False)
            self.head.weight = self.wte.weight

    got = gpu_monitor.parameter_counts(Tiny())
    assert got["params_embedding"] == {"wte": 40, "wpe": 20}
    assert got["params_non_embedding"] == 20
    assert got["params_total"] == 80


def test_the_trainer_callback_follows_train(env, tmp_path):
    pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace as NS

    added = []
    trainer = NS(model=torch.nn.Linear(2, 2), add_callback=added.append)
    gpu_monitor.install_on_trainer(trainer, seq_len=16)
    (cb,) = added
    args = NS(output_dir=str(tmp_path / "run"), train_batch_size=2, gradient_accumulation_steps=3, world_size=4)
    cb.on_train_begin(args, NS(global_step=7), None)
    cb.on_step_end(args, NS(global_step=8), None)
    cb.on_train_end(args, NS(global_step=8), None)
    meta = json.loads(next((tmp_path / "run/gpu-metrics").glob("gpu-segment-*.json")).read_text())
    assert (meta["global_batch"], meta["tokens_per_step"]) == (24, 384)
    assert (meta["first_step"], meta["last_step"], meta["steps_run"]) == (7, 8, 1)


# --- energy ---

T0 = datetime(2026, 12, 28, 12, 0, 0)


def _line(offset, power="1000.00", gpu=0):
    return f"{T0 + timedelta(seconds=offset):%Y/%m/%d %H:%M:%S}.000, {gpu}, 90, 20, 1, 2, {power}, 1200.00, 2000, 2000, 50"


def _segment(run, name, lines, *, start, end, steps, first=0, **extra):
    where = run / "gpu-metrics"
    where.mkdir(parents=True, exist_ok=True)
    (where / f"gpu-util-{name}.csv").write_text("".join(x + "\n" for x in lines))
    meta = {
        "id": name, "job": name, "segment": None, "restart": 0, "node": "n", "interval_s": 30,
        "started": f"{(T0 + timedelta(seconds=start)).isoformat()}+00:00",
        "alive_from": (T0 + timedelta(seconds=start)).isoformat(),
        "alive_until": (T0 + timedelta(seconds=end)).isoformat(),
        "config": "configs/rna/bert_small.py", "modality": "rna",
        "params_total": 1200, "params_non_embedding": 1000, "global_batch": 2, "seq_len": 5,
        "tokens_per_step": 10, "first_step": first, "last_step": first + steps, "steps_run": steps,
        **extra,
    }
    (where / f"gpu-segment-{name}.json").write_text(json.dumps(meta))


def test_energy_adds_segments_and_not_the_time_between_them(tmp_path):
    # Two hours at 1 kW, a day apart.
    _segment(tmp_path, "1", [_line(t) for t in range(0, 3601, 30)], start=0, end=3600, steps=100)
    day = 86400
    _segment(tmp_path, "2", [_line(day + t) for t in range(0, 3601, 30)], start=day, end=day + 3600, steps=60, first=90)
    rows, run = sgu.summarize_run(tmp_path)
    assert [r["segment"] for r in rows] == ["1", "2"]
    assert run["energy_kwh"] == pytest.approx(2.0)
    assert run["coverage"] == pytest.approx(1.0)
    assert (run["gaps"], run["excluded_s"]) == (0, 0)
    # 10 steps were run twice: 160 were computed, the run stands at 150.
    assert run["pf_days_recorded"] == pytest.approx(6 * 1000 * 1600 / 8.64e19)
    assert run["pf_days_cumulative"] == pytest.approx(6 * 1000 * 1500 / 8.64e19)
    assert run["kwh_per_pf_day"] == pytest.approx(2.0 / run["pf_days_recorded"])


def test_a_hole_is_left_out_and_flagged():
    samples = [{"timestamp": float(t), "power.draw": 1000.0} for t in [0, 30, 60, 960, 990]]
    got = sgu.energy(samples, 30)
    assert (got["covered_s"], got["excluded_s"], got["gaps"]) == (90, 900, 1)
    assert got["energy_kwh"] == pytest.approx(0.025)


def test_one_missing_reading_is_bridged_and_counted():
    samples = [{"timestamp": 0.0, "power.draw": 1000.0}, {"timestamp": 30.0}, {"timestamp": 60.0, "power.draw": 1000.0}]
    got = sgu.energy(samples, 30)
    assert (got["covered_s"], got["gaps"], got["missing_power"]) == (60, 0, 1)


def test_a_sampler_that_died_early_shows_as_a_hole():
    samples = [{"timestamp": float(t), "power.draw": 1000.0} for t in (0, 30, 60)]
    got = sgu.energy(samples, 30, span=(0.0, 3660.0))
    assert (got["covered_s"], got["excluded_s"], got["gaps"]) == (60, 3600, 1)


def test_a_repeated_line_adds_no_energy():
    samples = [{"timestamp": float(t), "power.draw": 1000.0} for t in (0, 30, 30, 60)]
    assert sgu.energy(samples, 30)["covered_s"] == 60


def test_no_ratio_when_a_segment_has_no_samples(tmp_path):
    _segment(tmp_path, "1", [_line(t) for t in range(0, 301, 30)], start=0, end=300, steps=100)
    _segment(tmp_path, "2", [], start=9000, end=9300, steps=100, first=100)
    _rows, run = sgu.summarize_run(tmp_path)
    assert run["segments_without_samples"] == ["2"]
    assert run["kwh_per_pf_day"] is None


def test_no_power_at_all_is_not_zero_energy(tmp_path):
    _segment(tmp_path, "1", [_line(t, "[N/A]") for t in range(0, 301, 30)], start=0, end=300, steps=1)
    _rows, run = sgu.summarize_run(tmp_path)
    assert run["energy_kwh"] is None
    assert run["kwh_per_pf_day"] is None


def test_a_second_node_joins_its_segment_without_adding_steps(tmp_path):
    lines = [_line(t) for t in range(0, 301, 30)]
    _segment(tmp_path, "a", lines, start=1, end=300, steps=100, job="7")
    _segment(tmp_path, "b", lines, start=0, end=300, steps=0, job="7", node="m")
    other = tmp_path / "gpu-metrics/gpu-segment-b.json"
    meta = json.loads(other.read_text())
    for key in ("steps_run", "tokens_per_step", "first_step", "last_step"):
        del meta[key]
    other.write_text(json.dumps(meta))
    rows, run = sgu.summarize_run(tmp_path)
    assert run["segments"] == 1
    assert {r["segment"] for r in rows} == {"1"}
    assert run["pf_days_recorded"] == pytest.approx(6 * 1000 * 1000 / 8.64e19)


def test_a_line_cut_by_a_kill_does_not_lose_the_file(tmp_path):
    path = tmp_path / "gpu-util-1.csv"
    path.write_text(_line(0) + "\n" + _line(30)[:40])
    assert len(sgu.parse(path)["0"]) == 1


def test_runs_side_by_side(tmp_path):
    for name in ("a", "b"):
        _segment(tmp_path / name, "1", [_line(t) for t in range(0, 301, 30)], start=0, end=300, steps=100)
    out = tmp_path / "rt1-compare.tsv"
    assert sgu.main(["--run", str(tmp_path / "a"), "--run", str(tmp_path / "b"), "--out", str(out)]) == 0
    body = [x for x in out.read_text().splitlines() if not x.startswith("#")]
    assert len(body) == 3
    assert {"energy_kwh", "pf_days_recorded", "global_batch", "params_non_embedding"} <= set(body[0].split("\t"))


# --- every trainer is wired ---


@pytest.mark.parametrize("path,call", [
    ("bert/main.py", "install_on_trainer"), ("roberta/main.py", "install_on_trainer"),
    ("esm2/main.py", "install_on_trainer"), ("dnabert2/main.py", "install_on_trainer"),
    ("chemberta2/main.py", "install_on_trainer"),
    ("gpt2/train.py", "_start_gpu_monitor"), ("llama/train.py", "_start_gpu_monitor"),
])
def test_every_pretraining_entry_point_starts_it(path, call):
    tree = ast.parse((ROOT / "molcrawl/models" / path).read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == call]
    assert len(calls) == 1
