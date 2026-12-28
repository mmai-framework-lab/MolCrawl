"""Flatten a resumed HF run's trainer_state.json into the curve TSV.

A resumed run carries the whole history: the Trainer appends to the log_history
it loaded from the checkpoint it resumed from. So one file holds both the
original schedule and the extension, and the step number alone does not say
which segment a point belongs to -- hence the ``segment`` column, cut at the
step the resume happened at.

Columns are the ones the 2026-12-23 order fixed:

    arch size seed step segment split value metric lr source

``value`` is one number per row, so train and valid, and the several evaluation
metrics, are rows rather than columns: a reader selects with ``split`` and
``metric`` instead of knowing which column to read. ``source`` names the file
the row came from, because a curve and the table under it have disagreed before
when they were produced from different places.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Evaluation metrics written per evaluation, and the training loss. The Trainer
# logs the training loss as "loss"; everything else here is an eval_* key.
EVAL_KEYS = ("eval_loss", "eval_loss_mask", "eval_loss_copy", "eval_loss_random")

COLUMNS = ["arch", "size", "seed", "step", "segment", "split",
           "value", "metric", "lr", "source"]


def rows_from_state(state: dict, *, arch: str, size: str, seed: int,
                    resumed_at: int, source: str) -> list[dict]:
    """One row per (step, split, metric). ``lr`` is carried where the log has it.

    The Trainer writes the training loss and the learning rate in one entry and
    the evaluation metrics in another, both stamped with the same step. The rate
    is therefore attached to the train rows directly and to the eval rows of the
    same step by lookup -- not recomputed from the schedule, which would be a
    second opinion rather than a record.
    """
    history = state["log_history"]
    lr_at = {e["step"]: e["learning_rate"] for e in history if "learning_rate" in e}
    rows: list[dict] = []
    for entry in history:
        step = entry.get("step")
        if step is None:
            continue
        segment = "original" if step <= resumed_at else "extension"
        lr = lr_at.get(step, "")
        base = {"arch": arch, "size": size, "seed": seed, "step": step,
                "segment": segment, "lr": lr, "source": source}
        if "loss" in entry:
            rows.append({**base, "split": "train", "metric": "loss",
                         "value": f"{entry['loss']:.6f}"})
        for key in EVAL_KEYS:
            if key in entry:
                rows.append({**base, "split": "valid", "metric": key,
                             "value": f"{entry[key]:.6f}"})
    rows.sort(key=lambda r: (r["step"], r["split"], r["metric"]))
    return rows


def write_tsv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            fh.write("\t".join(str(row.get(c, "")) for c in COLUMNS) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", required=True,
                    help="trainer_state.json of the checkpoint to read from")
    ap.add_argument("--tsv", required=True, help="TSV to write")
    ap.add_argument("--arch", required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--resumed-at", type=int, required=True,
                    help="last step of the original schedule; rows past it are "
                         "marked as the extension")
    args = ap.parse_args()

    state_path = Path(args.state)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    rows = rows_from_state(state, arch=args.arch, size=args.size, seed=args.seed,
                           resumed_at=args.resumed_at,
                           # the checkpoint as well as the file: a resumed run has
                           # several, and which one the history was read from is
                           # what makes the row reproducible
                           source=f"{state_path.parent.name}/{state_path.name}")
    write_tsv(Path(args.tsv), rows)

    steps = sorted({r["step"] for r in rows})
    ext = sorted({r["step"] for r in rows if r["segment"] == "extension"})
    print(f"  rows            {len(rows)}")
    print(f"  steps           {len(steps)}  ({steps[0]} .. {steps[-1]})")
    print(f"  extension steps {len(ext)}  ({ext[0]} .. {ext[-1]})" if ext
          else "  extension steps 0")
    for split, metric in (("train", "loss"), ("valid", "eval_loss_mask")):
        sel = [r for r in rows if r["split"] == split and r["metric"] == metric]
        if sel:
            lo = min(sel, key=lambda r: float(r["value"]))
            print(f"  {split:5s} {metric:16s} {len(sel):4d} rows, "
                  f"min {lo['value']} @ step {lo['step']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
