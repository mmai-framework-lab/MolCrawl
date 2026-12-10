"""Derive a follow-on learning-rate stage for named cells of the protein batch grid.

The 2026-12-08 judgment adds a rate above the centre one step at a time: a cell gets a
1.4x arm, and only if 1.4x turns out to be that cell's best does the cell get a 2.0x arm
(and so on). Each later stage therefore covers only the handful of cells the rule has
called, not the whole grid, so this takes the multiplier and the explicit cell list.

    protein_batch_sweep_nextarms.py --multiplier 2.0 --cells small:256,small:512 \
        --out rt1-protein-batch-sweep-<mult>arms-<date>.tsv

Rates follow the grid rule (base_2560 x sqrt(batch/2560) x multiplier, three sig figs),
reusing the grid generator's row builder so steps/warmup/accumulation/slug/out_dir match
the 59 grid arms and the 1.4 round. BERT grid cells only (the xl diagnostic uses explicit
rates and is handled on its own when it is called). Read-only: writes one report-tsv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import protein_batch_sweep_arms as grid  # noqa: E402


def parse_cells(spec):
    cells = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        size, _, batch = part.partition(":")
        size = size.strip()
        if size not in grid.BERT_SIZES:
            raise SystemExit(f"cell {part!r}: size must be one of {grid.BERT_SIZES}")
        if not batch.isdigit() or int(batch) not in grid.BATCHES:
            raise SystemExit(f"cell {part!r}: batch must be one of {grid.BATCHES}")
        cells.append((size, int(batch)))
    if not cells:
        raise SystemExit("no cells given")
    return cells


def build(multiplier, cells):
    micro = grid.MICRO_BATCH["adopted"]["bert"]  # BERT micro 32 all sizes (measured)
    rows = []
    for size, batch in cells:
        lr = grid.three_sig(
            grid.BASE_LR_2560["bert"][size] * math.sqrt(batch / grid.BASE_BATCH) * multiplier)
        rows.append(grid.row_for("bert", size, batch, lr, multiplier, micro[size], "grid"))
    return rows


def write_tsv(path, rows, multiplier, cells):
    now = dt.datetime.now().astimezone().replace(microsecond=0).isoformat()
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write("#! report-tsv 1\n")
        fh.write(f"# model: several (columns: arch,size,batch,lr) -- the protein grid's "
                 f"learning-rate x{multiplier:g} arms for the called cells, one row per arm\n")
        fh.write(f"# source: grid rule base_2560 x sqrt(batch/2560) x {multiplier:g} (three sig "
                 f"figs) via scripts/protein_batch_sweep_arms.py's row builder\n")
        fh.write(f"# generated: {now} by scripts/protein_batch_sweep_nextarms.py "
                 f"--multiplier {multiplier:g} --cells {','.join(f'{s}:{b}' for s, b in cells)}\n")
        fh.write("# note: the 2026-12-08 judgment adds a cell's next multiplier only after the "
                 "previous one proved that cell's best; this covers just the called cells\n")
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(grid.COLUMNS)
        for r in rows:
            w.writerow([r[c] for c in grid.COLUMNS])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--multiplier", type=float, required=True)
    ap.add_argument("--cells", required=True, help="comma list of size:batch, e.g. small:256,small:512")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cells = parse_cells(a.cells)
    rows = build(a.multiplier, cells)
    print(f"=== {len(rows)} arms at x{a.multiplier:g} ===")
    for r in rows:
        print(f"  {r['size']:>6} b{r['batch']:<4} lr {r['lr']} ({r['lr_slug']})  "
              f"steps {r['steps']:>6}  micro {r['micro_batch']} x accum {r['grad_accum']} x "
              f"{r['world_size']}GPU")
    write_tsv(a.out, rows, a.multiplier, cells)
    print(f"\n{len(rows)} arms -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
