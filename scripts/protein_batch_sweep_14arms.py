"""Derive the 16 learning-rate-1.4 arms the 2026-12-08 judgment adds to the protein grid.

The 2026-11-20 grid fanned each BERT cell's rate DOWN from the centre (0.5/0.7/1.0),
because protein was expected to collapse 1.3-1.4x above the best, so no rate went above
the centre (arms generator, section 3). The 2026-12-08 judgment lifts that cap: every
one of the 15 BERT cells (small/medium/large x five batches) had its best reached loss
at the centre (multiplier 1.0), so the judgment adds one arm per cell at 1.4x the centre,
and one BERT xl arm at 1.4x its best explicit rate (1.2e-5 -> 1.68e-5). 15 + 1 = 16 arms.

Rates follow the SAME rule as the grid, so these arms sit on the grid's own scale:
  * BERT cells: base_2560 x sqrt(batch/2560) x 1.4, three significant figures.
  * xl: the explicit 1.2e-5 x 1.4 = 1.68e-5 (the xl diagnostic rates are explicit, not
    sqrt-scaled; this follows the existing xl arms).
It reuses the grid generator's row builder (scripts/protein_batch_sweep_arms.py), so every
derived field -- steps, warmup, micro/accumulation, slug, out_dir -- is computed the same
way as the 59 grid arms and carries through to the config generator unchanged.

    protein_batch_sweep_14arms.py --out rt1-protein-batch-sweep-14arms-<date>.tsv

Read-only: computes and writes one report-tsv. Nothing here launches anything.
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

MULTIPLIER = 1.4
XL_BASE_RATE = 1.20e-5  # the best-reaching xl explicit rate of the 2026-11-20 diagnostic

# The authoritative 1.4 rates, derived from the grid rule (base x sqrt(batch/2560) x 1.4),
# three significant figures -- stated here so the derivation is checked, not just emitted.
# These are NOT the rounded centre rate x 1.4: the centre rates in the inventory are
# themselves rounded, so centre_rounded x 1.4 differs from the rule in the last figure.
EXPECTED_LR_14 = {
    "small": {256: 1.33e-4, 512: 1.88e-4, 1024: 2.66e-4, 2048: 3.76e-4, 4096: 5.31e-4},
    "medium": {256: 4.43e-5, 512: 6.26e-5, 1024: 8.85e-5, 2048: 1.25e-4, 4096: 1.77e-4},
    "large": {256: 1.55e-5, 512: 2.19e-5, 1024: 3.10e-5, 2048: 4.38e-5, 4096: 6.20e-5},
}
EXPECTED_XL_LR = 1.68e-5
EXPECTED_COUNT = {"bert_grid_1p4": 15, "bert_xl_1p4": 1}


def build():
    """The 16 new rows, via the grid generator's own row builder."""
    micro = grid.MICRO_BATCH["adopted"]["bert"]  # BERT micro 32 all sizes (measured)
    rows = []
    for size in grid.BERT_SIZES:
        for batch in grid.BATCHES:
            lr = grid.three_sig(
                grid.BASE_LR_2560["bert"][size] * math.sqrt(batch / grid.BASE_BATCH) * MULTIPLIER)
            rows.append(grid.row_for("bert", size, batch, lr, MULTIPLIER, micro[size], "grid"))
    # xl: explicit 1.2e-5 x 1.4, not sqrt-scaled (follows the xl diagnostic arms).
    xl_lr = grid.three_sig(XL_BASE_RATE * MULTIPLIER)
    rows.append(grid.row_for("bert", "xl", grid.XL_DIAG_BATCH, xl_lr, None, micro["xl"],
                             "xl-diagnostic"))
    return rows


def check(rows) -> int:
    problems = 0
    n_grid = sum(1 for r in rows if r["role"] == "grid")
    n_xl = sum(1 for r in rows if r["role"] == "xl-diagnostic")
    for label, got, want in (("bert_grid_1p4", n_grid, EXPECTED_COUNT["bert_grid_1p4"]),
                             ("bert_xl_1p4", n_xl, EXPECTED_COUNT["bert_xl_1p4"])):
        ok = got == want
        print(f"  {'ok' if ok else '**'} count {label}: {got} (expected {want})")
        problems += 0 if ok else 1
    for r in rows:
        if r["role"] == "grid":
            want = grid.three_sig(EXPECTED_LR_14[r["size"]][int(r["batch"])])
            got = grid.three_sig(float(r["lr"]))
            if got != want:
                print(f"  ** {r['size']} b{r['batch']} lr {got} vs expected {want}")
                problems += 1
        else:
            if grid.three_sig(float(r["lr"])) != grid.three_sig(EXPECTED_XL_LR):
                print(f"  ** xl b{r['batch']} lr {r['lr']} vs expected {EXPECTED_XL_LR}")
                problems += 1
    print(f"  compared: {EXPECTED_COUNT['bert_grid_1p4']} grid rates, 1 xl rate, 2 counts")
    return problems


def write_tsv(path, rows):
    now = dt.datetime.now().astimezone().replace(microsecond=0).isoformat()
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write("#! report-tsv 1\n")
        fh.write("# model: several (columns: arch,size,batch,lr) -- the 16 learning-rate-1.4 "
                 "arms added by the 2026-12-08 protein judgment, one row per arm\n")
        fh.write("# source: derived from the grid rule (base_2560 x sqrt(batch/2560) x 1.4 for "
                 "the 15 BERT cells; explicit 1.2e-5 x 1.4 = 1.68e-5 for xl) via "
                 "scripts/protein_batch_sweep_arms.py's row builder\n")
        fh.write(f"# generated: {now} by scripts/protein_batch_sweep_14arms.py\n")
        fh.write("# note: the 2026-11-20 grid capped each cell at the centre (multiplier 1.0); "
                 "the 2026-12-08 judgment adds multiplier 1.4 because every cell's best sat at "
                 "the centre. If 1.4 becomes a cell's best, a 2.0 arm follows; else it stops\n")
        fh.write("# note: role=grid are the 15 BERT cells (small/medium/large x 5 batches); "
                 "role=xl-diagnostic is the batch-256 xl arm at explicit 1.68e-5\n")
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(grid.COLUMNS)
        for r in rows:
            w.writerow([r[c] for c in grid.COLUMNS])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = build()
    print(f"=== derived {len(rows)} arms (BERT grid 1.4 {sum(1 for r in rows if r['role']=='grid')}, "
          f"xl 1.4 {sum(1 for r in rows if r['role']=='xl-diagnostic')}) ===")
    for r in rows:
        print(f"  {r['size']:>6} b{r['batch']:<4} lr {r['lr']} ({r['lr_slug']})  "
              f"steps {r['steps']:>6}  micro {r['micro_batch']} x accum {r['grad_accum']} x "
              f"{r['world_size']}GPU  role {r['role']}")
    print("\n=== against the derived 1.4 table ===")
    problems = check(rows)
    write_tsv(a.out, rows)
    print(f"\n{len(rows)} arms -> {a.out}")
    print(f"disagreements: {problems}")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
