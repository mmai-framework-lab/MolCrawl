#!/usr/bin/env python3
"""Assemble the weights-only handoff for the two rna small ladder models.

rna-order-2026-12-10. Downstream code needs the trained weights, the gene-to-token
mapping they were trained in, and the recipe that turns a cell into one input row.
Nothing here reads a loss or decides which run is best: the two runs and the two
checkpoints are given on the command line, and their provenance is the ladder
inventory (``scripts/ladder_runs.tsv``) plus the adoption tables it points at.

What this writes, per the order's numbering:

  2  weights only, bfloat16, next to the architecture config -- the optimizer
     state, the RNG state and the scheduler are left behind
  3  the gene-to-token table the corpus was tokenized in, the special-token ids
     each architecture actually used, and a row-by-row comparison against what
     ``create_bert_rna_tokenizer()`` builds today
  4  one real input row, copied out of the packed split the run read, together
     with the measured block composition behind it -- and, separately, one real
     single-cell input, because a block of the corpus is not a cell
  5  the size of every file written, with its sha256

Two facts this is built around, both read off the artifacts rather than assumed:

  The two architectures do not share a vocabulary size. GPT-2 is built at
  ``len(TranscriptomeTokenizer())``; BERT wraps the same gene table in a
  HuggingFace tokenizer that appends four more special tokens, then rounds up to
  a multiple of eight (``models/bert/main.py``). The gene ids themselves are the
  same in both, which is the part downstream code depends on.

  A block is not a cell. The corpus is a running concatenation of per-cell ranked
  gene lists with a single id-0 separator between them, cut into fixed blocks
  (``data/rna/dataset/prepare_gpt2.py``). Section 4 of the output says so with a
  measurement, because the recipe read as prose invites the opposite reading.

  Downstream wants the other shape -- one cell, one row -- and this repository
  already builds it, in ``tasks/evaluation/tabula_sapiens/prepare_jsonl.py``.
  That path ranks on the same median-scaled expression the corpus was ranked on
  and cuts each cell at its top 1,024 genes. Both shapes are copied out here so
  the difference is on the page rather than in a reader's head.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def log(*a):
    print(*a, flush=True)


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------
# 3. the gene-to-token mapping
# --------------------------------------------------------------------------


def load_gene_token_dict() -> dict:
    """The token space the corpus was tokenized in, read from its own pickle.

    Deliberately not via TranscriptomeTokenizer: that also loads the gene median
    dictionary, and a failure there would look like a failure of the mapping.
    """
    p = REPO_ROOT / "molcrawl" / "data" / "rna" / "dataset" / "geneformer" / "token_dictionary.pkl"
    with p.open("rb") as f:
        d = pickle.load(f)
    return dict(d)


def load_training_tokenizer(tok_dir: Path) -> tuple[dict, dict]:
    """Return (vocab, added_tokens) of the HuggingFace tokenizer the BERT run built.

    The directory is rewritten at config import by every BERT run, so it is read
    for its contents, never trusted for its timestamp.
    """
    tj = json.loads((tok_dir / "tokenizer.json").read_text())
    vocab = dict(tj["model"]["vocab"])
    added = {t["content"]: int(t["id"]) for t in tj.get("added_tokens", [])}
    return vocab, added


def write_gene_table(out_dir: Path, gene_tokens: dict, added: dict) -> Path:
    path = out_dir / "rna-gene-token-table.tsv"
    rows = sorted(((int(v), str(k)) for k, v in gene_tokens.items()))
    with path.open("w", encoding="utf-8") as f:
        f.write("token_id\ttoken\tkind\n")
        for tid, name in rows:
            kind = "ensembl_gene" if name.startswith("ENSG") else "special"
            f.write(f"{tid}\t{name}\t{kind}\n")
        for name, tid in sorted(added.items(), key=lambda kv: kv[1]):
            f.write(f"{tid}\t{name}\tspecial_added_bert_only\n")
    return path


def compare_with_factory(gene_tokens: dict) -> dict:
    """Compare the training mapping against create_bert_rna_tokenizer()'s vocab."""
    sys.path.insert(0, str(REPO_ROOT))
    from molcrawl.data.rna.utils.bert_tokenizer import create_bert_rna_tokenizer

    factory = create_bert_rna_tokenizer().get_vocab()

    # BertRnaTokenizer offsets a gene id by 5 only when isinstance(id, int).
    # Record what the pickle actually stores, so the comparison below is read
    # against a measured type rather than an assumed one.
    value_types = sorted({type(v).__name__ for v in gene_tokens.values()})
    int_valued = sum(1 for v in gene_tokens.values() if isinstance(v, int))

    same, shifted, missing = [], [], []
    for gene, tid in gene_tokens.items():
        if gene not in factory:
            missing.append(gene)
        elif factory[gene] == tid:
            same.append(gene)
        else:
            shifted.append((gene, int(tid), int(factory[gene])))

    offsets = sorted({f - t for _g, t, f in shifted})
    extra = sorted(set(factory) - set(gene_tokens))
    return {
        "training_entries": len(gene_tokens),
        "factory_entries": len(factory),
        "pickle_value_types": value_types,
        "pickle_values_passing_isinstance_int": int_valued,
        "identical_id": len(same),
        "different_id": len(shifted),
        "absent_from_factory": len(missing),
        "only_in_factory": extra,
        "distinct_offsets": offsets,
        "examples": [
            {"token": g, "training_id": t, "factory_id": f}
            for g, t, f in sorted(shifted, key=lambda r: r[1])[:5]
        ],
    }


# --------------------------------------------------------------------------
# 2. weights only, bfloat16
# --------------------------------------------------------------------------


def export_bert(src: Path, dst: Path) -> list[Path]:
    import torch
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    sd = load_file(str(src / "model.safetensors"))
    out = {}
    for k, v in sd.items():
        out[k] = v.to(torch.bfloat16) if v.is_floating_point() else v
    save_file(out, str(dst / "model.safetensors"), metadata={"format": "pt"})

    cfg = json.loads((src / "config.json").read_text())
    cfg["torch_dtype"] = "bfloat16"
    (dst / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    log(f"  BERT: {len(out)} tensors -> {dst}")
    return [dst / "model.safetensors", dst / "config.json"]


def export_gpt2(src: Path, dst: Path) -> list[Path]:
    import torch

    dst.mkdir(parents=True, exist_ok=True)
    sd = torch.load(str(src / "pytorch_model.bin"), map_location="cpu", weights_only=True)
    # Which keys share one storage in the source. nanoGPT ties the output
    # projection to the token embedding, and torch.save writes a shared storage
    # once; casting each tensor on its own silently unties them, and the file
    # grows by a whole embedding matrix (39 MB here) holding a second copy of
    # numbers that must stay equal. Re-tie after the cast so the export has the
    # same keys and the same sharing as the checkpoint it came from.
    by_storage: dict[int, str] = {}
    out = {}
    for k, v in sd.items():
        ptr = v.untyped_storage().data_ptr()
        first = by_storage.get(ptr)
        if first is not None and sd[first].shape == v.shape:
            out[k] = out[first]
            continue
        by_storage[ptr] = k
        out[k] = v.to(torch.bfloat16) if v.is_floating_point() else v
    shared = sum(1 for k in out if any(out[k] is out[j] for j in out if j != k))
    log(f"  GPT-2: {shared} tensors share a storage with another")
    torch.save(out, str(dst / "pytorch_model.bin"))

    cfg = json.loads((src / "config.json").read_text())
    cfg["torch_dtype"] = "bfloat16"
    (dst / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    log(f"  GPT-2: {len(out)} tensors -> {dst}")
    return [dst / "pytorch_model.bin", dst / "config.json"]


def describe_state_dict(path: Path, loader: str) -> list[dict]:
    import torch

    if loader == "safetensors":
        from safetensors.torch import load_file

        sd = load_file(str(path))
    else:
        sd = torch.load(str(path), map_location="cpu", weights_only=True)
    return [
        {"name": k, "shape": list(v.shape), "dtype": str(v.dtype), "elements": int(v.numel())}
        for k, v in sd.items()
    ]


# --------------------------------------------------------------------------
# 4. one real input row, and what a block is made of
# --------------------------------------------------------------------------


def read_block(bin_dir: Path, split: str, row: int):
    import numpy as np

    meta = json.loads((bin_dir / f"{split}.json").read_text())
    block = int(meta["block"])
    rows = int(meta["rows"])
    if not 0 <= row < rows:
        raise SystemExit(f"row {row} outside {split} (0..{rows - 1})")
    arr = np.memmap(bin_dir / f"{split}.bin", dtype=np.uint16, mode="r", shape=(rows, block))
    return meta, [int(x) for x in arr[row]]


def block_composition(bin_dir: Path, split: str, sample_rows: int, boundary_id: int) -> dict:
    import numpy as np

    meta = json.loads((bin_dir / f"{split}.json").read_text())
    block, rows = int(meta["block"]), int(meta["rows"])
    take = min(sample_rows, rows)
    arr = np.memmap(bin_dir / f"{split}.bin", dtype=np.uint16, mode="r", shape=(rows, block))
    x = np.asarray(arr[:take])
    per_row = (x == boundary_id).sum(axis=1)
    return {
        "split": split,
        "rows_in_split": rows,
        "rows_sampled": int(take),
        "block": block,
        "boundary_id": boundary_id,
        "boundaries_per_block_mean": round(float(per_row.mean()), 4),
        "boundaries_per_block_median": int(np.median(per_row)),
        "blocks_with_no_boundary": int((per_row == 0).sum()),
        "fragments_per_block_mean": round(float(per_row.mean()) + 1.0, 4),
        "mean_tokens_per_cell_implied": round(block / float(per_row.mean()), 1),
    }


def write_single_cell_example(out_dir: Path, jsonl: Path, record: int,
                              id_to_gene: dict) -> dict:
    """Copy out one already-tokenised cell: the one-cell-one-row shape.

    Read from a JSONL this repository produced rather than re-derived here, so
    what is distributed is a row some code in the tree actually built, not a
    second implementation of the recipe that happens to agree today.
    """
    rec = None
    with jsonl.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == record:
                rec = json.loads(line)
                break
    if rec is None:
        raise SystemExit(f"{jsonl} has no record {record}")

    tokens = [int(t) for t in rec["tokens"]]
    stem = f"rna-example-cell-record{record}"
    with (out_dir / f"{stem}.tsv").open("w", encoding="utf-8") as f:
        f.write(f"# one cell, one input row -- {len(tokens)} genes, no separator, "
                f"no [CLS], no [SEP], no padding\n")
        f.write(f"# source: {jsonl}, record {record}\n")
        f.write(f"# cell_id: {rec.get('cell_id')}  cell_type: {rec.get('cell_type')}  "
                f"tissue: {rec.get('tissue')}\n")
        f.write("# rank\ttoken_id\tgene\n")
        for i, tid in enumerate(tokens):
            f.write(f"{i}\t{tid}\t{id_to_gene.get(tid, '<unmapped>')}\n")
    (out_dir / f"{stem}.ids.txt").write_text(" ".join(str(t) for t in tokens) + "\n")

    return {
        "source_jsonl": str(jsonl),
        "record": record,
        "cell_id": rec.get("cell_id"),
        "cell_type": rec.get("cell_type"),
        "tissue": rec.get("tissue"),
        "tokens": len(tokens),
        "first_16_ids": tokens[:16],
        "contains_separator_id_0": 0 in tokens,
        "max_token_id": max(tokens),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bert-ckpt", required=True, type=Path)
    ap.add_argument("--gpt2-ckpt", required=True, type=Path)
    ap.add_argument("--tokenizer-dir", required=True, type=Path,
                    help="custom_tokenizer_bert the BERT run wrote at config import")
    ap.add_argument("--bin-dir", required=True, type=Path,
                    help="training_ready_bin the runs read")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cell-jsonl", type=Path, default=None,
                    help="JSONL of already-tokenised single cells; one record is copied out")
    ap.add_argument("--cell-record", type=int, default=0)
    ap.add_argument("--example-split", default="valid")
    ap.add_argument("--example-row", type=int, default=0)
    ap.add_argument("--sample-rows", type=int, default=20000)
    a = ap.parse_args(argv)

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"order": "rna-order-2026-12-10"}

    log("=== 3. gene-to-token mapping ===")
    gene_tokens = load_gene_token_dict()
    vocab, added = load_training_tokenizer(a.tokenizer_dir)
    log(f"  token_dictionary.pkl: {len(gene_tokens):,} entries")
    log(f"  training tokenizer:   {len(vocab):,} vocab + {len(added)} added = "
        f"{len(vocab) + len(added):,}")

    agree = sum(1 for g, t in gene_tokens.items() if vocab.get(g) == t)
    report["mapping"] = {
        "gene_token_dict_entries": len(gene_tokens),
        "training_tokenizer_vocab": len(vocab),
        "training_tokenizer_added": added,
        "training_tokenizer_len": len(vocab) + len(added),
        "gene_ids_agreeing_with_pickle": agree,
        "specials_in_gene_table": {k: int(v) for k, v in gene_tokens.items()
                                   if not str(k).startswith("ENSG")},
    }
    table = write_gene_table(out, gene_tokens, added)
    log(f"  wrote {table.name}")

    report["factory_comparison"] = compare_with_factory(gene_tokens)
    log(f"  create_bert_rna_tokenizer(): "
        f"{report['factory_comparison']['identical_id']:,} identical, "
        f"{report['factory_comparison']['different_id']:,} different, "
        f"offsets {report['factory_comparison']['distinct_offsets']}")

    log("=== 2. weights, bfloat16 ===")
    export_bert(a.bert_ckpt, out / "rna-bert-small")
    export_gpt2(a.gpt2_ckpt, out / "rna-gpt2-small")
    report["tensors"] = {
        "bert": describe_state_dict(out / "rna-bert-small" / "model.safetensors", "safetensors"),
        "gpt2": describe_state_dict(out / "rna-gpt2-small" / "pytorch_model.bin", "torch"),
    }

    log("=== 4. one real input row ===")
    meta, ids = read_block(a.bin_dir, a.example_split, a.example_row)
    id_to_gene = {int(v): str(k) for k, v in gene_tokens.items()}
    ex = out / f"rna-example-input-{a.example_split}-row{a.example_row}.tsv"
    with ex.open("w", encoding="utf-8") as f:
        f.write(f"# {a.example_split} split, row {a.example_row} of {meta['rows']}, "
                f"block {meta['block']}, dtype {meta['dtype']}\n")
        f.write(f"# source: {meta.get('source', 'unrecorded')}\n")
        f.write("# position\ttoken_id\ttoken\n")
        for i, tid in enumerate(ids):
            f.write(f"{i}\t{tid}\t{id_to_gene.get(tid, '<unmapped>')}\n")
    (out / f"rna-example-input-{a.example_split}-row{a.example_row}.ids.txt").write_text(
        " ".join(str(t) for t in ids) + "\n")
    log(f"  wrote {ex.name} ({len(ids)} positions)")
    report["example"] = {
        "split": a.example_split,
        "row": a.example_row,
        "block": meta["block"],
        "split_rows": meta["rows"],
        "packed_from": meta.get("source"),
        "first_16_ids": ids[:16],
        "boundary_positions": [i for i, t in enumerate(ids) if t == 0],
    }
    report["block_composition"] = block_composition(
        a.bin_dir, a.example_split, a.sample_rows, 0)
    log(f"  block composition: {report['block_composition']}")

    if a.cell_jsonl is not None:
        report["single_cell_example"] = write_single_cell_example(
            out, a.cell_jsonl, a.cell_record, id_to_gene)
        log(f"  single cell: {report['single_cell_example']}")

    log("=== 5. sizes ===")
    files = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "rna-small-handoff.json":
            files.append({
                "path": str(p.relative_to(out)),
                "bytes": p.stat().st_size,
                "megabytes": round(p.stat().st_size / 1e6, 1),
                "sha256": sha256_of(p),
            })
    report["files"] = files
    for f in files:
        log(f"  {f['megabytes']:>8.1f} MB  {f['path']}")

    (out / "rna-small-handoff.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=False) + "\n")
    log(f"wrote {out / 'rna-small-handoff.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
