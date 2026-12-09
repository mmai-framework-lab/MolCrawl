"""Dump concrete tokenization samples for every pretraining modality.

For each modality this reads (a) one raw record before tokenization and runs it
through the tokenizer the configs use, and (b) the first rows of the
training-ready dataset the configs point at, decoded token by token, with the
document separators located. The output is a JSON file that a write-up can quote
directly, so nothing in it has to be reconstructed by reading code.

All dataset locations are passed on the command line; nothing here assumes a
particular checkout or user.

    python scripts/tokenization_samples.py --out samples.json \
        --compounds-root <.../compounds/organix13> \
        --protein-root <.../protein_sequence> \
        --genome-gpt2 <.../training_ready_hf_dataset_gpt2> \
        --genome-bert <.../training_ready_hf_dataset_bert> \
        --genome-raw <.../raw_files> \
        --rna-root <.../rna> \
        --molnl-root <.../molecule_nat_lang>
"""

import argparse
import glob
import json
import os
import pickle
import traceback
from collections import Counter

HEAD = 120  # tokens shown from the start of a row


def _load_split(path, split="train"):
    from datasets import load_from_disk

    ds = load_from_disk(path)
    return ds[split] if hasattr(ds, "keys") else ds


def describe_row(ids, id2tok, boundary_ids, joiner="", n_rows_in_split=None, extra=None):
    """Length, special-token counts, and the row cut into documents at the boundaries."""
    ids = [int(i) for i in ids]
    toks = [id2tok(i) for i in ids]
    counts = Counter(t for i, t in zip(ids, toks) if i in boundary_ids)
    segments, cur = [], []
    for i, t in zip(ids, toks):
        if i in boundary_ids:
            segments.append(cur)
            segments.append(None)  # marks the boundary itself
            cur = []
        else:
            cur.append(t)
    segments.append(cur)
    docs = [s for s in segments if s is not None]
    shown = []
    for k, s in enumerate(docs):
        shown.append(
            {
                "index": k,
                "n_tokens": len(s),
                "text_head": joiner.join(s[:200]),
                "is_first_cut": k == 0,
                "is_last_cut": k == len(docs) - 1,
            }
        )
    out = {
        "length": len(ids),
        "boundary_counts": dict(counts),
        "n_docs_touched": len(docs),
        "head": [[t, i] for t, i in zip(toks[:HEAD], ids[:HEAD])],
        "tail": [[t, i] for t, i in zip(toks[-20:], ids[-20:])],
        "docs": shown[:4] + (shown[-1:] if len(shown) > 4 else []),
        "doc_lengths": [d["n_tokens"] for d in shown],
    }
    if n_rows_in_split is not None:
        out["rows_in_split"] = n_rows_in_split
    if extra:
        out.update(extra)
    return out


def rows(path, id2tok, boundary_ids, joiner="", n=2, split="train"):
    ds = _load_split(path, split)
    res = {"path": path, "split": split, "columns": list(ds.column_names), "rows": []}
    for r in range(n):
        row = ds[r]
        extra = {k: row[k] for k in ("accession", "contig_id") if k in row}
        if "attention_mask" in row:
            extra["attention_mask_sum"] = int(sum(row["attention_mask"]))
        res["rows"].append(describe_row(row["input_ids"], id2tok, boundary_ids, joiner, len(ds), extra))
    return res


# --------------------------------------------------------------------------- #
def compounds(root):
    import pyarrow.parquet as pq

    from molcrawl.data.compounds.utils.tokenizer import CompoundsTokenizer

    tok = CompoundsTokenizer("assets/molecules/vocab.txt", 256)
    id2tok = tok.convert_ids_to_tokens
    out = {"vocab_size": len(tok), "special": {t: tok.convert_tokens_to_ids(t) for t in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]}}
    pf = pq.ParquetFile(os.path.join(root, "OrganiX13.parquet"))
    out["raw_columns"] = pf.schema_arrow.names
    tbl = pf.read_row_group(0).slice(0, 5).to_pylist()
    raw = []
    for rec in tbl:
        smi = next((rec[c] for c in rec if "smiles" in c.lower() and isinstance(rec[c], str)), None)
        if smi is None:
            raw.append({"record": {k: str(v)[:200] for k, v in rec.items()}})
            continue
        enc = tok.encode(smi)
        raw.append(
            {
                "smiles": smi,
                "regex_tokens": tok.basic_tokenizer.tokenize(smi),
                "encoded": [[t, i] for t, i in zip(id2tok(enc), enc)],
            }
        )
    out["raw"] = raw
    sep = {tok.convert_tokens_to_ids("[SEP]"), tok.convert_tokens_to_ids("[CLS]")}
    for m in ("bert", "gpt2"):
        p = os.path.join(root, f"training_ready_hf_dataset_{m}")
        out[f"train_{m}"] = rows(p, lambda i: id2tok(i), sep, joiner="")
    return out


def protein(root):
    from molcrawl.data.protein_sequence.utils.bert_tokenizer import create_bert_protein_tokenizer

    tok = create_bert_protein_tokenizer()
    id2tok = tok.convert_ids_to_tokens
    out = {"vocab_size": len(tok), "vocab": {t: tok.convert_tokens_to_ids(t) for t in tok.get_vocab()}}
    rawf = sorted(glob.glob(os.path.join(root, "raw_files", "*.raw")))[0]
    with open(rawf) as fh:
        lines = [next(fh).rstrip("\n") for _ in range(3)]
    raw = []
    for seq in lines:
        enc = tok(seq, add_special_tokens=False)["input_ids"]
        raw.append({"source_file": os.path.basename(rawf), "length": len(seq), "seq_head": seq[:80], "encoded_head": [[t, i] for t, i in zip(id2tok(enc[:40]), enc[:40])]})
    out["raw"] = raw
    eos = {tok.eos_token_id}
    out["train"] = rows(os.path.join(root, "training_ready_hf_dataset"), lambda i: id2tok(i), eos, joiner="")
    return out


def genome(gpt2_dir, bert_dir, raw_dir):
    from molcrawl.data.genome_sequence.utils.single_nuc_tokenizer import VOCAB

    inv = {v: k for k, v in VOCAB.items()}
    out = {"vocab": VOCAB}
    rawf = sorted(glob.glob(os.path.join(raw_dir, "*.raw")))[0]
    with open(rawf, "rb") as fh:
        line = fh.readline(4096).decode("ascii", "replace")
    contig, _, seq = line.partition("\t")
    out["raw"] = {"source_file": os.path.basename(rawf), "contig_id": contig, "seq_head": seq[:120], "ids_head": [VOCAB.get(c, 6) for c in seq[:40]]}
    special = {5, 7, 8}
    out["train_gpt2"] = rows(gpt2_dir, lambda i: inv.get(i, "?"), special)
    out["train_bert"] = rows(bert_dir, lambda i: inv.get(i, "?"), special)
    return out


def rna(root):
    import pyarrow.parquet as pq

    gdir = os.path.join(os.path.dirname(__file__), "..", "molcrawl", "data", "rna", "dataset", "geneformer")
    with open(os.path.join(gdir, "token_dictionary.pkl"), "rb") as fh:
        tokdict = pickle.load(fh)
    inv = {v: k for k, v in tokdict.items()}
    out = {"vocab_size": len(tokdict), "special": {k: v for k, v in tokdict.items() if k.startswith("<")}}

    # Ensembl id -> gene symbol, from the row attributes of one loom file.
    sym = {}
    try:
        import h5py

        loom = sorted(glob.glob(os.path.join(root, "loom_dir", "*.loom")))[0]
        with h5py.File(loom, "r") as f:
            ra = f["row_attrs"]
            out["loom_row_attrs"] = list(ra.keys())
            ens = [x.decode() if isinstance(x, bytes) else str(x) for x in ra["ensembl_id"][:]]
            for key in ("feature_name", "gene_name", "gene_symbol", "Gene"):
                if key in ra:
                    names = [x.decode() if isinstance(x, bytes) else str(x) for x in ra[key][:]]
                    sym = dict(zip(ens, names))
                    out["symbol_source"] = f"{os.path.basename(loom)}:row_attrs/{key}"
                    break
    except Exception as e:  # symbols are a convenience only
        out["symbol_error"] = repr(e)

    def id2tok(i):
        e = inv.get(i, "?")
        return f"{e}|{sym[e]}" if e in sym else e

    pqf = sorted(glob.glob(os.path.join(root, "parquet_files", "*.parquet")))[0]
    t = pq.read_table(pqf).slice(0, 3).to_pylist()
    out["raw"] = [
        {"source_file": os.path.basename(pqf), "token_count": r.get("token_count"), "n_tokens": len(r["token"]), "head": [[id2tok(i), int(i)] for i in r["token"][:40]], "tail": [[id2tok(i), int(i)] for i in r["token"][-5:]]}
        for r in t
    ]
    out["train"] = rows(os.path.join(root, "training_ready_hf_dataset"), id2tok, {0}, joiner=" ")
    return out


def molnl(root):
    from molcrawl.data.molecule_nat_lang.utils.tokenizer import MoleculeNatLangTokenizer

    tok = MoleculeNatLangTokenizer()
    hf = tok.tokenizer
    out = {"vocab_size": len(hf), "eos": [hf.eos_token, hf.eos_token_id]}
    raw = []
    try:
        from datasets import Dataset

        ds = Dataset.from_file(os.path.join(root, "arrow_splits", "train.arrow"))
        out["raw_columns"] = list(ds.column_names)
        for r in range(2):
            rec = ds[r]
            item = {"record": {k: str(v)[:600] for k, v in rec.items()}}
            if "input" in rec and "output" in rec:
                s = tok.tokenize_dict({"input": rec["input"], "output": rec["output"]})
                ids = list(s["input_ids"]) + list(s["output_ids"])
                item["prompt_text"] = s["real_input_text"]
                item["n_input_ids"] = len(s["input_ids"])
                item["n_output_ids"] = len(s["output_ids"])
                item["encoded"] = [[t, i] for t, i in zip(hf.convert_ids_to_tokens(ids[:160]), ids[:160])]
            raw.append(item)
    except Exception:
        out["raw_error"] = traceback.format_exc()
    out["raw"] = raw

    def id2tok(i):
        return hf.convert_ids_to_tokens(int(i))

    res = rows(os.path.join(root, "training_ready_hf_dataset_shuffled"), id2tok, {hf.eos_token_id})
    # Byte-level BPE tokens are not readable joined; decode each document instead.
    ds = _load_split(os.path.join(root, "training_ready_hf_dataset_shuffled"))
    ids = list(ds[0]["input_ids"])
    docs, cur = [], []
    for i in ids:
        if i == hf.eos_token_id:
            docs.append(cur)
            cur = []
        else:
            cur.append(i)
    docs.append(cur)
    res["decoded_docs"] = [{"n_tokens": len(d), "text": hf.decode(d)[:800]} for d in docs[:4]] + [{"n_tokens": len(docs[-1]), "text": hf.decode(docs[-1])[:800], "last": True}]
    out["train"] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--compounds-root")
    ap.add_argument("--protein-root")
    ap.add_argument("--genome-gpt2")
    ap.add_argument("--genome-bert")
    ap.add_argument("--genome-raw")
    ap.add_argument("--rna-root")
    ap.add_argument("--molnl-root")
    a = ap.parse_args()
    jobs = {
        "compounds": (compounds, (a.compounds_root,)),
        "protein_sequence": (protein, (a.protein_root,)),
        "genome_sequence": (genome, (a.genome_gpt2, a.genome_bert, a.genome_raw)),
        "rna": (rna, (a.rna_root,)),
        "molecule_nat_lang": (molnl, (a.molnl_root,)),
    }
    result = {}
    for name, (fn, args) in jobs.items():
        if not all(args):
            continue
        print(f"--- {name}", flush=True)
        try:
            result[name] = fn(*args)
        except Exception:
            result[name] = {"error": traceback.format_exc()}
            print(result[name]["error"], flush=True)
    with open(a.out, "w") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1, default=str)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
