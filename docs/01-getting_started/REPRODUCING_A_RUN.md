# Reproducing a pretraining run

[日本語](REPRODUCING_A_RUN.ja.md)

How to get from an empty directory to a trained checkpoint, in the order the steps
have to happen, for each of the five modalities. The README's Quick Start lists the
commands; this page says which of them produce the data the production configs
actually read, what has to be set before each step, and which steps have no working
command in this repository today (§10).

Scope: pretraining only. Downstream evaluation is covered by the task pages under
[`docs/04-evaluation`](../04-evaluation/) and the workflow table in
[`workflows/README.md`](../../workflows/README.md); this page stops at the point
where a checkpoint exists and says which one to take.

Every claim below names the file it was read from. Where the repository does not
settle a question, it says so rather than guessing.

---

## 1. The six stages

| # | Stage | Produces | Where it must run |
|---|---|---|---|
| 1 | Environment | conda env, env vars | login node |
| 2 | Download and prepare | raw + tokenized per-modality trees | compute node |
| 3 | Training-ready build | the directory a config reads | compute node |
| 4 | Pick a config | one file under `molcrawl/tasks/pretrain/configs/` | — |
| 5 | Launch | `checkpoint-<step>/`, `run_manifest.json` | compute node, 4 GPUs |
| 6 | Pick a checkpoint | the weights you report on | — |

Stages 2 and 3 are separate steps with separate outputs, and stage 3 is **not** the
same script for every modality. Getting this wrong is the most common way to train
on the wrong data: see the per-modality table in §4.

**Nothing in stages 2, 3 or 5 may run on a login node.** The numbered
`workflows/01-*-prepare.sh` and `02-*-prepare-gpt2.sh` scripts are `nohup … &`
wrappers, not Slurm jobs — they run wherever they are invoked. The `.sbatch` files
and the `*-slurm.sh` variants are the ones that reach a compute node; §3 and §4 name
the ones that exist, and §10 names the steps for which none exists.

---

## 2. Before you start

### Environment

```bash
conda config --remove channels defaults
conda config --add channels conda-forge
conda config --set channel_priority strict

conda env create --name molcrawl --file=environment.yaml
conda activate molcrawl
pip install --no-build-isolation -e .
```

Details and the Anaconda-channel caveat: [Environment Setup](README.md).

### Environment variables

| Variable | Needed for | If unset |
|---|---|---|
| `LEARNING_SOURCE_DIR` | everything | `molcrawl/core/paths.py:22` falls back to `""`, so dataset paths become `/rna`, `/compounds`, … and fail later with a confusing error. The grid job scripts reject it up front (`workflows/bert-grid.sbatch:79`). |
| `MODEL_OUTPUT_ROOT` | training | Silently falls back to `LEARNING_SOURCE_DIR` (`molcrawl/core/paths.py:136`), i.e. checkpoints are written into the corpus tree. BERT refuses this at startup via `molcrawl/core/output_guard.py`; GPT-2's `train.py` does not call that guard, so the job script does it out of process (`workflows/bert-grid.sbatch:190`). Set it. |
| `GPT2_TOKENIZER_DIR` | `molecule_nat_lang` only | The run asks Hugging Face for the GPT-2 tokenizer, which fails under `TRANSFORMERS_OFFLINE=1`. This killed all 112 jobs of the 2026-11-20 batch grid in 26 s each (`workflows/bert-grid.sbatch:110-116`). Pre-download into `assets/tokenizers/gpt2`; the molnl workflow scripts then export it themselves. |
| `EXPECT_COMMIT` | optional, recommended | No commit pin: the job runs on whatever `HEAD` is at the time it starts, which for a chained run can be days later. Used only by shell scripts, never by Python. |
| `SUBMIT_RECORD` | `workflows/sbatch-watched.sh` | The submitter refuses to run. |

The rules behind these — no absolute server path in tracked source, outputs never
relative to the checkout, the interpreter resolved from the main checkout — are in
[`.claude/skills/portable-run-paths`](../../.claude/skills/portable-run-paths/SKILL.md).

### Storage

The README's "at least 100 GB" is the figure for a small subset of this work, not
for a full build. For orders of magnitude from the repository's own measurements:

- RNA: 329 GB as Arrow, plus 83 GB for the packed memmap the GPT-2 configs read
  ([`RNA_PACKED_MEMMAP.md`](../02-datasets/RNA_PACKED_MEMMAP.md)).
- Genome: 35–48 billion tokens **per subset**, and there are 21 subsets.
- Compounds and molecule_nat_lang are the small ones: 0.51 and 0.33 billion tokens
  (README dataset table, measured 2026-11-09).

Plan per modality, not for the whole set, unless you intend to build all five.

---

## 3. Stage 2 — download and prepare

One entry point per modality, driven by a YAML file in `assets/configs/`:

```bash
python molcrawl/data/<modality>/preparation.py assets/configs/<modality>.yaml
```

| Modality | Config | Source | Lands in |
|---|---|---|---|
| compounds | `compounds.yaml` | ZINC20 (`files.docking.org`), LlaMol parquet set pinned to a commit, OPV | `$LEARNING_SOURCE_DIR/compounds/{data,processed,tokenized,hf_datasets}/` |
| protein_sequence | `protein_sequence.yaml` | UniRef50 FASTA from `ftp.uniprot.org` | `$LEARNING_SOURCE_DIR/protein_sequence/{archive,fasta_file,raw_files,parquet_files}/` |
| rna | `rna.yaml` | CELLxGENE Census (`census_version: 2023-12-15`) | `$LEARNING_SOURCE_DIR/rna/{download_dir,extract,parquet_files}/` |
| genome_sequence | `genome_sequence.yaml` | NCBI RefSeq via `ncbi_genome_download` | `$LEARNING_SOURCE_DIR/genome_sequence/…` |
| molecule_nat_lang | `molecule_nat_lang_config.yaml` | Hugging Face `osunlp/SMolInstruct`, fetched by `molcrawl/data/molecule_nat_lang/download_smolinstruct.sh` first | `$LEARNING_SOURCE_DIR/molecule_nat_lang/…` |

No credentials are needed for any of this. A Hugging Face login is optional for
SMolInstruct, and the credential-gated downloads in the repository (COSMIC, OMIM)
belong to evaluation, not to pretraining.

Slurm job scripts that exist for this stage:
`workflows/01-genome_sequence-prepare-local-slurm.sh`,
`workflows/genome-bert-1024-prep.sbatch`. For compounds, protein and rna there is
none — write one rather than running the `01-*` script on a login node (§10).

Genome is the exception to the "one command per modality" shape: the 21 production
subsets are built by `preparation.py --subset <NAME>`, which runs all four phases
itself and ends at a training-ready directory. See §4.

---

## 4. Stage 3 — the build the configs actually read

This is the step to get right. What each production config opens:

| Modality | Config reads | Built by |
|---|---|---|
| compounds, GPT-2 and BERT | `compounds/organix13/training_ready_hf_dataset_{gpt2,bert}` | `MOLCRAWL_REPO=… ORGANIX13_DIR=… python scripts/run_phase1_2_training_ready_v4_packed.py` — Slurm: `workflows/compounds-v4-packed.sbatch` |
| protein, GPT-2 and BERT | `protein_sequence/training_ready_hf_dataset` | `python molcrawl/data/protein_sequence/dataset/prepare_gpt2.py assets/configs/protein_sequence.yaml` — Slurm: `workflows/02-protein_sequence-prepare-gpt2-slurm.sh` |
| rna, **BERT** | `rna/training_ready_hf_dataset` | `python molcrawl/data/rna/dataset/prepare_gpt2.py assets/configs/rna.yaml` |
| rna, **GPT-2** | `rna/training_ready_bin` (flat `uint16` memmap) | `python scripts/rna_pack_to_bin.py --dataset <arrow> --split {train,valid,test} --out …`, after the Arrow build above |
| molecule_nat_lang, GPT-2 and BERT | `molecule_nat_lang/training_ready_hf_dataset_shuffled` | `PREP_OUT_SUFFIX=_shuffled python molcrawl/data/molecule_nat_lang/dataset/prepare_gpt2.py assets/configs/molecule_nat_lang_config.yaml` — Slurm: `workflows/molnl-prepare-shuffled-corpus.sbatch` |
| genome, 21 subsets | `genome_sequence/<SUBSET>/training_ready_hf_dataset_{gpt2,bert}` | `python molcrawl/data/genome_sequence/preparation.py assets/configs/genome_sequence.yaml --subset <NAME>` (no second script) |
| genome, whole corpus (legacy) | `genome_sequence/training_ready_hf_dataset` | `python molcrawl/data/genome_sequence/dataset/prepare_gpt2.py assets/configs/genome_sequence.yaml` |

Four things this table is here to prevent:

- **RNA GPT-2 needs a second build.** The four `configs/rna/gpt2_*.py` set
  `rna_bin_dir`; the Arrow set alone will not start them. `RNABinDataset` refuses a
  directory that is missing, truncated or of the wrong dtype, so this fails at
  startup rather than quietly. Why the memmap exists, and what the build should
  produce, is [`RNA_PACKED_MEMMAP.md`](../02-datasets/RNA_PACKED_MEMMAP.md): 1.36 s
  per iteration against 8.20 s from Arrow, and 3 h 38 min to build all three splits.
- **Compounds does not use `molcrawl/data/compounds/dataset/prepare_gpt2.py`.**
  That script builds the GuacaMol benchmark set. The pretraining corpus comes from
  the packed v4 script, and `COMPOUNDS_DATASET_DIR` in `molcrawl/core/paths.py` is
  marked legacy — not for new pretraining.
- **Genome subsets have no stage-3 script.** `preparation.py --subset` is the whole
  pipeline. The 21 subsets are the CSV files in
  `assets/genome_species_list/subsets/`. `GENOME_SUBSET` must be set at training
  time or the config raises on import, and
  `scripts/verify_genome_training_source.py` is the gate that tells a v2
  (contig-split) export from a pre-v2 one — they share names and layout, so a wrong
  `LEARNING_SOURCE_DIR` would otherwise train on the wrong data silently.
  `workflows/genome-train.sbatch:66-70` runs it and refuses to launch on failure.
- **`PREP_OUT_SUFFIX` is how you avoid overwriting a finished build.** Every prep
  module honours it. For molnl the production corpus *is* the suffixed one
  (`_shuffled`); the unsuffixed tree is kept for the Mol-Instructions fine-tuning
  path.

---

## 5. Stage 4 — picking a config

A config is a plain Python file of module-level assignments, `exec`'d into the entry
point's globals by `molcrawl/models/{gpt2,bert}/configurator.py`. Consequences:

- Grid configs do `from ..bert_small import *` and then override two or three names,
  so you cannot read a run's learning rate by grepping its config file. The job
  scripts resolve values by executing the config with `runpy.run_path`
  (`workflows/bert-grid.sbatch:158-176`); do the same when you need to know.
- `--key=value` on the command line must name a key the entry point already
  declares, and the type must match, or the run stops with `Unknown config key` /
  `Type mismatch`. The config file is applied first, overrides second.
- The configurator prints `Overriding config with <path>`, which is the line that
  links a Slurm log back to a config.

**Which config is which run** is answered by the generated
[pretraining config index](../../molcrawl/tasks/pretrain/configs/README.md): one row
per config file, with the dates it was launched, how many jobs ran, and the GPU-hours
they used. It is regenerated by `workflows/pretrain-config-index.sbatch` — do not
edit it by hand. An empty "Launched on" means no job in the accounting window loaded
it; it does not prove the config never ran.

There is no file that labels a config "production". The production grid arms are
enumerated literally in the submitters (`workflows/submit-bert-grids.sh`,
`workflows/submit-rna-gpt2-grid.sh`), and in the index they are the rows with many
jobs and large GPU-hours.

Two settings a new config must get right:

- **Seed.** `seed = 42`, written in the config, never on the command line. A
  seed-variance run uses 1 and 17; a point added to an existing grid takes the
  seed of the arms already there. The rules and the exceptions are
  [`.claude/skills/config-seed-policy`](../../.claude/skills/config-seed-policy/SKILL.md).
  `data_seed` is refused when it differs from `seed`, because nothing reads it.
- **`expected_global_batch`.** When set, the run stops at startup if
  `batch × accumulation × world_size` differs. It exists because genome once
  trained at 640 against an intended 2,560, and the protein learning-rate pilots at
  480 (`molcrawl/models/gpt2/train.py:380-390`). A smoke test on a different GPU
  count must say so explicitly with `--expected_global_batch=<n>`, and is then not
  comparable with the ladder.

---

## 6. Stage 5 — launching

### On the cluster

BERT, one arm, from the repository root:

```bash
sbatch --export=ALL,MODALITY=rna,LEARNING_SOURCE_DIR=<input root>,\
MODEL_OUTPUT_ROOT=<output root>,CONFIG=molcrawl/tasks/pretrain/configs/rna/bert_small_lr1e4.py,SEGMENT=1 \
  workflows/bert-grid.sbatch
```

GPT-2, one arm (`rna-gpt2-grid.sbatch`, `protein-gpt2-grid.sbatch`,
`compounds-gpt2-grid.sbatch`, `molnl-gpt2-grid.sbatch`): the required variables are
`GRID_CONFIG`, `LEARNING_SOURCE_DIR`, `MODEL_OUTPUT_ROOT`. Genome has its own pair,
`genome-{bert,gpt2}-train.sbatch`. The "where to start" table in
[`scripts/README.md`](../../scripts/README.md) lists all of them.

Both paths require 4 GPUs and run `torchrun --standalone --nproc_per_node=4`. The
output directory is derived from the config, not passed in: `bert-grid.sbatch`
checks that it sits under `MODEL_OUTPUT_ROOT` and that its name contains `-lr`, so
three learning rates of one size cannot land in one directory.

Submit through `workflows/sbatch-watched.sh` rather than bare `sbatch`:

```bash
SUBMIT_RECORD=<file> workflows/sbatch-watched.sh <label> -- <sbatch args…>
```

It prints the job id like `sbatch --parsable`, appends it to a record, and chains a
job with `--dependency=afternotok` so Slurm writes down a bad ending whether or not
anyone is watching. Four compounds BERT runs once died on a Friday evening and were
not noticed until Monday, because the only watcher was a background shell inside the
session that had submitted them.

### Runs longer than the walltime

Neither path finishes a production run in one job.

- **GPT-2 "links":** `init_from="resume"` is in the base config. Link 1 starts from
  an empty output directory, later links continue, and a link whose run already
  reached `max_iters` exits at once — so over-provisioning links is cheap. Chain
  with `--dependency=afterany`, not `afterok`: a job cut by the walltime ends
  `TIMEOUT`.
- **BERT "segments":** `SEGMENT=1` is the first, `2, 3, …` continue.
  `bert-grid.sbatch` refuses segment 1 when checkpoints exist, refuses a later
  segment when none exist, refuses a `max_steps` that differs from the newest
  checkpoint's, and checks with `sacct` that the predecessor ended `TIMEOUT`.
  `COMPLETED` is refused; `CANCELLED` needs `RESUME_AFTER_CANCELLED=<that job id>`.

Extending a finished BERT run to a larger `max_steps` (`EXTEND=1`) turns on a
further gate, and the file that decides it is `scheduler.pt`: restoring it brings
back `base_lrs` and `last_epoch`, so a naive extension resumes at the original peak
rate with the warmup already behind it. Deleting the file is not the fix either —
transformers 4.45.1 guards the optimizer and scheduler loads with one `if` on that
file, so removing it drops the Adam moments as well. Only a staged rewrite
(`scripts/prepare_rna_extension.py --scheduler rewrite`) is accepted.

### On one machine

The README's single-process and `torchrun` commands work for a smoke test. They do
not reproduce a production run: the batch guard will stop them unless you override
it, and a run that overrides it is not comparable with the ladder.

---

## 7. What a finished run leaves behind

Under the run's output directory (`<MODEL_OUTPUT_ROOT>/<domain>/{gpt2,bert}-output/<domain>-<size>[-lr…]`):

| File | Written by | Holds |
|---|---|---|
| `checkpoint-<step>/` | both | weights; BERT additionally `trainer_state.json`, `optimizer.pt`, `scheduler.pt`; GPT-2 `training_state.bin` and per-rank RNG |
| `ckpt.pt` | GPT-2 | the best-val weights, rewritten only on improvement |
| `run_manifest.json` | both | the resolved config beside its defaults, the seed, `expected_global_batch`, `world_size`, `LEARNING_SOURCE_DIR`, and a warning if the tree was dirty |
| `segments.log` | BERT job script | one line per segment: segment number, job id, date |

Slurm logs, stdout and stderr together: `workflows/slurm-logs/%x-%j.out`.

`run_manifest.json` is the artifact to read when asking what a run actually did; the
config file alone does not tell you, because of the import-and-override pattern and
the command-line overrides the job script adds.

---

## 8. Stage 6 — which checkpoint

**The saved checkpoint with the lowest validation loss; on a tie, the earlier step.**
Not the final step.

For GPT-2 the final weights are materially worse than the best: across the 21
nine-epoch genome runs the end sits above the best by a median of +0.1800 and at
most +0.5958. The full statement of the rule, with the one run that does not fit it,
is [`GENOME_ADOPTED_CHECKPOINTS_GPT2.md`](../11-decisions/GENOME_ADOPTED_CHECKPOINTS_GPT2.md)
and its BERT counterpart. nanoGPT's `ckpt.pt` already holds the best-val weights;
BERT records the best in `trainer_state.json` as `best_model_checkpoint`, and the
step number — not that absolute path — is what to carry forward.

Do not line up best-val across different data. Genome subsets differ in difficulty;
comparison is within one subset.

---

## 9. Evaluation and reporting

The evaluation harness is one package per task under
`molcrawl/tasks/evaluation/<task>/`, each with a `__main__.py` and a
`workflows/eval-<task>.sh` driver, with the data fetches in
`workflows/data/eval-data-<task>.sh`. Every evaluator writes `metrics.json`,
`REPORT.md`, `predictions.jsonl` and `predictions.txt`. The table of tasks per
modality is in [`workflows/README.md`](../../workflows/README.md). Credential-gated
downloads (COSMIC, OMIM) read a repository-root `.env`.

For loss figures and the numbers quoted off them, the checks a figure has to pass
before it is shown to anyone are in
[`.claude/skills/run-completion-figures`](../../.claude/skills/run-completion-figures/SKILL.md).

---

## 10. What does not reproduce from this repository as it stands

Verified gaps, each worth fixing before anyone is asked to follow this page end to
end:

1. **Compounds has no runnable stage-1 → stage-3 link.**
   `scripts/run_phase1_2_training_ready_v4_packed.py` reads `OrganiX13.parquet` from
   `$ORGANIX13_DIR`, and nothing documented produces that file:
   `molcrawl/data/compounds/preparation.py` calls `download_datasets_individually`,
   not `download_datasets`, so `combine_all` is never reached, and both
   `scripts/run_phase1_1_combine_all.py` and `…_v3.py` hard-code
   `/lustre/home/matsubara/…` paths that no longer exist. The function itself is
   intact at
   `molcrawl/data/compounds/dataset/organix13/combine_all.py:142`; what is missing
   is a portable caller for it.
2. **No Slurm job script** for compounds stage 1, protein stage 1, rna stage 1 and 2,
   or `scripts/rna_pack_to_bin.py`. The `01-*`/`02-*` shell scripts are `nohup`
   wrappers, so following the README literally runs these on a login node. The rna
   memmap build was done through ad-hoc submissions, which left no committed job
   script.
3. **Site paths in prep job scripts.** `workflows/_stage_genome_from_local.sh` hard-codes
   `/work/hps0/home/ea0056/MolCrawl` and `/home/ea0056/genome`;
   `workflows/02-{protein_sequence,molecule_nat_lang}-prepare-gpt2-slurm.sh` write their
   logs to `../learning_source_20260520_uncapped/…`. They need the paths overridden
   by environment variable before they run anywhere else.
4. **`configs/molecule_nat_lang/bert_large.py:17-19`** re-derives the corpus root from
   the environment with a local default instead of importing
   `molcrawl.core.paths`. It is the one config that resolves to a plausible wrong
   directory when `LEARNING_SOURCE_DIR` is unset, rather than failing.
5. **The README's dataset statistics table is dated 2026-11-09** and its "at least
   100 GB" storage figure predates the current builds. The table reproduces through
   `workflows/readme-dataset-stats.sbatch`.

---

## 11. Checklist for one run

- [ ] `LEARNING_SOURCE_DIR` and `MODEL_OUTPUT_ROOT` set, output root outside every input tree
- [ ] stage-3 build present at exactly the path the config reads (§4) — for rna GPT-2, the memmap too
- [ ] config's `seed` is 42, or matches the arms it is being compared with
- [ ] `expected_global_batch` matches the 4-GPU launch
- [ ] molecule_nat_lang: `GPT2_TOKENIZER_DIR` points at a populated directory
- [ ] genome: `GENOME_SUBSET` set, and `verify_genome_training_source.py` passes
- [ ] submitted through `sbatch-watched.sh` with `SUBMIT_RECORD` set
- [ ] segments or links chained with `--dependency=afterany`, enough of them, plus one
- [ ] after it ends: `run_manifest.json` read, and the outcome checked with
      `scripts/check_job_outcomes.py` rather than from memory
