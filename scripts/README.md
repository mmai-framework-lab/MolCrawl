# Script catalogue

[日本語](README.ja.md)

What each script under `scripts/`, `workflows/` and `misc/` is for. 827 files, in 458 rows.

**Generated** from [`script_catalogue.tsv`](script_catalogue.tsv) by `python scripts/script_catalogue.py`;
edit the TSV, not this file. `--check` reports any script that is missing from it.

- `scripts/` holds the programs: they derive, check, measure, tabulate and draw.
- `workflows/` holds what is submitted or run from a shell: `.sbatch` files are Slurm jobs, `submit-*.sh`
  submit many jobs at once, and the numbered `0x-*.sh` are the original step-by-step scripts.
- A program and the job that runs it share a row. Training itself is in
  `molcrawl/models/<model>/` (`train.py` for GPT-2 and Llama, `main.py` for the others), which the training jobs call.
- Pretraining configs have [their own index](../molcrawl/tasks/pretrain/configs/README.md).

## Where to start

| To do this | Use |
|---|---|
| Train one BERT run | [`workflows/bert-grid.sbatch`](../workflows/bert-grid.sbatch) |
| Train one GPT-2 run: compounds, rna, protein | [`workflows/compounds-gpt2-grid.sbatch`](../workflows/compounds-gpt2-grid.sbatch)<br>[`workflows/rna-gpt2-grid.sbatch`](../workflows/rna-gpt2-grid.sbatch)<br>[`workflows/protein-gpt2-grid.sbatch`](../workflows/protein-gpt2-grid.sbatch) |
| Train one GPT-2 run: molnl (learning-rate grid, batch-size grid) | [`workflows/molnl-gpt2-grid.sbatch`](../workflows/molnl-gpt2-grid.sbatch)<br>[`workflows/molnl-batch-sweep-gpt2.sbatch`](../workflows/molnl-batch-sweep-gpt2.sbatch) |
| Train one genome run (BERT, GPT-2) | [`workflows/genome-bert-train.sbatch`](../workflows/genome-bert-train.sbatch)<br>[`workflows/genome-gpt2-train.sbatch`](../workflows/genome-gpt2-train.sbatch) |
| Submit a batch-size grid | [`workflows/submit-compounds-batch-sweep.sh`](../workflows/submit-compounds-batch-sweep.sh)<br>[`workflows/submit-molnl-batch-sweep.sh`](../workflows/submit-molnl-batch-sweep.sh)<br>[`workflows/submit-protein-batch-sweep.sh`](../workflows/submit-protein-batch-sweep.sh)<br>[`workflows/submit-rna-batch-sweep.sh`](../workflows/submit-rna-batch-sweep.sh) |
| Submit any job and have a failure recorded | [`workflows/sbatch-watched.sh`](../workflows/sbatch-watched.sh) |
| See how submitted jobs ended | [`check_job_outcomes.py`](check_job_outcomes.py) |
| List every training run | [`run_inventory_scan.py`](run_inventory_scan.py) |
| Find which config was launched when | [`pretrain_config_index.py`](pretrain_config_index.py) |
| Check the seeds before a launch | [`check_seed_declarations.py`](check_seed_declarations.py) |
| Run the unit tests | [`workflows/unit-tests.sbatch`](../workflows/unit-tests.sbatch) |

## Words used below

| Word | Meaning |
|---|---|
| molnl | the `molecule_nat_lang` modality |
| grid | a set of runs that vary model size, learning rate or batch size in a fixed pattern |
| arm | one run of a grid, with one setting of those values |
| cell | the arms of one model size and one batch size, which differ only in learning rate |
| segment | one job of a run too long for a single job; the next one resumes from its checkpoint |
| floor, baseline | the score of a predictor that uses no trained model |
| probe | a simple classifier trained on a model's frozen output, or a short test run, as the row says |
| adopted checkpoint | the checkpoint of a run chosen for evaluation |
| order, judgment | a dated instruction document the script was written for |

† The script contains a path on the previous machine (`/lustre/home/`). Check the path before running it.
On a row with several files, at least one of them does.

**Added** is the date the file first appeared in git, the earliest one when a row has several files.

## Sections

- [Shared machinery: submission, watching, environment, tests](#common) (13 files)
- [Data preparation (download, tokenize, pack)](#prep) (38 files)
- [ZINC-22 acquisition](#zinc) (14 files)
- [One script per model size (the original launchers)](#persize) (126 files)
- [BERT launchers shared across modalities](#bert) (19 files)
- [compounds](#compounds) (68 files)
- [genome_sequence](#genome) (48 files)
- [genome: ClinVar evaluation](#clinvar) (53 files)
- [molecule_nat_lang (molnl)](#molnl) (63 files)
- [molnl: retrieval evaluation](#molnlret) (28 files)
- [protein_sequence](#protein) (24 files)
- [protein: ProteinGym evaluation](#pgym) (14 files)
- [rna](#rna) (57 files)
- [rna: cell-type evaluation](#rnaeval) (38 files)
- [Checks on configs, seeds and data](#config) (48 files)
- [Checkpoints: which one is adopted, and rescoring](#ckpt) (21 files)
- [Inventories, figures and report tables](#report) (37 files)
- [Downstream evaluation: fetching the data](#evald) (22 files)
- [Downstream evaluation: running it](#evalr) (31 files)
- [Earlier campaigns (May to July 2026), kept for the record](#old) (55 files)
- [Web viewer, experiment tracking, model hub](#web) (10 files)

## Submitters and their dry-run switch

Some of these scripts submit jobs as soon as they are run, others only print the plan. The switch between the
two is not the same everywhere, so check this table before running one.

| Behavior | Scripts |
|---|---|
| **Prints only.** `SUBMIT=1` submits. | [`workflows/submit-bert-grids.sh`](../workflows/submit-bert-grids.sh)<br>[`workflows/submit-compounds-bert-grid.sh`](../workflows/submit-compounds-bert-grid.sh)<br>[`workflows/submit-protein-proteingym-official-fullassay.sh`](../workflows/submit-protein-proteingym-official-fullassay.sh)<br>[`workflows/submit-protein-proteingym-official-indels.sh`](../workflows/submit-protein-proteingym-official-indels.sh)<br>[`workflows/submit-protein-proteingym-rescore-bert-smed.sh`](../workflows/submit-protein-proteingym-rescore-bert-smed.sh)<br>[`workflows/submit-protein-proteingym-rescore.sh`](../workflows/submit-protein-proteingym-rescore.sh) |
| **Prints only.** `DRY_RUN=no` submits. | [`workflows/submit-rna-ck-sensitivity.sh`](../workflows/submit-rna-ck-sensitivity.sh) |
| **Submits.** `DRY=1` prints only. Stops if `DRY_RUN` is set by mistake. | [`workflows/submit-compounds-batch-sweep.sh`](../workflows/submit-compounds-batch-sweep.sh)<br>[`workflows/submit-molnl-batch-sweep.sh`](../workflows/submit-molnl-batch-sweep.sh) |
| **Submits.** `DRY=1` prints only. `DRY_RUN=1` is ignored and the jobs are submitted. | [`workflows/submit-compounds-gpt2-seedvar.sh`](../workflows/submit-compounds-gpt2-seedvar.sh)<br>[`workflows/submit-compounds-reval.sh`](../workflows/submit-compounds-reval.sh)<br>[`workflows/submit-genome-bert-production.sh`](../workflows/submit-genome-bert-production.sh)<br>[`workflows/submit-protein-batch-sweep.sh`](../workflows/submit-protein-batch-sweep.sh) |
| **Submits.** `DRY_RUN=1` prints only. `DRY=1` is ignored and the jobs are submitted. | [`workflows/submit-genome-chain.sh`](../workflows/submit-genome-chain.sh)<br>[`workflows/submit-genome-production.sh`](../workflows/submit-genome-production.sh)<br>[`workflows/submit-rna-batch-sweep.sh`](../workflows/submit-rna-batch-sweep.sh)<br>[`workflows/submit-rna-bert-continue.sh`](../workflows/submit-rna-bert-continue.sh)<br>[`workflows/submit-rna-bert-grid-fill.sh`](../workflows/submit-rna-bert-grid-fill.sh)<br>[`workflows/submit-rna-bert-xl-lower.sh`](../workflows/submit-rna-bert-xl-lower.sh)<br>[`workflows/submit-rna-bert-xl.sh`](../workflows/submit-rna-bert-xl.sh)<br>[`workflows/submit-rna-extend-1118.sh`](../workflows/submit-rna-extend-1118.sh)<br>[`workflows/submit-rna-gpt2-9epoch-continue.sh`](../workflows/submit-rna-gpt2-9epoch-continue.sh)<br>[`workflows/submit-rna-gpt2-9epoch.sh`](../workflows/submit-rna-gpt2-9epoch.sh)<br>[`workflows/submit-rna-gpt2-grid.sh`](../workflows/submit-rna-gpt2-grid.sh)<br>[`workflows/submit-rna-gpt2-lr1p2e3.sh`](../workflows/submit-rna-gpt2-lr1p2e3.sh)<br>[`workflows/submit-rna-gpt2-remeasure.sh`](../workflows/submit-rna-gpt2-remeasure.sh)<br>[`workflows/submit-rna-gpt2-reval.sh`](../workflows/submit-rna-gpt2-reval.sh)<br>[`workflows/submit-rna-gpt2-seedvar.sh`](../workflows/submit-rna-gpt2-seedvar.sh)<br>[`workflows/submit-rna-microbatch-probe.sh`](../workflows/submit-rna-microbatch-probe.sh) |
| **Submits.** The argument `--dry-run` prints only. | [`workflows/eval-subset-pretrain-9runs.sh`](../workflows/eval-subset-pretrain-9runs.sh) |
| **Submits.** There is no way to print only. | [`autopilot/kick_lr_sweep.sh`](autopilot/kick_lr_sweep.sh) †<br>[`autopilot/sbatch/kick_lost17_rerun.sh`](autopilot/sbatch/kick_lost17_rerun.sh) †<br>[`submit_all_mlm_acc.sh`](submit_all_mlm_acc.sh) †<br>[`workflows/molnl-chebi20-submit.sh`](../workflows/molnl-chebi20-submit.sh) |

<a id="common"></a>

## Shared machinery: submission, watching, environment, tests

| Script | What it does | Added |
|---|---|---|
| [`workflows/common_functions.sh`](../workflows/common_functions.sh) | Shell functions the older `0x-*.sh` and `eval-*.sh` scripts source: input-root check, GPU selection, background launch. | 2026-01-23 |
| [`workflows/sbatch-watched.sh`](../workflows/sbatch-watched.sh) | Submit a job in place of plain `sbatch`: records the job ID and chains a failure recorder behind it. | 2026-10-19 |
| [`workflows/on-job-failure.sbatch`](../workflows/on-job-failure.sbatch) | The failure recorder `sbatch-watched.sh` chains; writes down that a watched job ended badly. | 2026-10-19 |
| [`check_job_outcomes.py`](check_job_outcomes.py) | Read back from Slurm how the jobs in a submission record ended. | 2026-10-19 |
| [`workflows/slurm_submit.sh`](../workflows/slurm_submit.sh) | Wrap any workflow shell script as one Slurm job. | 2026-04-21 |
| [`run_progress.py`](run_progress.py) | Progress of running HF Trainer jobs, from the step counter, the clock and Slurm. | 2026-09-11 |
| [`workflows/netrun/netrun.sh`](../workflows/netrun/netrun.sh) | Run one command with a working DNS resolver, for jobs that download something. | 2026-10-06 |
| [`workflows/unit-tests.sbatch`](../workflows/unit-tests.sbatch) | Run the unit tests on a compute node; `TESTS` narrows the selection. | 2026-08-20 |
| [`workflows/run-unit-tests.sbatch`](../workflows/run-unit-tests.sbatch) | Same job as `unit-tests.sbatch`, written separately; requests no GPU. | 2026-09-12 |
| [`workflows/ci-unit-tests.sbatch`](../workflows/ci-unit-tests.sbatch) | Run `tests/unit` with the package versions CI pins, given as `MOLCRAWL_PYTHON`. | 2026-10-21 |
| [`workflows/signal-delivery-probe.sbatch`](../workflows/signal-delivery-probe.sbatch) | Check which process receives Slurm's `--signal` when `torchrun` is started without `srun`. | 2026-09-12 |
| [`workflows/00-first.sh`](../workflows/00-first.sh) | First-time setup: conda channels, environment, editable install. | 2026-01-23 |
| [`workflows/reboot-cause-check.sh`](../workflows/reboot-cause-check.sh) | Collect evidence for why a machine rebooted unexpectedly. | 2026-01-23 |

<a id="prep"></a>

## Data preparation (download, tokenize, pack)

| Script | What it does | Added |
|---|---|---|
| [`workflows/01-compounds_prepare.sh`](../workflows/01-compounds_prepare.sh) | compounds: prepare the OrganiX13 corpus. | 2026-01-23 |
| [`workflows/01-compounds_chembl-prepare.sh`](../workflows/01-compounds_chembl-prepare.sh) | compounds: download ChEMBL 36 and prepare it for fine-tuning. | 2026-03-13 |
| [`workflows/01-compounds_guacamol-prepare.sh`](../workflows/01-compounds_guacamol-prepare.sh) | compounds: download the GuacaMol benchmark SMILES. | 2026-01-23 |
| [`workflows/01-genome_sequence-prepare.sh`](../workflows/01-genome_sequence-prepare.sh) | genome: download RefSeq and prepare it. | 2026-01-23 |
| [`workflows/01-genome_sequence-prepare-local.sh`](../workflows/01-genome_sequence-prepare-local.sh) | genome: the same preparation from a FASTA already on disk. | 2026-05-20 |
| [`workflows/01-genome_sequence-prepare-local-slurm.sh`](../workflows/01-genome_sequence-prepare-local-slurm.sh) † | genome: the tokenize step split by species range, so several jobs can share it. | 2026-06-08 |
| [`workflows/01-genome_sequence_clinvar-prepare.sh`](../workflows/01-genome_sequence_clinvar-prepare.sh) | genome: prepare the ClinVar fine-tuning data. | 2026-03-13 |
| [`workflows/01-molecule_nat_lang-prepare.sh`](../workflows/01-molecule_nat_lang-prepare.sh) | molnl: prepare SMolInstruct. | 2026-03-02 |
| [`workflows/01-molecule_nat_lang_mol_instructions-prepare.sh`](../workflows/01-molecule_nat_lang_mol_instructions-prepare.sh) | molnl: download Mol-Instructions and prepare it. | 2026-03-11 |
| [`workflows/01-protein_sequence-prepare.sh`](../workflows/01-protein_sequence-prepare.sh) | protein: prepare UniRef50. | 2026-01-23 |
| [`workflows/01-protein_sequence_proteingym-prepare.sh`](../workflows/01-protein_sequence_proteingym-prepare.sh) | protein: download ProteinGym v1.3 DMS substitutions for fine-tuning. | 2026-03-12 |
| [`workflows/01-rna-prepare.sh`](../workflows/01-rna-prepare.sh) | rna: prepare CELLxGENE. | 2026-01-23 |
| [`workflows/01-rna_celltype-prepare.sh`](../workflows/01-rna_celltype-prepare.sh) | rna: download the Geneformer cell-type annotation set for fine-tuning. | 2026-03-13 |
| `workflows/02-{genome_sequence,molecule_nat_lang,protein_sequence,rna}-prepare-gpt2.sh` (4 files) | Turn one modality's prepared data into the GPT-2 training dataset (runs that modality's `prepare_gpt2`). | 2026-01-23 |
| `workflows/02-{genome_sequence,molecule_nat_lang,protein_sequence}-prepare-gpt2-slurm.sh` (3 files) | The same step as a Slurm job, written for the rebuild without the 50k-row cap. | 2026-06-08 |
| [`workflows/02-compounds-prepare-gpt2.sh`](../workflows/02-compounds-prepare-gpt2.sh) | compounds: the GPT-2 dataset from GuacaMol SMILES. | 2026-01-23 |
| [`workflows/02-compounds_organix13-prepare-gpt2.sh`](../workflows/02-compounds_organix13-prepare-gpt2.sh) | compounds: the GPT-2 dataset from the OrganiX13 corpus. | 2026-01-23 |
| [`run_phase1_2_training_ready_v4_packed.py`](run_phase1_2_training_ready_v4_packed.py)<br>[`workflows/compounds-v4-packed.sbatch`](../workflows/compounds-v4-packed.sbatch) | compounds: the current training data, SMILES packed into 1,024-token blocks. | 2026-08-05 |
| [`run_phase1_1_combine_all_v3.py`](run_phase1_1_combine_all_v3.py) † | compounds: combine the raw sources into one OrganiX13 parquet, duplicates removed. | 2026-07-16 |
| [`workflows/molnl-prepare-shuffled-corpus.sbatch`](../workflows/molnl-prepare-shuffled-corpus.sbatch) | molnl: rebuild the packed corpus with records shuffled before packing. | 2026-09-07 |
| [`rna_pack_to_bin.py`](rna_pack_to_bin.py) | rna: write a training split as one flat uint16 memmap file. | 2026-08-25 |
| [`workflows/genome-bert-1024-prep.sbatch`](../workflows/genome-bert-1024-prep.sbatch) | genome: rebuild the BERT dataset at a 1,024-token window. | 2026-09-01 |
| [`build_genome_bert_from_gpt2.py`](build_genome_bert_from_gpt2.py)<br>[`workflows/genome-bert-from-gpt2.sbatch`](../workflows/genome-bert-from-gpt2.sbatch) | genome: derive the BERT dataset from the GPT-2 one instead of cutting windows again. | 2026-09-02 |
| [`rerun_phase4_subset_arrow.py`](rerun_phase4_subset_arrow.py) | genome: redo only the parquet-to-Arrow step for the 21 subsets, with the shuffled split. | 2026-06-16 |
| [`train_shared_tokenizer_r3.py`](train_shared_tokenizer_r3.py) † | genome: train the shared tokenizer on its own, watching memory. | 2026-06-08 |
| [`make_packed_slices_128.py`](make_packed_slices_128.py) | compounds comparison data: packed 1,024 blocks cut into 128-token rows. | 2026-08-10 |
| [`make_single_molecule_1024.py`](make_single_molecule_1024.py) | compounds comparison data: one molecule per row, padded to 1,024. | 2026-08-10 |
| [`make_single_protein_1024.py`](make_single_protein_1024.py) | protein comparison data: one protein per 1,024 block. | 2026-08-20 |
| [`workflows/bert-prepare-tokenizer.sbatch`](../workflows/bert-prepare-tokenizer.sbatch) | Write a modality's custom tokenizer once, before many runs start at the same time. | 2026-09-16 |
| [`workflows/convert_molecule_nat_lang_to_arrow.sh`](../workflows/convert_molecule_nat_lang_to_arrow.sh) | molnl: convert the tokenized parquet into split Arrow files. | 2026-03-02 |
| [`workflows/create_sample_vocab.sh`](../workflows/create_sample_vocab.sh) | Write a small sample SMILES vocabulary file. | 2026-01-23 |

<a id="zinc"></a>

## ZINC-22 acquisition

| Script | What it does | Added |
|---|---|---|
| [`zinc22_tranche_inventory.py`](zinc22_tranche_inventory.py)<br>[`workflows/zinc22-inventory.sbatch`](../workflows/zinc22-inventory.sbatch) | 1. List every 2D tranche file with its size; downloads nothing. | 2026-10-05 |
| [`zinc22_fetch.py`](zinc22_fetch.py)<br>[`workflows/zinc22-fetch.sbatch`](../workflows/zinc22-fetch.sbatch) | 2. Fetch the files in that list; resumable. | 2026-10-05 |
| [`zinc22_reconcile.py`](zinc22_reconcile.py) | 3. Check the fetched tree against the list. | 2026-10-05 |
| [`zinc22_verify_gzip.py`](zinc22_verify_gzip.py)<br>[`workflows/zinc22-verify-gzip.sbatch`](../workflows/zinc22-verify-gzip.sbatch) | 4. Read every file to its end to find broken transfers. | 2026-10-05 |
| [`zinc22_prepare.py`](zinc22_prepare.py)<br>[`workflows/zinc22-prepare.sbatch`](../workflows/zinc22-prepare.sbatch) | 5. Tokenize and pack each file into a shard. | 2026-10-05 |
| [`zinc22_assemble.py`](zinc22_assemble.py)<br>[`workflows/zinc22-assemble.sbatch`](../workflows/zinc22-assemble.sbatch) | 6. Assign each packed block to train, valid or test. | 2026-10-05 |
| [`zinc22_manifest.py`](zinc22_manifest.py) | 7. Write one manifest describing the corpus that was built. | 2026-10-05 |
| [`profile_smiles_corpus.py`](profile_smiles_corpus.py)<br>[`workflows/profile-smiles-corpus.sbatch`](../workflows/profile-smiles-corpus.sbatch) | What a SMILES corpus loses at each filter the ZINC-22 order specifies. | 2026-10-05 |

<a id="persize"></a>

## One script per model size (the original launchers)

| Script | What it does | Added |
|---|---|---|
| `workflows/03a-compounds-train-gpt2-{small,medium,large,xl}.sh` (4 files) | Pretrain compounds GPT-2. | 2026-03-19 |
| `workflows/03a-{genome_sequence,molecule_nat_lang,protein_sequence,rna}-train-{small,medium,large,xl}.sh` (16 files) | Pretrain GPT-2 for the named modality. | 2026-01-23 |
| `workflows/03a-{genome_sequence,molecule_nat_lang,protein_sequence}-train-small-extend.sh` (3 files) | Pretrain GPT-2 small with the `gpt2_small_extend` config. | 2026-06-08 |
| [`workflows/03a-genome_sequence-train-gpt2-small-subset.sh`](../workflows/03a-genome_sequence-train-gpt2-small-subset.sh) | Pretrain genome GPT-2 small on one of the species subsets. | 2026-06-08 |
| [`workflows/03b-genome_sequence-train-wandb-small.sh`](../workflows/03b-genome_sequence-train-wandb-small.sh) | Pretrain genome GPT-2 small with Weights & Biases logging on. | 2026-01-23 |
| `workflows/03c-{compounds,molecule_nat_lang,protein_sequence,rna}-train-bert-{small,medium,large}.sh` (12 files) | Pretrain BERT for the named modality. | 2026-01-23 |
| `workflows/03c-genome_sequence-train-bert-{small,medium,large,xl}.sh` (4 files) | Pretrain genome BERT. | 2026-01-23 |
| [`workflows/03c-genome_sequence-train-bert-small-subset.sh`](../workflows/03c-genome_sequence-train-bert-small-subset.sh) | Pretrain genome BERT small on one of the species subsets. | 2026-06-08 |
| `workflows/03d-genome_sequence-train-dnabert2-{small,medium,large}.sh` (3 files) | Pretrain DNABERT-2 on genome sequence. | 2026-01-23 |
| `workflows/03e-protein_sequence-train-esm2-{small,medium,large}.sh` (3 files) | Pretrain ESM-2 on protein sequence. | 2026-01-23 |
| `workflows/03g-compounds-train-chemberta2-{small,medium,large}.sh` (3 files) | Pretrain ChemBERTa-2 on SMILES. | 2026-01-23 |
| `workflows/03h-{compounds,genome_sequence,molecule_nat_lang,protein_sequence}-train-llama-{small,medium,large}.sh` (12 files) | Pretrain Llama for the named modality. | 2026-05-19 |
| `workflows/03h-{genome_sequence,molecule_nat_lang,protein_sequence}-train-llama-xl.sh` (3 files) † | Pretrain Llama xl for the named modality. | 2026-05-19 |
| `workflows/03h-{molecule_nat_lang,protein_sequence}-train-llama-small-extend.sh` (2 files) | Pretrain Llama small with the extended-schedule config. | 2026-06-08 |
| `workflows/03i-{compounds,genome_sequence,molecule_nat_lang,protein_sequence,rna}-train-roberta-{small,medium,large}.sh` (15 files) | Pretrain RoBERTa for the named modality. | 2026-05-19 |
| `workflows/03a-compounds_chembl-train-gpt2-{small,medium,large,xl}.sh` (4 files)<br>`workflows/03c-compounds_chembl-train-bert-{small,medium,large}.sh` (3 files) | Fine-tune compounds GPT-2 / BERT on ChEMBL. | 2026-03-13 |
| `workflows/03a-compounds_guacamol-train-{small,medium,large,xl}.sh` (4 files)<br>`workflows/03c-compounds_guacamol-train-bert-{small,medium,large}.sh` (3 files) | Fine-tune compounds GPT-2 / BERT on GuacaMol. | 2026-01-23 |
| `workflows/03a-genome_sequence_clinvar-train-gpt2-{small,medium,large,xl}.sh` (4 files)<br>`workflows/03c-genome_sequence_clinvar-train-bert-{small,medium,large}.sh` (3 files) | Fine-tune genome GPT-2 / BERT on ClinVar. | 2026-03-13 |
| `workflows/03a-molecule_nat_lang_mol_instructions-train-{small,medium,large,xl}.sh` (4 files)<br>`workflows/03c-molecule_nat_lang_mol_instructions-train-bert-{small,medium,large}.sh` (3 files) | Fine-tune molnl GPT-2 / BERT on Mol-Instructions. | 2026-03-11 |
| `workflows/03a-protein_sequence_proteingym-train-gpt2-{small,medium,large,xl}.sh` (4 files)<br>`workflows/03c-protein_sequence_proteingym-train-bert-{small,medium,large}.sh` (3 files) | Fine-tune protein GPT-2 / BERT on ProteinGym DMS. | 2026-03-12 |
| `workflows/03a-rna_celltype-train-gpt2-{small,medium,large,xl}.sh` (4 files)<br>`workflows/03c-rna_celltype-train-bert-{small,medium,large}.sh` (3 files) | Fine-tune rna GPT-2 / BERT on the Geneformer cell-type set. | 2026-03-13 |
| [`workflows/debug_protein_bert.sh`](../workflows/debug_protein_bert.sh) | Troubleshooting checks for protein BERT training. | 2026-01-23 |

<a id="bert"></a>

## BERT launchers shared across modalities

| Script | What it does | Added |
|---|---|---|
| [`workflows/bert-grid.sbatch`](../workflows/bert-grid.sbatch) | **The main BERT launcher.** Runs one segment of one arm for rna, protein, compounds or molnl; checks before resuming that the checkpoint belongs to the same schedule. | 2026-09-17 |
| [`workflows/submit-bert-grids.sh`](../workflows/submit-bert-grids.sh) | Submit the 30 BERT grid arms of 2026-09-17 and the 2 precision-check runs. | 2026-09-17 |
| [`verify_bert_grid_launch.py`](verify_bert_grid_launch.py) | Check those 32 runs against the order before submission. | 2026-09-17 |
| [`workflows/bert-eval-only.sbatch`](../workflows/bert-eval-only.sbatch) | Evaluate one existing checkpoint the way the grid does; no training. | 2026-11-19 |
| [`workflows/bert-precision-check.sbatch`](../workflows/bert-precision-check.sbatch) | Compare fp32 and bf16 loss on rna BERT small. | 2026-09-17 |
| [`workflows/bert-tput-arm.sbatch`](../workflows/bert-tput-arm.sbatch) | Measure the step time of one BERT execution setting. | 2026-09-17 |
| [`workflows/bert-crossdoc-probe.sbatch`](../workflows/bert-crossdoc-probe.sbatch) | Test whether attention crossing document boundaries in a packed block matters (compounds BERT small). | 2026-08-10 |
| [`bert_grid_summary.py`](bert_grid_summary.py)<br>[`plot_grid_analysis.py`](plot_grid_analysis.py)<br>[`workflows/bert-grid-analysis.sbatch`](../workflows/bert-grid-analysis.sbatch) | Reduce the BERT grid to one row per run, then draw best value and best rate against size. | 2026-09-28 |
| [`plot_grid_lr_boundary_fits.py`](plot_grid_lr_boundary_fits.py)<br>[`workflows/grid-lr-boundary-fits.sbatch`](../workflows/grid-lr-boundary-fits.sbatch) | Draw the learning rate at which training collapses against model size, fitted with and without xl. | 2026-11-29 |
| [`early_stopping_probe.py`](early_stopping_probe.py)<br>[`workflows/early-stopping-probe.sbatch`](../workflows/early-stopping-probe.sbatch) | Check that early stopping fires where its rule says, for GPT-2 and BERT. | 2026-11-16 |
| [`extension_scheduler_rewrite.py`](extension_scheduler_rewrite.py) | Rewrite a checkpoint's `scheduler.pt` to the schedule an extension will run. | 2026-11-19 |
| [`probe_extend_resume_scheduler.py`](probe_extend_resume_scheduler.py)<br>[`workflows/probe-extend-resume-scheduler.sbatch`](../workflows/probe-extend-resume-scheduler.sbatch) | Measure what resuming a BERT extension actually restores. | 2026-11-18 |
| [`verify_resume_optimizer_state.py`](verify_resume_optimizer_state.py)<br>[`workflows/molnl-verify-resume-moments.sbatch`](../workflows/molnl-verify-resume-moments.sbatch) | Check whether a resumed run restored the optimizer's moments or started from zero. | 2026-11-19 |

<a id="compounds"></a>

## compounds

| Script | What it does | Added |
|---|---|---|
| `workflows/compounds-ladder-{bert,gpt2}.sbatch` (2 files) | Train one size of the compounds size series at global batch 2,560. | 2026-10-30 |
| [`workflows/compounds-gpt2-grid.sbatch`](../workflows/compounds-gpt2-grid.sbatch) | **Current GPT-2 launcher.** One arm, every value taken from its config. | 2026-10-01 |
| [`workflows/compounds-lr-sweep.sbatch`](../workflows/compounds-lr-sweep.sbatch) | Earlier GPT-2 learning-rate sweep; passes the rate on the command line, so the config does not record it. | 2026-09-06 |
| [`workflows/compounds-seed-variance.sbatch`](../workflows/compounds-seed-variance.sbatch) | Repeat one GPT-2 size with only the seed changed. | 2026-09-04 |
| [`workflows/submit-compounds-bert-grid.sh`](../workflows/submit-compounds-bert-grid.sh) | Submit the 13 BERT runs of 2026-09-30 (size grid and seed replicates). | 2026-09-30 |
| [`workflows/submit-compounds-gpt2-seedvar.sh`](../workflows/submit-compounds-gpt2-seedvar.sh) | Submit three GPT-2 large runs that differ only in the seed. | 2026-11-20 |
| [`compounds_seedvar_spread.py`](compounds_seedvar_spread.py)<br>[`workflows/compounds-seedvar-spread.sbatch`](../workflows/compounds-seedvar-spread.sbatch) | Spread of the end-of-run rise across those three runs. | 2026-11-20 |
| [`workflows/compounds-seed-ext45k.sbatch`](../workflows/compounds-seed-ext45k.sbatch) | Set up the 45,000-step output directories from the 30,000-step ones. (Seeds directories; not a random seed.) | 2026-10-28 |
| [`compounds_trainval_curve_tsv.py`](compounds_trainval_curve_tsv.py)<br>[`workflows/compounds-trainval-curve.sbatch`](../workflows/compounds-trainval-curve.sbatch) | One train/validation curve table for BERT, steps 1 to 45,000, over the three stages. | 2026-11-02 |
| [`compounds_batch_sweep_arms.py`](compounds_batch_sweep_arms.py)<br>[`workflows/compounds-batch-sweep-arms.sbatch`](../workflows/compounds-batch-sweep-arms.sbatch) | Batch-size grid: derive the arms and check the order's own tables. | 2026-11-19 |
| [`compounds_batch_sweep_added_arms.py`](compounds_batch_sweep_added_arms.py)<br>[`workflows/compounds-batch-sweep-added-arms.sbatch`](../workflows/compounds-batch-sweep-added-arms.sbatch) | Batch-size grid: derive the arms added by the 2026-11-27b order. | 2026-11-27 |
| [`compounds_batch_sweep_configs.py`](compounds_batch_sweep_configs.py) | Batch-size grid: write the configs from the derived arms. | 2026-11-19 |
| [`workflows/compounds-stage2-preflight.sbatch`](../workflows/compounds-stage2-preflight.sbatch) | Batch-size grid: tests, linter and a dry run before a stage is submitted. | 2026-12-01 |
| [`workflows/submit-compounds-batch-sweep.sh`](../workflows/submit-compounds-batch-sweep.sh) | Batch-size grid: submit the arms from the inventory. | 2026-11-19 |
| [`compounds_daily_snapshot.py`](compounds_daily_snapshot.py)<br>[`workflows/compounds-bsweep-daily-check.sbatch`](../workflows/compounds-bsweep-daily-check.sbatch) | Batch-size grid: the unattended daily check; reports only, never acts. | 2026-12-08 |
| [`compounds_batch_sweep_progress.py`](compounds_batch_sweep_progress.py)<br>[`workflows/compounds-batch-sweep-progress.sbatch`](../workflows/compounds-batch-sweep-progress.sbatch) | Batch-size grid: how far each arm has got. | 2026-11-20 |
| [`compounds_batch_sweep_manifests.py`](compounds_batch_sweep_manifests.py)<br>[`workflows/compounds-batch-sweep-manifests.sbatch`](../workflows/compounds-batch-sweep-manifests.sbatch) | Batch-size grid: compare each run's `run_manifest.json` with the plan. | 2026-11-20 |
| [`compounds_batch_sweep_curves.py`](compounds_batch_sweep_curves.py)<br>[`workflows/compounds-batch-sweep-curves.sbatch`](../workflows/compounds-batch-sweep-curves.sbatch) | Batch-size grid: the loss-curve table and the per-arm summary. | 2026-11-20 |
| [`compounds_batch_sweep_cells.py`](compounds_batch_sweep_cells.py)<br>[`workflows/compounds-batch-sweep-cells.sbatch`](../workflows/compounds-batch-sweep-cells.sbatch) | Batch-size grid: the per-cell table, including where the best rate sat in its range. | 2026-11-27 |
| [`compounds_batch_sweep_spread.py`](compounds_batch_sweep_spread.py) | Batch-size grid: how far apart the batch sizes are at equal fractions of the budget. | 2026-11-24 |
| [`compounds_reval_points.py`](compounds_reval_points.py)<br>[`workflows/compounds-reval-points.sbatch`](../workflows/compounds-reval-points.sbatch) | Choose the checkpoints the batch-2,560 arms are re-measured at, and collect the results. | 2026-11-19 |
| [`workflows/submit-compounds-reval.sh`](../workflows/submit-compounds-reval.sh) | Submit that re-measurement, one job per point. | 2026-11-19 |
| [`compounds_ladder_table.py`](compounds_ladder_table.py)<br>[`workflows/compounds-ladder-table.sbatch`](../workflows/compounds-ladder-table.sbatch) | The size-series table, read from the run directories. | 2026-10-28 |
| [`build_loss_curve_tsv.py`](build_loss_curve_tsv.py)<br>[`workflows/compounds-loss-curves.sbatch`](../workflows/compounds-loss-curves.sbatch) | Train and validation loss, one row per evaluation point. | 2026-10-16 |
| [`build_compounds_curve_tsv.py`](build_compounds_curve_tsv.py)<br>[`workflows/compounds-curve-tsv.sbatch`](../workflows/compounds-curve-tsv.sbatch) | Every compounds loss curve, BERT and GPT-2, in one table. | 2026-09-25 |
| [`collect_compounds_gpt2_runs.py`](collect_compounds_gpt2_runs.py)<br>[`workflows/collect-compounds-gpt2-runs.sbatch`](../workflows/collect-compounds-gpt2-runs.sbatch) | List every GPT-2 run and its evaluation points, from the logs. | 2026-09-24 |
| [`compounds_downstream_eval.py`](compounds_downstream_eval.py)<br>[`workflows/compounds-downstream-eval.sbatch`](../workflows/compounds-downstream-eval.sbatch) | Downstream evaluation: probes on frozen representations. | 2026-10-16 |
| [`compounds_downstream_table.py`](compounds_downstream_table.py)<br>[`workflows/compounds-downstream-table.sbatch`](../workflows/compounds-downstream-table.sbatch) | Collect those results into one table. | 2026-10-28 |
| [`fetch_tdc_eval_sets.py`](fetch_tdc_eval_sets.py)<br>[`workflows/fetch-tdc-eval-sets.sbatch`](../workflows/fetch-tdc-eval-sets.sbatch) | Fetch the TDC sets the downstream evaluation reads. | 2026-10-06 |
| [`workflows/tdc-env.sbatch`](../workflows/tdc-env.sbatch) | Build the separate environment TDC needs. | 2026-10-06 |
| [`measure_eval_train_overlap.py`](measure_eval_train_overlap.py)<br>[`measure_pack_adjacency_similarity.py`](measure_pack_adjacency_similarity.py)<br>[`workflows/compounds-corpus-audit.sbatch`](../workflows/compounds-corpus-audit.sbatch) | Two corpus audits: overlap of evaluation sets with the corpus, and similarity of molecules sharing a block. | 2026-08-31 |
| [`map_corpus_source_ranges.py`](map_corpus_source_ranges.py)<br>[`workflows/compounds-corpus-structure.sbatch`](../workflows/compounds-corpus-structure.sbatch) | Which source each region of the corpus came from; the job also fits the n-gram baselines. | 2026-09-04 |
| [`measure_clm_ngram_baselines.py`](measure_clm_ngram_baselines.py)<br>[`workflows/compounds-clm-baselines.sbatch`](../workflows/compounds-clm-baselines.sbatch) | Uniform, unigram and bigram losses: what a model-free predictor scores. | 2026-09-04 |
| [`workflows/bert-endpoint-rescore.sbatch`](../workflows/bert-endpoint-rescore.sbatch) | Rescore finished BERT runs on a random evaluation slice instead of the first rows (uses `eval_mlm_checkpoint.py`). | 2026-08-21 |
| [`workflows/compounds-bert-microbatch-trial.sbatch`](../workflows/compounds-bert-microbatch-trial.sbatch) | Find the largest per-GPU batch that fits, and its step time. | 2026-09-15 |
| [`workflows/compounds-bert-pilot.sbatch`](../workflows/compounds-bert-pilot.sbatch) | Early pilot: was the 2.16 loss plateau about step count or learning rate? | 2026-10-30 |
| [`workflows/compounds-probe-gpt2-small.sbatch`](../workflows/compounds-probe-gpt2-small.sbatch) | Early 60-iteration check of GPT-2 small on the packed data. | 2026-08-20 |
| [`count_packed_molecules.py`](count_packed_molecules.py)<br>[`workflows/count-packed-molecules.sbatch`](../workflows/count-packed-molecules.sbatch) | Count the molecules in a packed corpus, per split. | 2026-10-06 |
| [`count_scaffolds.py`](count_scaffolds.py)<br>[`workflows/count-scaffolds.sbatch`](../workflows/count-scaffolds.sbatch) | Count distinct Bemis-Murcko scaffolds. | 2026-10-05 |
| [`compare_shards.py`](compare_shards.py) | Check whether two packed shards are identical, token for token. | 2026-10-06 |
| [`compounds_length_dist.py`](compounds_length_dist.py) † | Distribution of molecule lengths without padding. | 2026-07-30 |
| [`organix13_length_survey.py`](organix13_length_survey.py) † | Token lengths in OrganiX13 before truncation, and what lies beyond 128 and 256. | 2026-07-30 |
| `verify_compounds_report_2026_12_{08,09}.py` (2 files) | Re-derive every figure quoted in that day's progress report. | 2026-12-08 |

<a id="genome"></a>

## genome_sequence

| Script | What it does | Added |
|---|---|---|
| [`workflows/genome-gpt2-train.sbatch`](../workflows/genome-gpt2-train.sbatch) | **Current GPT-2 launcher** (9 epochs), one species subset per job; `RUN_TAG` keeps series apart. | 2026-10-01 |
| [`workflows/genome-bert-train.sbatch`](../workflows/genome-bert-train.sbatch) | **Current BERT launcher**, one species subset per job. | 2026-08-24 |
| [`workflows/submit-genome-bert-production.sh`](../workflows/submit-genome-bert-production.sh) | Submit the BERT production runs, one job per subset. | 2026-08-24 |
| [`workflows/genome-train.sbatch`](../workflows/genome-train.sbatch) | Earlier launcher (3-epoch series); has no run tag, so a second series would write over the first. | 2026-08-12 |
| [`workflows/submit-genome-production.sh`](../workflows/submit-genome-production.sh) | Submit `genome-train.sbatch` for every subset, as independent jobs. | 2026-08-12 |
| [`workflows/submit-genome-chain.sh`](../workflows/submit-genome-chain.sh) | Submit `genome-train.sbatch` for one subset as a chain of jobs. | 2026-08-12 |
| [`verify_genome_training_source.py`](verify_genome_training_source.py)<br>[`workflows/genome-1024-verify.sbatch`](../workflows/genome-1024-verify.sbatch) | Check that a run reads the intended rebuilt data; the job applies it to the 1,024-token build. | 2026-08-05 |
| [`workflows/genome-schedule-check.sbatch`](../workflows/genome-schedule-check.sbatch) | Print the schedule a config resolves to, without training. | 2026-10-15 |
| [`workflows/genome-lr-sweep.sbatch`](../workflows/genome-lr-sweep.sbatch) | GPT-2 learning-rate pre-check over 8,000 steps. | 2026-08-12 |
| [`workflows/genome-stability-sweep.sbatch`](../workflows/genome-stability-sweep.sbatch) | Full-length GPT-2 sweep of rate and decay length, after all 21 runs diverged late. | 2026-08-13 |
| [`workflows/genome-stability-round2.sbatch`](../workflows/genome-stability-round2.sbatch) | Second round of that sweep. | 2026-10-30 |
| [`workflows/genome-bert-lr-probe.sbatch`](../workflows/genome-bert-lr-probe.sbatch) | BERT learning-rate probe. | 2026-10-30 |
| [`workflows/genome-e2e-resume.sbatch`](../workflows/genome-e2e-resume.sbatch) | Check that a resumed run continues rather than restarts. | 2026-10-30 |
| [`workflows/genome-bert-compile-isolate.sbatch`](../workflows/genome-bert-compile-isolate.sbatch) | Isolate the cause of a BERT compile failure. | 2026-10-30 |
| [`workflows/genome-io-diagnose.sbatch`](../workflows/genome-io-diagnose.sbatch) | Diagnose whether file-read latency bounds the GPT-2 step time. | 2026-10-30 |
| [`workflows/genome-staged-probe.sbatch`](../workflows/genome-staged-probe.sbatch) | Time the same work with the data copied to node-local NVMe. | 2026-08-12 |
| [`workflows/genome-bert-throughput.sbatch`](../workflows/genome-bert-throughput.sbatch) | Compare BERT micro-batch shapes. | 2026-10-30 |
| [`workflows/genome-reprobe-2560.sbatch`](../workflows/genome-reprobe-2560.sbatch) | Re-measure step time at global batch 2,560. | 2026-10-30 |
| [`workflows/genome-reprobe-single.sbatch`](../workflows/genome-reprobe-single.sbatch) | The same for GPT-2, one micro-batch per job. | 2026-10-30 |
| [`workflows/genome-reprobe-bert-single.sbatch`](../workflows/genome-reprobe-bert-single.sbatch) | The same for BERT, one micro-batch per job. | 2026-10-30 |
| [`verify_bert_from_gpt2.py`](verify_bert_from_gpt2.py)<br>[`workflows/genome-verify-derived.sbatch`](../workflows/genome-verify-derived.sbatch) | Check the derived BERT dataset against its GPT-2 source. | 2026-09-04 |
| [`audit_genome_heldout.py`](audit_genome_heldout.py)<br>[`workflows/genome-heldout-audit.sbatch`](../workflows/genome-heldout-audit.sbatch) | Confirm the held-out human chromosomes are not in the training data. | 2026-09-04 |
| [`analyze_genome_window_loss.py`](analyze_genome_window_loss.py)<br>[`workflows/genome-window-loss-scan.sbatch`](../workflows/genome-window-loss-scan.sbatch) | Account for the bases each window length drops. | 2026-09-01 |
| [`genome_window_loss.py`](genome_window_loss.py)<br>[`genome_degenerate_baselines.py`](genome_degenerate_baselines.py)<br>[`workflows/genome-parallel-analyses.sbatch`](../workflows/genome-parallel-analyses.sbatch) | Per subset: bases lost to windowing, and the loss of a predictor that ignores its input. | 2026-09-08 |
| [`workflows/genome-baseline-tally.sbatch`](../workflows/genome-baseline-tally.sbatch) | The same baseline for one build (uses `genome_degenerate_baselines.py`). | 2026-09-25 |
| [`score_genome_bert_final.py`](score_genome_bert_final.py)<br>[`workflows/genome-final-scoring.sbatch`](../workflows/genome-final-scoring.sbatch) | Final pretraining score of finished BERT runs. | 2026-09-08 |
| [`score_genome_gpt2_final.py`](score_genome_gpt2_final.py)<br>[`workflows/genome-gpt2-final-scoring.sbatch`](../workflows/genome-gpt2-final-scoring.sbatch) | Final pretraining score of finished GPT-2 runs. | 2026-09-16 |
| [`aggregate_genome_bert_runs.py`](aggregate_genome_bert_runs.py) | Aggregate the BERT production runs into CSVs. | 2026-08-26 |
| [`genome_results_table.py`](genome_results_table.py) | The 21-run results table, with the covariates to read beside it. | 2026-09-08 |
| [`genome_parameter_counts.py`](genome_parameter_counts.py)<br>[`workflows/genome-parameter-counts.sbatch`](../workflows/genome-parameter-counts.sbatch) | Parameter counts with the embeddings separated. | 2026-10-22 |
| [`genome_loss_curves.py`](genome_loss_curves.py)<br>[`plot_genome_loss_curves.py`](plot_genome_loss_curves.py)<br>[`workflows/genome-loss-curves.sbatch`](../workflows/genome-loss-curves.sbatch) | Build the loss-curve table, then draw a figure per series. | 2026-09-25 |
| [`plot_genome_schedule_measurement.py`](plot_genome_schedule_measurement.py)<br>[`workflows/genome-schedule-figures.sbatch`](../workflows/genome-schedule-figures.sbatch) | Figures of the schedule measurement. | 2026-10-19 |
| [`figs/plot_genome_b21_curves.py`](figs/plot_genome_b21_curves.py)<br>[`figs/plot_genome_schedule_comparison.py`](figs/plot_genome_schedule_comparison.py)<br>[`workflows/genome-regen-figs.sbatch`](../workflows/genome-regen-figs.sbatch) | Redraw the older GPT-2 figures from the Slurm logs. | 2026-08-21 |
| [`analyze_subset_composition.py`](analyze_subset_composition.py) | Species composition of the 21 subsets. | 2026-06-16 |

<a id="clinvar"></a>

## genome: ClinVar evaluation

| Script | What it does | Added |
|---|---|---|
| [`workflows/genome-clinvar-prep.sbatch`](../workflows/genome-clinvar-prep.sbatch) | Build the ClinVar table the evaluator reads. | 2026-10-30 |
| [`rebuild_clinvar_windows.py`](rebuild_clinvar_windows.py) | Cut the ClinVar windows at the length the models were trained on. | 2026-09-09 |
| [`filter_clinvar_by_review_status.py`](filter_clinvar_by_review_status.py) | Filter the ClinVar table by review status. | 2026-07-30 |
| [`clinvar_label_check.py`](clinvar_label_check.py) | Check the labels against each variant's consequence annotation. | 2026-09-09 |
| [`clinvar_heldout_counts.py`](clinvar_heldout_counts.py)<br>[`workflows/genome-clinvar-heldout-counts.sbatch`](../workflows/genome-clinvar-heldout-counts.sbatch) | Count variants on the held-out chromosomes. | 2026-09-08 |
| [`workflows/genome-clinvar-zeroshot.sbatch`](../workflows/genome-clinvar-zeroshot.sbatch) | Zero-shot scoring of a campaign, one adopted checkpoint per subset. | 2026-09-08 |
| [`clinvar_zeroshot_bert_rescore.py`](clinvar_zeroshot_bert_rescore.py)<br>[`workflows/genome-zeroshot-bert-rescore.sbatch`](../workflows/genome-zeroshot-bert-rescore.sbatch) | BERT zero-shot with the input form and scored positions set explicitly. | 2026-10-23 |
| [`workflows/genome-zeroshot-bert-rescore-all.sbatch`](../workflows/genome-zeroshot-bert-rescore-all.sbatch) | The same over all runs of a campaign, in one job. | 2026-10-23 |
| [`workflows/genome-zeroshot-window-array.sbatch`](../workflows/genome-zeroshot-window-array.sbatch) | The same over the whole window, one subset per array task. | 2026-10-28 |
| [`check_clinvar_scored_position.py`](check_clinvar_scored_position.py)<br>[`workflows/genome-check-scored-position.sbatch`](../workflows/genome-check-scored-position.sbatch) | Check which base the single-position score reads. | 2026-10-23 |
| [`clinvar_zeroshot_wrapper_check.py`](clinvar_zeroshot_wrapper_check.py)<br>[`workflows/genome-zeroshot-wrapper-check.sbatch`](../workflows/genome-zeroshot-wrapper-check.sbatch) | Does the BERT score change when the window is wrapped as in training? | 2026-10-23 |
| [`clinvar_zeroshot_by_chromosome.py`](clinvar_zeroshot_by_chromosome.py)<br>[`workflows/genome-zeroshot-by-chromosome.sbatch`](../workflows/genome-zeroshot-by-chromosome.sbatch) | Zero-shot AUROC per chromosome. | 2026-10-23 |
| [`clinvar_zeroshot_window_table.py`](clinvar_zeroshot_window_table.py)<br>[`workflows/genome-zeroshot-window-table.sbatch`](../workflows/genome-zeroshot-window-table.sbatch) | The reported zero-shot table: per chromosome and a count-weighted mean. | 2026-10-28 |
| [`clinvar_zeroshot_range_table.py`](clinvar_zeroshot_range_table.py)<br>[`clinvar_range_interval_table.py`](clinvar_range_interval_table.py)<br>[`compare_zeroshot_passes.py`](compare_zeroshot_passes.py)<br>[`check_per_variant_outputs.py`](check_per_variant_outputs.py)<br>[`workflows/genome-zeroshot-ranges-analysis.sbatch`](../workflows/genome-zeroshot-ranges-analysis.sbatch) | Analyses by summing range: AUROC per range, intervals against controls, agreement between passes, presence of per-variant values. | 2026-11-02 |
| [`clinvar_zeroshot_baselines.py`](clinvar_zeroshot_baselines.py) | Model-free baselines for the zero-shot score. | 2026-09-09 |
| [`clinvar_linear_probe.py`](clinvar_linear_probe.py)<br>[`workflows/genome-clinvar-linear-probe.sbatch`](../workflows/genome-clinvar-linear-probe.sbatch) | Linear probe on frozen representations, beside a model-free control. | 2026-09-09 |
| [`check_probe_split.py`](check_probe_split.py)<br>[`workflows/genome-check-probe-split.sbatch`](../workflows/genome-check-probe-split.sbatch) | Read the probe's folds back from its own output. | 2026-10-27 |
| [`clinvar_probe_fold_table.py`](clinvar_probe_fold_table.py)<br>[`workflows/genome-probe-fold-table.sbatch`](../workflows/genome-probe-fold-table.sbatch) | The probe's per-chromosome AUROCs in one table. | 2026-10-30 |
| [`clinvar_final_analysis.py`](clinvar_final_analysis.py)<br>[`workflows/genome-clinvar-fold-analysis.sbatch`](../workflows/genome-clinvar-fold-analysis.sbatch) | Per-fold AUROC with paired differences against a baseline. | 2026-09-09 |
| [`workflows/genome-clinvar-ep9-analysis.sbatch`](../workflows/genome-clinvar-ep9-analysis.sbatch) | The same analysis for the 9-epoch series, with its comparisons. | 2026-10-15 |
| [`clinvar_arch_pairs.py`](clinvar_arch_pairs.py)<br>[`clinvar_results_table.py`](clinvar_results_table.py)<br>[`workflows/genome-clinvar-results.sbatch`](../workflows/genome-clinvar-results.sbatch) | The results table, and paired differences between scoring methods. | 2026-09-30 |
| [`workflows/genome-clinvar-results-v2.sbatch`](../workflows/genome-clinvar-results-v2.sbatch) | The results table only, with both GPT-2 epoch series in it. | 2026-10-22 |
| [`clinvar_arch_pair_values.py`](clinvar_arch_pair_values.py)<br>[`workflows/genome-arch-pair-values.sbatch`](../workflows/genome-arch-pair-values.sbatch) | The AUROCs behind those paired differences, one row per subset. | 2026-10-23 |
| [`clinvar_window_arch_compare.py`](clinvar_window_arch_compare.py)<br>[`workflows/genome-window-arch-compare.sbatch`](../workflows/genome-window-arch-compare.sbatch) | The GPT-2 / BERT comparison at the same scored positions. | 2026-10-28 |
| [`clinvar_group_correlations.py`](clinvar_group_correlations.py)<br>[`workflows/genome-group-correlations.sbatch`](../workflows/genome-group-correlations.sbatch) | Correlations between a subset's shape and its AUROC, within groups. | 2026-10-01 |
| [`run_clinvar_eval_subsets.py`](run_clinvar_eval_subsets.py)<br>[`workflows/eval-clinvar-subset-ckpts.sh`](../workflows/eval-clinvar-subset-ckpts.sh) | Earlier zero-shot sweep over the subset checkpoints. | 2026-06-16 |
| `finetune_clinvar_{bert,gpt2}.py` (2 files) | Fine-tune one checkpoint as a ClinVar classifier. | 2026-06-25 |
| `run_clinvar_finetune_{bert,gpt2}_subsets.py` (2 files)<br>`workflows/eval-clinvar-finetune-{bert,gpt2}.sh` (2 files) | Run that fine-tuning over every subset checkpoint. | 2026-06-25 |
| [`clinvar_aggregate.py`](clinvar_aggregate.py) | Aggregate per-variant predictions across a campaign. | 2026-09-09 |

<a id="molnl"></a>

## molecule_nat_lang (molnl)

| Script | What it does | Added |
|---|---|---|
| [`workflows/molnl-bert-ladder.sbatch`](../workflows/molnl-bert-ladder.sbatch) | BERT launcher for the size series, the learning-rate grid and the extensions. The batch-size grid uses `bert-grid.sbatch` instead. | 2026-09-07 |
| [`workflows/molnl-gpt2-grid.sbatch`](../workflows/molnl-gpt2-grid.sbatch) | GPT-2 learning-rate grid; the schedule lives in the config. | 2026-09-25 |
| [`workflows/molnl-gpt2-ladder.sbatch`](../workflows/molnl-gpt2-ladder.sbatch) | GPT-2 size series; passes the schedule on the command line, so the config does not record it. | 2026-09-07 |
| [`workflows/molnl-gpt2-extend.sbatch`](../workflows/molnl-gpt2-extend.sbatch) | Continue a finished GPT-2 run past its schedule. | 2026-11-16 |
| [`workflows/molnl-extend-prepare.sbatch`](../workflows/molnl-extend-prepare.sbatch) | Prepare the seven extension runs of 2026-11-16: copy each final checkpoint into its own directory. | 2026-11-16 |
| [`molnl_extend_status.py`](molnl_extend_status.py)<br>[`molnl_extended_curves_tsv.py`](molnl_extended_curves_tsv.py)<br>[`workflows/molnl-extend-report.sbatch`](../workflows/molnl-extend-report.sbatch) | Where each extension stopped and why, and one curve file for all seven. | 2026-11-17 |
| [`molnl_batch_sweep_arms.py`](molnl_batch_sweep_arms.py)<br>[`workflows/molnl-batch-sweep-arms.sbatch`](../workflows/molnl-batch-sweep-arms.sbatch) | Batch-size grid: derive the arms and check the order's tables. | 2026-11-20 |
| [`molnl_batch_sweep_configs.py`](molnl_batch_sweep_configs.py) | Batch-size grid: write the configs. | 2026-11-20 |
| [`molnl_batch_shape_timing.py`](molnl_batch_shape_timing.py)<br>[`workflows/molnl-batch-sweep-shape.sbatch`](../workflows/molnl-batch-sweep-shape.sbatch) | Batch-size grid: time each candidate number of blocks per GPU. | 2026-11-20 |
| [`molnl_batch_shape_choice.py`](molnl_batch_shape_choice.py) | Batch-size grid: choose the number of blocks per GPU from those timings. | 2026-11-20 |
| [`workflows/submit-molnl-batch-sweep.sh`](../workflows/submit-molnl-batch-sweep.sh) | Batch-size grid: submit the arms from the inventory. | 2026-11-20 |
| [`workflows/molnl-batch-sweep-gpt2.sbatch`](../workflows/molnl-batch-sweep-gpt2.sbatch) | Batch-size grid: run one GPT-2 arm. | 2026-11-20 |
| [`workflows/molnl-bsweep-daily-check.sbatch`](../workflows/molnl-bsweep-daily-check.sbatch) | Batch-size grid: the unattended daily check. | 2026-11-20 |
| [`molnl_batch_sweep_curves.py`](molnl_batch_sweep_curves.py)<br>[`molnl_batch_sweep_manifests.py`](molnl_batch_sweep_manifests.py)<br>[`workflows/molnl-bsweep-report.sbatch`](../workflows/molnl-bsweep-report.sbatch) | Batch-size grid: curves, per-arm summary, and manifests compared with the plan. | 2026-11-20 |
| [`molnl_batch_sweep_shapes_table.py`](molnl_batch_sweep_shapes_table.py) | Batch-size grid: the table of batch shapes the order asks for. | 2026-11-20 |
| [`molnl_grid_winners.py`](molnl_grid_winners.py) | Batch-size grid: which learning-rate multiplier won each cell. | 2026-11-26 |
| [`molnl_grid_reading.py`](molnl_grid_reading.py) | Batch-size grid: which arms diverged and which batch won, for use in prose. | 2026-11-27 |
| [`molnl_grid_data_order.py`](molnl_grid_data_order.py)<br>[`workflows/molnl-grid-data-order.sbatch`](../workflows/molnl-grid-data-order.sbatch) | Batch-size grid: the three tables of the 2026-11-26 data order. | 2026-11-26 |
| [`workflows/molnl-bert-batch-shape.sbatch`](../workflows/molnl-bert-batch-shape.sbatch) | Earlier throughput comparison of batch shapes on BERT. | 2026-09-07 |
| [`molnl_bert_grid_summary.py`](molnl_bert_grid_summary.py) | Where each BERT grid run got to, from its own state. | 2026-09-28 |
| [`molnl_bert_grid_curves.py`](molnl_bert_grid_curves.py)<br>[`molnl_gpt2_ladder_curves.py`](molnl_gpt2_ladder_curves.py)<br>[`workflows/molnl-grid-curves.sbatch`](../workflows/molnl-grid-curves.sbatch) | Curves of the BERT learning-rate grid and the GPT-2 size series. | 2026-09-24 |
| [`molnl_gpt2_grid_window.py`](molnl_gpt2_grid_window.py) | Compare the GPT-2 learning-rate grid over a window of steps. | 2026-09-25 |
| [`molnl_bert_size_figure.py`](molnl_bert_size_figure.py)<br>[`molnl_scaling.py`](molnl_scaling.py)<br>[`workflows/molnl-figures.sbatch`](../workflows/molnl-figures.sbatch) | The job that draws the molnl figures and writes their tables. | 2026-09-28 |
| [`molnl_curves_by_rate.py`](molnl_curves_by_rate.py) | Curves with one panel per learning rate, sizes overlaid. | 2026-09-28 |
| [`molnl_seed_spread.py`](molnl_seed_spread.py) | Loss against size with every seed drawn. | 2026-10-01 |
| [`molnl_schedule_figure.py`](molnl_schedule_figure.py) | Where validation loss bottoms out, against schedule length. | 2026-10-23 |
| [`molnl_order1014_figures.py`](molnl_order1014_figures.py) | The two figures for the 2026-10-14 order. | 2026-10-19 |
| [`molnl_loss_figures.py`](molnl_loss_figures.py) | Shared drawing code for the loss figures (imported, not run). | 2026-09-24 |
| [`molnl_all_curves_tsv.py`](molnl_all_curves_tsv.py)<br>[`workflows/molnl-all-curves.sbatch`](../workflows/molnl-all-curves.sbatch) | Every evaluation point of every run in one table. | 2026-10-06 |
| [`molnl_loss_curves_tsv.py`](molnl_loss_curves_tsv.py)<br>[`molnl_downstream_tsv.py`](molnl_downstream_tsv.py)<br>[`molnl_model_sizes.py`](molnl_model_sizes.py)<br>[`workflows/molnl-order1112-tables.sbatch`](../workflows/molnl-order1112-tables.sbatch) | The 2026-11-12 tables: adopted runs' curves and downstream results, with parameter counts. | 2026-10-19 |
| [`molnl_summary_tsv.py`](molnl_summary_tsv.py) | One row per run, for handing over. | 2026-10-19 |
| [`molnl_run_inventory.py`](molnl_run_inventory.py) | What each run was and whether it can be resumed. | 2026-10-06 |
| [`molnl_rerun_comparison.py`](molnl_rerun_comparison.py) | Does repeating a run move its value more than changing the seed does? | 2026-10-19 |
| [`molnl_check_quoted_numbers.py`](molnl_check_quoted_numbers.py) | Check quoted numbers against the runs they came from. | 2026-09-30 |
| [`molnl_bert_adopted_checkpoint.py`](molnl_bert_adopted_checkpoint.py)<br>[`workflows/molnl-adopted-checkpoint.sbatch`](../workflows/molnl-adopted-checkpoint.sbatch) | Was the scored checkpoint the best one, or the last? | 2026-11-10 |
| [`molnl_gpt2_checkpoint_state.py`](molnl_gpt2_checkpoint_state.py)<br>[`workflows/molnl-gpt2-ckpt-state.sbatch`](../workflows/molnl-gpt2-ckpt-state.sbatch) | Read the stopping counters out of a GPT-2 checkpoint. | 2026-11-17 |
| [`molnl_unigram_floor.py`](molnl_unigram_floor.py) | The loss of a predictor that reads nothing. | 2026-09-25 |
| [`molnl_floor_provenance.py`](molnl_floor_provenance.py)<br>[`workflows/molnl-floor-provenance.sbatch`](../workflows/molnl-floor-provenance.sbatch) | What each quoted floor is and which metric it applies to. | 2026-11-26 |
| [`workflows/molnl-floor-swap-check.sbatch`](../workflows/molnl-floor-swap-check.sbatch) | What changes in the grid's verdicts when the floor moves from train to valid (uses `bert_grid_summary.py`). | 2026-11-10 |
| [`workflows/molnl-rescore-perplexity.sbatch`](../workflows/molnl-rescore-perplexity.sbatch) | Perplexity over the whole split for the adopted GPT-2 checkpoints (uses `eval_gpt2_perplexity.py`). | 2026-09-07 |
| [`molnl_compare_builds.py`](molnl_compare_builds.py) | Are two builds of the corpus the same content? | 2026-09-25 |
| [`molnl_corpus_record_types.py`](molnl_corpus_record_types.py) | Count the corpus by record type. | 2026-10-23 |
| [`molnl_split_inventory.py`](molnl_split_inventory.py)<br>[`workflows/molnl-split-inventory.sbatch`](../workflows/molnl-split-inventory.sbatch) | What each split holds and which runs have read it. | 2026-11-04 |
| [`molnl_train_valid_overlap.py`](molnl_train_valid_overlap.py) | How much of the evaluation split also appears in train. | 2026-09-25 |

<a id="molnlret"></a>

## molnl: retrieval evaluation

| Script | What it does | Added |
|---|---|---|
| [`molnl_retrieval_eval.py`](molnl_retrieval_eval.py)<br>[`workflows/molnl-retrieval.sbatch`](../workflows/molnl-retrieval.sbatch) | Retrieval between molecules and descriptions, both directions, for one model. | 2026-10-14 |
| [`molnl_retrieval_format_figure.py`](molnl_retrieval_format_figure.py) | Effect of the input form on the retrieval score. | 2026-10-27 |
| [`molnl_scoring_provenance.py`](molnl_scoring_provenance.py)<br>[`workflows/molnl-scoring-provenance.sbatch`](../workflows/molnl-scoring-provenance.sbatch) | Which tokenizers, checkpoints and pairs the scoring used. | 2026-11-09 |
| [`molnl_smolinstruct_test_pairs.py`](molnl_smolinstruct_test_pairs.py)<br>[`workflows/molnl-test-pairs.sbatch`](../workflows/molnl-test-pairs.sbatch) | Fix the molecule/description pairs of the SMolInstruct test split. | 2026-11-05 |
| [`molnl_smoltest_summary_tsv.py`](molnl_smoltest_summary_tsv.py)<br>[`workflows/molnl-smoltest-summary.sbatch`](../workflows/molnl-smoltest-summary.sbatch) | The 14 test-split measurements on one sheet. | 2026-11-09 |
| [`molnl_smoltest_train_overlap_split.py`](molnl_smoltest_train_overlap_split.py)<br>[`workflows/molnl-smoltest-train-overlap.sbatch`](../workflows/molnl-smoltest-train-overlap.sbatch) | Split those 14 by whether the molecule is in train. | 2026-11-10 |
| [`molnl_trainsplit_difference.py`](molnl_trainsplit_difference.py)<br>[`workflows/molnl-trainsplit-difference.sbatch`](../workflows/molnl-trainsplit-difference.sbatch) | The size of the gap between those two groups. | 2026-11-10 |
| [`molnl_downstream_contamination.py`](molnl_downstream_contamination.py) | Are the test molecules in the pretraining corpus? | 2026-10-14 |
| [`molnl_downstream_pair_overlap.py`](molnl_downstream_pair_overlap.py)<br>[`workflows/molnl-pair-overlap.sbatch`](../workflows/molnl-pair-overlap.sbatch) | Are the test pairs themselves in it? | 2026-10-14 |
| [`molnl_retrieval_overlap_split.py`](molnl_retrieval_overlap_split.py) | Split a finished measurement by whether the corpus holds the pair. | 2026-10-28 |
| [`molnl_mol_instructions_inventory.py`](molnl_mol_instructions_inventory.py)<br>[`workflows/molnl-mi-inventory.sbatch`](../workflows/molnl-mi-inventory.sbatch) | Count what the Mol-Instructions round left on disk; with `DELETE=1` it removes what was listed. | 2026-11-10 |
| [`molnl_chebi20_build.py`](molnl_chebi20_build.py)<br>[`molnl_chebi20_overlap.py`](molnl_chebi20_overlap.py)<br>[`workflows/molnl-chebi20-prep.sbatch`](../workflows/molnl-chebi20-prep.sbatch) | ChEBI-20: build the 33,010-pair table and measure its overlap with the corpus. | 2026-11-26 |
| [`molnl_chebi20_arms.py`](molnl_chebi20_arms.py) | ChEBI-20: the eight starting checkpoints. | 2026-11-26 |
| [`molnl_chebi20_retrieval.py`](molnl_chebi20_retrieval.py)<br>[`workflows/molnl-chebi20-retrieval.sbatch`](../workflows/molnl-chebi20-retrieval.sbatch) | ChEBI-20: fine-tune one checkpoint for text-to-molecule retrieval and score it. | 2026-11-26 |
| [`workflows/molnl-chebi20-submit.sh`](../workflows/molnl-chebi20-submit.sh) | ChEBI-20: submit the eight runs and the table job. | 2026-11-26 |
| [`molnl_chebi20_report.py`](molnl_chebi20_report.py) | ChEBI-20: collect the results into tables. | 2026-11-26 |
| [`molnl_chebi20_split_metrics.py`](molnl_chebi20_split_metrics.py) | ChEBI-20: the metrics split by overlap with pretraining. | 2026-11-26 |

<a id="protein"></a>

## protein_sequence

| Script | What it does | Added |
|---|---|---|
| [`workflows/protein-gpt2-grid.sbatch`](../workflows/protein-gpt2-grid.sbatch) | GPT-2 launcher for the batch-size grid: one segment of one arm. BERT uses `bert-grid.sbatch`. | 2026-11-23 |
| [`protein_batch_sweep_arms.py`](protein_batch_sweep_arms.py) | Batch-size grid: derive the 59 arms and check the order's tables. | 2026-11-20 |
| [`protein_batch_sweep_14arms.py`](protein_batch_sweep_14arms.py) | Batch-size grid: derive the learning-rate-1.4 arms added on 2026-12-08. | 2026-12-08 |
| [`protein_batch_sweep_nextarms.py`](protein_batch_sweep_nextarms.py) | Batch-size grid: derive the next learning-rate stage for named cells. | 2026-12-10 |
| [`protein_batch_sweep_configs.py`](protein_batch_sweep_configs.py) | Batch-size grid: write and check the configs. | 2026-11-20 |
| `workflows/protein-{bert,gpt2}-microbatch-trial.sbatch` (2 files) | Batch-size grid: measure step time to choose the per-GPU batch. | 2026-11-20 |
| [`workflows/protein-bert-config-smoke.sbatch`](../workflows/protein-bert-config-smoke.sbatch) | Batch-size grid: run a few steps of one generated config before launch. | 2026-11-23 |
| [`workflows/submit-protein-batch-sweep.sh`](../workflows/submit-protein-batch-sweep.sh) | Batch-size grid: submit the arms from the inventory. | 2026-11-23 |
| [`protein_batch_sweep_manifests.py`](protein_batch_sweep_manifests.py) | Batch-size grid: compare each manifest with the plan. | 2026-12-07 |
| [`protein_batch_sweep_curves.py`](protein_batch_sweep_curves.py) | Batch-size grid: curves and per-arm summary. | 2026-12-04 |
| [`protein_batch_sweep_spread.py`](protein_batch_sweep_spread.py) | Batch-size grid: reached loss against batch, per size. | 2026-12-07 |
| [`verify_protein_bert_grid.py`](verify_protein_bert_grid.py) | Check what the BERT base and learning-rate grid configs resolve to. | 2026-09-17 |
| [`protein_bert_grid_curves.py`](protein_bert_grid_curves.py) | Curves of the BERT 3x3 learning-rate grid. | 2026-10-30 |
| [`protein_bert_seed42_curves.py`](protein_bert_seed42_curves.py) | Curves and arm list of the seed-42 BERT runs (2026-11-20 order). | 2026-11-20 |
| [`protein_gpt2_retrain_curves.py`](protein_gpt2_retrain_curves.py) | Summary and curves of the 21 retrained GPT-2 runs. | 2026-10-30 |
| [`protein_loss_curves_tsv.py`](protein_loss_curves_tsv.py) | Every evaluation point of BERT and GPT-2 in one table. | 2026-10-06 |
| [`protein_proteingym_tables.py`](protein_proteingym_tables.py)<br>[`protein_loss_curves_trainval.py`](protein_loss_curves_trainval.py)<br>[`workflows/protein-proteingym-rebuild.sbatch`](../workflows/protein-proteingym-rebuild.sbatch) | Rebuild the ProteinGym tables and the train/validation curves of the best-rate models. | 2026-10-22 |
| [`protein_gpt2_coresidence_diag.py`](protein_gpt2_coresidence_diag.py) | Does GPT-2 use other proteins in the same block as context? | 2026-10-30 |
| [`audit_protein_corpus_provenance.py`](audit_protein_corpus_provenance.py)<br>[`workflows/protein-corpus-provenance-audit.sbatch`](../workflows/protein-corpus-provenance-audit.sbatch) | Count UniRef50 sequences stage by stage. | 2026-10-27 |
| [`workflows/protein-uniref-integrity-check.sbatch`](../workflows/protein-uniref-integrity-check.sbatch) | Is the downloaded UniRef50 file truncated? | 2026-10-27 |

<a id="pgym"></a>

## protein: ProteinGym evaluation

| Script | What it does | Added |
|---|---|---|
| [`workflows/eval-proteingym.sh`](../workflows/eval-proteingym.sh) | Zero-shot evaluation of one assay. | 2026-04-30 |
| [`workflows/eval-proteingym-sweep.sh`](../workflows/eval-proteingym-sweep.sh)<br>[`workflows/eval-gpu-proteingym-sweep.sbatch`](../workflows/eval-gpu-proteingym-sweep.sbatch) | The same over all assays, and its GPU job. | 2026-05-15 |
| [`check_proteingym_sweep_complete.py`](check_proteingym_sweep_complete.py) | Did a sweep score every assay? | 2026-11-09 |
| [`workflows/submit-protein-proteingym-rescore.sh`](../workflows/submit-protein-proteingym-rescore.sh) | Submit the rescoring of the seed-42 models, with 200 variants per assay. | 2026-11-02 |
| [`workflows/submit-protein-proteingym-rescore-bert-smed.sh`](../workflows/submit-protein-proteingym-rescore-bert-smed.sh) | The same for BERT small and medium on their adopted checkpoints. | 2026-11-10 |
| `workflows/submit-protein-proteingym-official-{fullassay,indels}.sh` (2 files) | Submit scoring of every variant for the official aggregation: 217 substitution assays, 66 indel assays. | 2026-11-18 |
| [`workflows/data/proteingym-official-setup.sh`](../workflows/data/proteingym-official-setup.sh) | Set up the official ProteinGym benchmark. | 2026-11-18 |
| [`proteingym_inventory.py`](proteingym_inventory.py) | List the target assays and check their consistency. | 2026-11-18 |
| [`proteingym_emit_official.py`](proteingym_emit_official.py)<br>[`proteingym_prepare_config.py`](proteingym_prepare_config.py)<br>[`workflows/run-proteingym-official-aggregate.sbatch`](../workflows/run-proteingym-official-aggregate.sbatch) | Convert the scores to the official format, register the models, run the official aggregation. | 2026-11-18 |
| [`workflows/eval-proteingym-official-aggregate.sh`](../workflows/eval-proteingym-official-aggregate.sh) | The official aggregation step by itself. | 2026-11-18 |

<a id="rna"></a>

## rna

| Script | What it does | Added |
|---|---|---|
| [`workflows/rna-gpt2-grid.sbatch`](../workflows/rna-gpt2-grid.sbatch) | **Current GPT-2 launcher.** One segment of one arm, every value from its config. BERT uses `bert-grid.sbatch`. | 2026-09-18 |
| `workflows/rna-{gpt2,bert}.sbatch` (2 files) | Earlier launchers for one size, with a smoke mode. | 2026-08-07 |
| [`rna_check_gpt2_grid.py`](rna_check_gpt2_grid.py)<br>[`workflows/rna-check-gpt2-grid.sbatch`](../workflows/rna-check-gpt2-grid.sbatch) | Execute every GPT-2 grid config and check seven things before submission. | 2026-09-18 |
| [`workflows/submit-rna-gpt2-grid.sh`](../workflows/submit-rna-gpt2-grid.sh) | Submit the whole GPT-2 learning-rate grid (3 epochs). | 2026-09-18 |
| [`workflows/submit-rna-gpt2-9epoch.sh`](../workflows/submit-rna-gpt2-9epoch.sh) | Submit the 17 GPT-2 runs at 9 epochs. | 2026-10-16 |
| [`workflows/submit-rna-gpt2-9epoch-continue.sh`](../workflows/submit-rna-gpt2-9epoch-continue.sh) | Submit continuation jobs for 9-epoch runs part way through. | 2026-10-22 |
| [`workflows/submit-rna-gpt2-lr1p2e3.sh`](../workflows/submit-rna-gpt2-lr1p2e3.sh) | Submit the four GPT-2 runs at learning rate 1.2e-3. | 2026-09-25 |
| [`workflows/submit-rna-gpt2-seedvar.sh`](../workflows/submit-rna-gpt2-seedvar.sh) | Submit the GPT-2 seed-variance runs. | 2026-10-02 |
| [`workflows/submit-rna-bert-grid-fill.sh`](../workflows/submit-rna-bert-grid-fill.sh) | Submit nine runs that fill gaps in the BERT grid. | 2026-09-25 |
| [`workflows/submit-rna-bert-xl.sh`](../workflows/submit-rna-bert-xl.sh) | Submit the three BERT xl runs. | 2026-09-30 |
| [`workflows/submit-rna-bert-xl-lower.sh`](../workflows/submit-rna-bert-xl-lower.sh) | Submit three BERT xl runs at lower rates, and resume the 5e-5 one. | 2026-10-16 |
| [`workflows/submit-rna-bert-continue.sh`](../workflows/submit-rna-bert-continue.sh) | Submit continuation jobs for BERT runs an outside cancellation stopped. | 2026-10-22 |
| [`prepare_rna_extension.py`](prepare_rna_extension.py)<br>[`workflows/rna-extend-prepare.sbatch`](../workflows/rna-extend-prepare.sbatch) | 2026-11-18 extension: copy each resume point into its own directory. | 2026-11-18 |
| [`workflows/submit-rna-extend-1118.sh`](../workflows/submit-rna-extend-1118.sh) | 2026-11-18 extension: submit the eight runs from 120,960 to 241,920 steps. | 2026-11-18 |
| [`rna_extension_progress.py`](rna_extension_progress.py)<br>[`workflows/rna-extension-progress.sbatch`](../workflows/rna-extension-progress.sbatch) | 2026-11-18 extension: where each run stands. | 2026-11-19 |
| [`rna_batch_sweep_premises.py`](rna_batch_sweep_premises.py)<br>[`workflows/rna-batch-sweep-premises.sbatch`](../workflows/rna-batch-sweep-premises.sbatch) | Batch-size grid: check the order's premises by measuring. | 2026-11-20 |
| [`rna_batch_sweep_arms.py`](rna_batch_sweep_arms.py)<br>[`workflows/rna-batch-sweep-arms.sbatch`](../workflows/rna-batch-sweep-arms.sbatch) | Batch-size grid: derive the arms and check the order's tables. | 2026-11-20 |
| [`workflows/submit-rna-microbatch-probe.sh`](../workflows/submit-rna-microbatch-probe.sh) | Batch-size grid: submit the timing of blocks per GPU, both frameworks. | 2026-11-20 |
| [`workflows/submit-rna-gpt2-remeasure.sh`](../workflows/submit-rna-gpt2-remeasure.sh) | Batch-size grid: repeat the GPT-2 timing in shuffled order. | 2026-11-23 |
| [`rna_microbatch_probe_table.py`](rna_microbatch_probe_table.py)<br>[`workflows/rna-microbatch-probe-table.sbatch`](../workflows/rna-microbatch-probe-table.sbatch) | Batch-size grid: choose the number of blocks per GPU from those logs. | 2026-11-20 |
| [`rna_batch_sweep_configs.py`](rna_batch_sweep_configs.py)<br>[`workflows/rna-batch-sweep-generate.sbatch`](../workflows/rna-batch-sweep-generate.sbatch) | Batch-size grid: write and check the configs, and print the launch plan. | 2026-11-20 |
| [`workflows/submit-rna-batch-sweep.sh`](../workflows/submit-rna-batch-sweep.sh) | Batch-size grid: submit the 68 arms as chains. | 2026-11-20 |
| [`workflows/rna-bsweep-daily-check.sbatch`](../workflows/rna-bsweep-daily-check.sbatch) | The unattended daily check for rna; reports only. | 2026-11-23 |
| [`rna_batch_sweep_cells.py`](rna_batch_sweep_cells.py)<br>[`workflows/rna-batch-sweep-cells.sbatch`](../workflows/rna-batch-sweep-cells.sbatch) | Batch-size grid: the per-cell and per-arm tables for BERT. | 2026-12-14 |
| [`rna_gpt2_grid_consumption.py`](rna_gpt2_grid_consumption.py) | Batch-size grid: how far into its budget each GPT-2 arm can be read. | 2026-12-14 |
| [`workflows/rna-gpt2-retention-check.sbatch`](../workflows/rna-gpt2-retention-check.sbatch) | What checkpoints the GPT-2 xl arms keep once periodic saving is on. | 2026-12-09 |
| [`workflows/rna-bert-batch-shape.sbatch`](../workflows/rna-bert-batch-shape.sbatch) | Does a batch shape fit for one BERT size, and how fast is it? | 2026-09-30 |
| [`workflows/rna-gpt2-shape-probe.sbatch`](../workflows/rna-gpt2-shape-probe.sbatch) | Does one GPT-2 size fit the requested micro-batch? | 2026-09-18 |
| [`workflows/rna-gpt2-tput-arm.sbatch`](../workflows/rna-gpt2-tput-arm.sbatch) | Step time of one GPT-2 size at one micro-batch. | 2026-11-20 |
| [`verify_rna_bert_io.py`](verify_rna_bert_io.py)<br>[`workflows/verify-rna-bert-io.sbatch`](../workflows/verify-rna-bert-io.sbatch) | What the BERT run reads, and whether the GPT-2 memmap would fit it. | 2026-09-16 |
| [`rna_revalidate_gpt2.py`](rna_revalidate_gpt2.py)<br>[`workflows/rna-revalidate-gpt2.sbatch`](../workflows/rna-revalidate-gpt2.sbatch) | Re-measure finished GPT-2 checkpoints on a fixed validation set. | 2026-09-25 |
| [`workflows/submit-rna-gpt2-reval.sh`](../workflows/submit-rna-gpt2-reval.sh) | Submit that re-measurement. | 2026-10-19 |
| [`rna_loss_curves.py`](rna_loss_curves.py)<br>[`workflows/rna-loss-curves.sbatch`](../workflows/rna-loss-curves.sbatch) | GPT-2 grid loss curves, with the table behind them. | 2026-09-24 |
| [`rna_bert_loss_curves.py`](rna_bert_loss_curves.py)<br>[`workflows/rna-bert-loss-curves.sbatch`](../workflows/rna-bert-loss-curves.sbatch) | BERT grid loss curves, with the table behind them. | 2026-09-24 |
| [`rna_curve_table.py`](rna_curve_table.py)<br>[`workflows/rna-curve-table.sbatch`](../workflows/rna-curve-table.sbatch) | All loss curves in one table, one row per evaluation point. | 2026-10-23 |
| [`rna_curve_stats.py`](rna_curve_stats.py)<br>[`workflows/rna-curve-stats.sbatch`](../workflows/rna-curve-stats.sbatch) | Minimum and tail slope from that table. | 2026-09-24 |
| [`rna_curve_compare.py`](rna_curve_compare.py)<br>[`workflows/rna-curve-compare.sbatch`](../workflows/rna-curve-compare.sbatch) | Compare runs over the same steps from that table. | 2026-09-25 |
| [`rna_small_handoff.py`](rna_small_handoff.py)<br>[`workflows/rna-small-handoff.sbatch`](../workflows/rna-small-handoff.sbatch) | Build the weights-only package of the two small models (2026-12-10 order). | 2026-12-10 |
| [`rna_block_composition.py`](rna_block_composition.py)<br>[`workflows/rna-block-composition.sbatch`](../workflows/rna-block-composition.sbatch) | Cells per block, and the share of positions that are padding. | 2026-09-14 |

<a id="rnaeval"></a>

## rna: cell-type evaluation

| Script | What it does | Added |
|---|---|---|
| [`workflows/rna-celltype-probe.sbatch`](../workflows/rna-celltype-probe.sbatch) | **Main evaluation.** Linear cell-type classification on frozen embeddings (Tabula Sapiens evaluator). | 2026-09-14 |
| [`rna_make_untrained_ckpt.py`](rna_make_untrained_ckpt.py)<br>[`workflows/rna-celltype-floor.sbatch`](../workflows/rna-celltype-floor.sbatch) | The same probe on untrained models, to give the floor. | 2026-09-25 |
| [`rna_hvg_control.py`](rna_hvg_control.py)<br>[`workflows/rna-hvg-control.sbatch`](../workflows/rna-hvg-control.sbatch) | Model-free control: principal components of highly variable genes. | 2026-09-25 |
| [`rna_downstream_table.py`](rna_downstream_table.py) | Collect the probe results into one table. | 2026-10-23 |
| [`rna_celltype_cell_accounting.py`](rna_celltype_cell_accounting.py)<br>[`workflows/rna-celltype-cell-accounting.sbatch`](../workflows/rna-celltype-cell-accounting.sbatch) | Count the cells on each side of the split and those set aside. | 2026-11-13 |
| [`workflows/rna-ck-sensitivity-prepare.sbatch`](../workflows/rna-ck-sensitivity-prepare.sbatch)<br>[`workflows/submit-rna-ck-sensitivity.sh`](../workflows/submit-rna-ck-sensitivity.sh) | How much the probe depends on which checkpoint is read: prepare, then submit. | 2026-10-30 |
| [`rna_eval_env_probe.py`](rna_eval_env_probe.py)<br>[`workflows/rna-eval-env-probe.sbatch`](../workflows/rna-eval-env-probe.sbatch) | Can the evaluation packages be installed beside the training environment? Installs nothing. | 2026-09-12 |
| [`workflows/rna-eval-env.sbatch`](../workflows/rna-eval-env.sbatch) | Build the separate evaluation environment. | 2026-09-12 |
| [`rna_scib_smoke.py`](rna_scib_smoke.py)<br>[`workflows/rna-scib-smoke.sbatch`](../workflows/rna-scib-smoke.sbatch) | Check that scib-metrics runs on real data. | 2026-09-14 |
| [`rna_eval_split_candidates.py`](rna_eval_split_candidates.py)<br>[`workflows/rna-eval-split-candidates.sbatch`](../workflows/rna-eval-split-candidates.sbatch) | Search for donor-level splits that balance cells, assays and tissue regions. | 2026-09-12 |
| [`rna_truncation_and_size.py`](rna_truncation_and_size.py)<br>[`workflows/rna-truncation-and-size.sbatch`](../workflows/rna-truncation-and-size.sbatch) | Genes lost at each truncation length, and the disk space needed. | 2026-09-12 |
| [`rna_build_eval_anndata.py`](rna_build_eval_anndata.py)<br>[`workflows/rna-build-eval-anndata.sbatch`](../workflows/rna-build-eval-anndata.sbatch) | Build the evaluation AnnData and JSONL; read the premises at the top of the file first. | 2026-09-12 |
| [`workflows/rna-testis-jsonl.sbatch`](../workflows/rna-testis-jsonl.sbatch) | Rebuild the testis JSONL in the gene order used in training. | 2026-09-14 |
| [`rna_rank_basis_check.py`](rna_rank_basis_check.py)<br>[`workflows/rna-rank-basis-check.sbatch`](../workflows/rna-rank-basis-check.sbatch) | Is the gene order in evaluation the same as in training? | 2026-09-12 |
| [`rna_expression_match_prep.py`](rna_expression_match_prep.py)<br>[`workflows/rna-expression-match-prep.sbatch`](../workflows/rna-expression-match-prep.sbatch) | Corpus overlap 1: check the matching premises and a positive control. | 2026-09-12 |
| [`rna_corpus_coverage.py`](rna_corpus_coverage.py)<br>[`workflows/rna-corpus-coverage.sbatch`](../workflows/rna-corpus-coverage.sbatch) | Corpus overlap 2: how many training cells the local files hold. | 2026-09-12 |
| [`rna_fetch_missing_signatures.py`](rna_fetch_missing_signatures.py)<br>[`workflows/rna-fetch-missing.sbatch`](../workflows/rna-fetch-missing.sbatch) | Corpus overlap 3: fetch the missing cells from the census. | 2026-09-12 |
| [`rna_expression_match.py`](rna_expression_match.py)<br>[`workflows/rna-corpus-match.sbatch`](../workflows/rna-corpus-match.sbatch) | Corpus overlap 4: match evaluation cells to training cells by expression. | 2026-09-12 |
| [`rna_near_duplicate.py`](rna_near_duplicate.py)<br>[`workflows/rna-near-duplicate.sbatch`](../workflows/rna-near-duplicate.sbatch) | Corpus overlap 5: look for near duplicates by the set of detected genes. | 2026-09-12 |
| [`rna_identifier_match_deprecated.py`](rna_identifier_match_deprecated.py)<br>[`rna_identifier_match_verify_deprecated.py`](rna_identifier_match_verify_deprecated.py)<br>[`workflows/rna-identifier-match-deprecated.sbatch`](../workflows/rna-identifier-match-deprecated.sbatch)<br>[`workflows/rna-identifier-match-verify-deprecated.sbatch`](../workflows/rna-identifier-match-verify-deprecated.sbatch) | **Do not use.** Matching by cell name, which cannot detect overlap; kept to reproduce the record. | 2026-09-12 |

<a id="config"></a>

## Checks on configs, seeds and data

| Script | What it does | Added |
|---|---|---|
| [`pretrain_config_index.py`](pretrain_config_index.py)<br>[`workflows/pretrain-config-index.sbatch`](../workflows/pretrain-config-index.sbatch) | Write the index of pretraining configs: which was launched when. | 2026-12-03 |
| [`list_config_keys.py`](list_config_keys.py) | List the keys a config can set (source of `README_config_keys.md`). | 2026-12-03 |
| [`hparam_inventory.py`](hparam_inventory.py)<br>[`workflows/hparam-inventory.sbatch`](../workflows/hparam-inventory.sbatch) | The training hyperparameters of the configs, as a table. | 2026-09-28 |
| [`check_seed_declarations.py`](check_seed_declarations.py)<br>[`workflows/check-seed-declarations.sbatch`](../workflows/check-seed-declarations.sbatch) | List the seed each config resolves to; fails if one is off the rule. | 2026-09-30 |
| [`bert_seed_inventory.py`](bert_seed_inventory.py)<br>[`workflows/bert-seed-inventory.sbatch`](../workflows/bert-seed-inventory.sbatch) | Per BERT run: the seed in the config beside the seed recorded at run time. | 2026-11-10 |
| [`gpt2_seed_inventory.py`](gpt2_seed_inventory.py)<br>[`workflows/gpt2-seed-inventory.sbatch`](../workflows/gpt2-seed-inventory.sbatch) | The same for GPT-2. | 2026-11-11 |
| [`seed_inventory_runs.py`](seed_inventory_runs.py)<br>[`workflows/seed-inventory-runs.sbatch`](../workflows/seed-inventory-runs.sbatch) | The seed every recent run actually used, across frameworks. | 2026-09-30 |
| [`check_global_batch_declarations.py`](check_global_batch_declarations.py)<br>[`workflows/check-global-batch.sbatch`](../workflows/check-global-batch.sbatch) | Check that each config's declared global batch matches its factors. | 2026-09-29 |
| [`check_grid_configs.py`](check_grid_configs.py) | Check that a set of grid configs differ only where intended. | 2026-09-25 |
| [`audit_eval_save_intervals.py`](audit_eval_save_intervals.py) | The evaluation and save interval each config uses. | 2026-09-15 |
| [`verify_bert_speed_keys.py`](verify_bert_speed_keys.py)<br>[`workflows/verify-bert-speed-keys.sbatch`](../workflows/verify-bert-speed-keys.sbatch) | The execution settings each BERT config resolves to. | 2026-09-16 |
| [`verify_tput_arm_configs.py`](verify_tput_arm_configs.py)<br>[`workflows/verify-tput-arm-configs.sbatch`](../workflows/verify-tput-arm-configs.sbatch) | Check that the throughput configs differ only in four execution flags. | 2026-09-16 |
| [`audit_data_parameters.py`](audit_data_parameters.py)<br>[`workflows/audit-data-parameters.sbatch`](../workflows/audit-data-parameters.sbatch) | Splits, row length and token totals, measured from the data. | 2026-10-16 |
| [`audit_corpus_item_counts.py`](audit_corpus_item_counts.py)<br>[`workflows/audit-corpus-item-counts.sbatch`](../workflows/audit-corpus-item-counts.sbatch) | Item counts (cells, records), as opposed to training windows. | 2026-10-27 |
| [`workflows/readme-dataset-stats.sbatch`](../workflows/readme-dataset-stats.sbatch) | Reproduce the dataset statistics in the top-level README. | 2026-11-09 |
| [`verify_training_ready.py`](verify_training_ready.py) | Check that a training dataset loads and round-trips. | 2026-07-16 |
| [`fingerprint_datasets.py`](fingerprint_datasets.py)<br>[`workflows/fingerprint-datasets.sbatch`](../workflows/fingerprint-datasets.sbatch) | Fingerprint the training datasets, so later changes can be detected. | 2026-10-30 |
| [`preserve_learning_source.py`](preserve_learning_source.py)<br>[`workflows/preserve-learning-source.sbatch`](../workflows/preserve-learning-source.sbatch) | MD5 of every file under the `learning_source*` trees. | 2026-10-30 |
| [`scan_packing_boundary.py`](scan_packing_boundary.py)<br>[`workflows/scan-packing-boundary.sbatch`](../workflows/scan-packing-boundary.sbatch) | What a packed corpus holds between documents, and whether masking keys on it. | 2026-09-15 |
| [`tokenization_samples.py`](tokenization_samples.py)<br>[`workflows/tokenization-samples.sbatch`](../workflows/tokenization-samples.sbatch) | Print tokenization samples for every modality. | 2026-12-08 |
| [`check_mlm_special_tokens.py`](check_mlm_special_tokens.py)<br>[`workflows/mlm-special-tokens-check.sbatch`](../workflows/mlm-special-tokens-check.sbatch) | The special-token IDs each BERT config resolves to. | 2026-08-31 |
| [`check_mlm_mask_worker_parity.py`](check_mlm_mask_worker_parity.py)<br>[`workflows/check-mlm-mask-worker-parity.sbatch`](../workflows/check-mlm-mask-worker-parity.sbatch) | Does the number of data-loader workers change the masked positions? | 2026-09-16 |
| [`mlm_pad_exclusion_check.py`](mlm_pad_exclusion_check.py)<br>[`workflows/mlm-pad-exclusion-check.sbatch`](../workflows/mlm-pad-exclusion-check.sbatch) | Is padding excluded from masking and from the loss? | 2026-09-12 |
| [`check_tokenizer_save_race.py`](check_tokenizer_save_race.py)<br>[`workflows/check-tokenizer-save-race.sbatch`](../workflows/check-tokenizer-save-race.sbatch) | Reproduce the race when several runs save the same tokenizer. | 2026-09-17 |
| [`check_bert_grid_segments.sh`](check_bert_grid_segments.sh) | Test the resume guards of `bert-grid.sbatch` with fake checkpoints. | 2026-09-17 |
| [`verify_gpt2_pad_loss_mask.py`](verify_gpt2_pad_loss_mask.py) † | Check that the GPT-2 loss ignores padding. | 2026-07-16 |
| [`verify_weight_decay_2d_only.py`](verify_weight_decay_2d_only.py) † | Check that weight decay applies only to 2D weights. | 2026-07-16 |
| [`probe_bert_read_path.py`](probe_bert_read_path.py)<br>[`workflows/probe-bert-read-path.sbatch`](../workflows/probe-bert-read-path.sbatch) | Time reading BERT data from Arrow and from a memmap, without a GPU. | 2026-09-16 |

<a id="ckpt"></a>

## Checkpoints: which one is adopted, and rescoring

| Script | What it does | Added |
|---|---|---|
| [`adopt_best_mlm_checkpoint.py`](adopt_best_mlm_checkpoint.py) | Pick the checkpoint to adopt from a finished BERT run, by `eval_loss_mask`. | 2026-08-27 |
| [`audit_checkpoint_metric_match.py`](audit_checkpoint_metric_match.py)<br>[`workflows/audit-checkpoint-metric-match.sbatch`](../workflows/audit-checkpoint-metric-match.sbatch) | Is each BERT run's recorded best checkpoint the one its metric picks? | 2026-10-28 |
| [`audit_best_checkpoint_exists.py`](audit_best_checkpoint_exists.py) | Does each run still hold the checkpoint at its best point? | 2026-10-16 |
| [`audit_legacy_ckpt.py`](audit_legacy_ckpt.py)<br>[`workflows/audit-legacy-ckpt.sbatch`](../workflows/audit-legacy-ckpt.sbatch) | Does each GPT-2 `ckpt.pt` hold the best weights or the last ones? | 2026-09-15 |
| [`audit_downstream_uses_of_runs.py`](audit_downstream_uses_of_runs.py)<br>[`workflows/audit-downstream-uses.sbatch`](../workflows/audit-downstream-uses.sbatch) | Which downstream results used a given set of runs. | 2026-10-28 |
| [`ladder_checkpoint_crosscheck.py`](ladder_checkpoint_crosscheck.py)<br>[`workflows/ladder-checkpoint-crosscheck.sbatch`](../workflows/ladder-checkpoint-crosscheck.sbatch) | The paper's size series beside the checkpoint-selection error. | 2026-11-02 |
| [`mlm_lookup_baselines.py`](mlm_lookup_baselines.py)<br>[`workflows/mlm-baselines.sbatch`](../workflows/mlm-baselines.sbatch) | Model-free BERT baselines, for datasets given by path. | 2026-08-22 |
| [`workflows/mlm-baselines-by-config.sbatch`](../workflows/mlm-baselines-by-config.sbatch) | The same baselines, with data, tokenizer and mask rate taken from each config. | 2026-11-02 |
| [`eval_mlm_checkpoint.py`](eval_mlm_checkpoint.py)<br>[`workflows/mlm-plateau-scan.sbatch`](../workflows/mlm-plateau-scan.sbatch) | Score a saved BERT checkpoint; the job scans a run's checkpoints to find where it flattens. | 2026-08-21 |
| [`eval_mlm_checkpoint_protein.py`](eval_mlm_checkpoint_protein.py) | The same scoring with the protein tokenizer. | 2026-10-30 |
| [`eval_bert_mlm_accuracy.py`](eval_bert_mlm_accuracy.py) | Masked-token accuracy of one BERT checkpoint. | 2026-07-30 |
| [`eval_gpt2_perplexity.py`](eval_gpt2_perplexity.py)<br>[`workflows/eval-ladder-perplexity-gpt2.sbatch`](../workflows/eval-ladder-perplexity-gpt2.sbatch) | Loss and perplexity over the whole split for GPT-2 sizes. | 2026-08-17 |
| [`gpt2_hf_maxstep_to_nanogpt.py`](gpt2_hf_maxstep_to_nanogpt.py) | Build a `ckpt.pt` from a run's last HF-format checkpoint. | 2026-09-15 |
| [`workflows/data/convert-hf-gpt2-to-ckpt.py`](../workflows/data/convert-hf-gpt2-to-ckpt.py) | Convert an HF-format checkpoint to the `ckpt.pt` the evaluators read. | 2026-05-15 |

<a id="report"></a>

## Inventories, figures and report tables

| Script | What it does | Added |
|---|---|---|
| [`run_inventory_scan.py`](run_inventory_scan.py)<br>[`workflows/run-inventory-scan.sbatch`](../workflows/run-inventory-scan.sbatch) | Walk the run directories: one row per training run. | 2026-10-28 |
| [`downstream_inventory_scan.py`](downstream_inventory_scan.py)<br>[`workflows/downstream-inventory-scan.sbatch`](../workflows/downstream-inventory-scan.sbatch) | List the downstream evaluations, each tied to its pretraining run. | 2026-10-29 |
| [`build_run_inventory_page.py`](build_run_inventory_page.py)<br>[`workflows/run-inventory-page.sbatch`](../workflows/run-inventory-page.sbatch) | Build the HTML run-inventory page from those scans. | 2026-10-28 |
| [`run_report_pages.py`](run_report_pages.py)<br>[`workflows/run-report-pages.sbatch`](../workflows/run-report-pages.sbatch) | One page per run: when, on what code, over what data. | 2026-10-29 |
| [`batch_sweep_arm_outputs.py`](batch_sweep_arm_outputs.py)<br>[`workflows/batch-sweep-arm-outputs.sbatch`](../workflows/batch-sweep-arm-outputs.sbatch) | Where each batch-size-grid arm writes, and its adopted checkpoint. | 2026-12-10 |
| [`batch2560_arm_outputs.py`](batch2560_arm_outputs.py)<br>[`workflows/batch2560-arm-outputs.sbatch`](../workflows/batch2560-arm-outputs.sbatch) | The same for every arm at one global batch (2,560 by default), with its settings. | 2026-12-11 |
| [`lr_schedule_end_table.py`](lr_schedule_end_table.py)<br>[`workflows/lr-schedule-end-table.sbatch`](../workflows/lr-schedule-end-table.sbatch) | How each modality's learning rate ends. | 2026-11-02 |
| [`lr_at_stage_head_tsv.py`](lr_at_stage_head_tsv.py)<br>[`workflows/lr-at-stage-head.sbatch`](../workflows/lr-at-stage-head.sbatch) | The learning rate logged at the start of a continued stage. | 2026-11-09 |
| [`gpu_hours_by_modality.py`](gpu_hours_by_modality.py)<br>[`workflows/gpu-hours-by-modality.sbatch`](../workflows/gpu-hours-by-modality.sbatch) | Cumulative GPU-hours per modality, from Slurm. | 2026-12-15 |
| [`plot_gpu_usage_by_day.py`](plot_gpu_usage_by_day.py)<br>[`workflows/gpu-usage-figure.sbatch`](../workflows/gpu-usage-figure.sbatch) | GPU time per day and modality, as a figure. | 2026-12-13 |
| [`workflows/sample-gpu-utilization.sh`](../workflows/sample-gpu-utilization.sh) | Sample GPU utilization of running jobs from inside their allocation. | 2026-12-14 |
| [`summarize_gpu_utilization.py`](summarize_gpu_utilization.py)<br>[`workflows/gpu-utilization-summary.sbatch`](../workflows/gpu-utilization-summary.sbatch) | Reduce those samples to one row per GPU. | 2026-12-14 |
| [`plot_eval_loss_series.py`](plot_eval_loss_series.py)<br>[`workflows/plot-eval-loss-series.sbatch`](../workflows/plot-eval-loss-series.sbatch) | Plot the evaluation loss of any set of runs. | 2026-09-24 |
| [`plot_tsv_scaling.py`](plot_tsv_scaling.py)<br>[`workflows/plot-tsv-scaling.sbatch`](../workflows/plot-tsv-scaling.sbatch) | Draw loss-against-size figures from an existing curve table. | 2026-09-30 |
| [`report_tsv.py`](report_tsv.py) | Write a report TSV that follows the column convention (imported by other scripts). | 2026-11-19 |
| [`verify_report_tsv.py`](verify_report_tsv.py) | Check a report TSV against that convention. | 2026-11-17 |
| [`build_run_conditions_deck.py`](build_run_conditions_deck.py)<br>[`workflows/build-run-conditions-deck.sbatch`](../workflows/build-run-conditions-deck.sbatch) | The run-condition table as a `.pptx` and a TSV. | 2026-10-28 |
| [`arch_side_by_side_scan.py`](arch_side_by_side_scan.py)<br>[`workflows/arch-side-by-side-scan.sbatch`](../workflows/arch-side-by-side-scan.sbatch) | Find tables that put two architectures side by side. | 2026-11-02 |
| [`collect_bert_order_facts.py`](collect_bert_order_facts.py) | Collect the facts the 2026-09-17 BERT order asks to be reported. | 2026-09-17 |
| [`collect_hf_published_eval.py`](collect_hf_published_eval.py) | Collect the evaluation series of models published on Hugging Face. | 2026-10-30 |
| [`param_history_grid_rows.py`](param_history_grid_rows.py) | Rebuild the batch-size x lr grid rows of the parameter-history page from one commit's configs, read with ast. | 2026-12-18 |
| [`script_catalogue.py`](script_catalogue.py) † | Write this catalogue from `scripts/script_catalogue.tsv`, and check that no script is missing from it. | 2026-12-15 |

<a id="evald"></a>

## Downstream evaluation: fetching the data

| Script | What it does | Added |
|---|---|---|
| [`workflows/data/_eval_data_common.sh`](../workflows/data/_eval_data_common.sh) | Shared functions for the `eval-data-*.sh` scripts. | 2026-05-14 |
| [`workflows/data/eval-data-all.sh`](../workflows/data/eval-data-all.sh) | Run every downloader below in turn. | 2026-05-14 |
| `workflows/data/eval-data-{chebi20,chemllmbench,clinvar,cosmic,deeploc,gnomad,gue,moleculenet,moses,omim,proteingym,replogle-perturb-seq,tabula-sapiens,tape}.sh` (14 files) | Fetch the named benchmark. `omim` needs an API key. | 2026-05-14 |
| `workflows/data/eval-data-{chembl-heldout,molecule-nat-lang,rna-benchmark}.sh` (3 files) | Register a file you already have as the evaluation data. | 2026-05-14 |
| [`workflows/data/eval-data-protein-foldability.sh`](../workflows/data/eval-data-protein-foldability.sh) | Build a small UniRef50 reference FASTA. | 2026-05-14 |
| [`workflows/eval-moleculenet-fetch.sh`](../workflows/eval-moleculenet-fetch.sh)<br>[`workflows/eval-moleculenet-fetch.sbatch`](../workflows/eval-moleculenet-fetch.sbatch) | Fetch the MoleculeNet CSVs the evaluator reads, and its Slurm job. | 2026-08-14 |

<a id="evalr"></a>

## Downstream evaluation: running it

| Script | What it does | Added |
|---|---|---|
| `workflows/eval-{chembl-heldout,moleculenet,moses,chemllmbench}.sh` (4 files) | compounds: evaluate one model on the named benchmark. | 2026-04-30 |
| `workflows/eval-{clinvar,cosmic,gnomad,gue}.sh` (4 files) | genome: evaluate one model on the named benchmark. | 2026-04-30 |
| `workflows/eval-{deeploc,protein-foldability,tape}.sh` (3 files) | protein: evaluate one model on the named benchmark. | 2026-04-30 |
| `workflows/eval-{replogle-perturb-seq,rna-benchmark,tabula-sapiens}.sh` (3 files) | rna: evaluate one model on the named benchmark. | 2026-04-30 |
| `workflows/eval-{chebi20,molecule-nat-lang}.sh` (2 files) | molnl: evaluate one model on the named benchmark. | 2026-04-30 |
| [`workflows/eval-moleculenet-compounds-gpt2.sbatch`](../workflows/eval-moleculenet-compounds-gpt2.sbatch) | MoleculeNet for the compounds GPT-2 sizes. | 2026-08-17 |
| [`workflows/eval-external-baselines.sh`](../workflows/eval-external-baselines.sh)<br>[`workflows/eval-gpu-external-baselines.sbatch`](../workflows/eval-gpu-external-baselines.sbatch) | Evaluate published models (ChemBERTa-2, ESM-2, DNABERT-2) for comparison, and its GPU job. | 2026-05-15 |
| [`workflows/eval-gapfill.sh`](../workflows/eval-gapfill.sh)<br>[`workflows/eval-gpu-gapfill-full.sbatch`](../workflows/eval-gpu-gapfill-full.sbatch) | Run every model-and-task pair that has a checkpoint but no result yet, and its GPU job. | 2026-05-15 |
| [`workflows/eval-gapfill-finetune.sh`](../workflows/eval-gapfill-finetune.sh)<br>[`workflows/eval-gpu-gapfill-finetune.sbatch`](../workflows/eval-gpu-gapfill-finetune.sbatch) | The same for fine-tuned models. | 2026-05-15 |
| [`workflows/eval-gpu-gapfill.sbatch`](../workflows/eval-gpu-gapfill.sbatch) | A fixed list of pairs that ran out of memory on CPU. | 2026-05-14 |
| [`workflows/eval-gpu-chebi20-mol-instructions-retry.sbatch`](../workflows/eval-gpu-chebi20-mol-instructions-retry.sbatch) | Retry of three failed ChEBI-20 evaluations. | 2026-05-15 |
| [`workflows/eval-matrix-bench.sh`](../workflows/eval-matrix-bench.sh) | Run a small representative matrix to fill the documentation dashboard. | 2026-05-14 |
| [`workflows/eval-report-weekly.sh`](../workflows/eval-report-weekly.sh) | Collect all `metrics.json` files into a dated snapshot. | 2026-04-30 |
| [`workflows/eval-_smoke.sh`](../workflows/eval-_smoke.sh) | Smoke test of the evaluation framework. | 2026-04-30 |
| [`workflows/run_rna_benchmark_evaluation.sh`](../workflows/run_rna_benchmark_evaluation.sh) | Older standalone rna benchmark pipeline. | 2026-02-12 |
| [`workflows/batch_test_gpt2.sh`](../workflows/batch_test_gpt2.sh) | Test every GPT-2 checkpoint found under a directory. | 2026-01-23 |
| [`workflows/gpt2_test_checkpoint.sh`](../workflows/gpt2_test_checkpoint.sh) | Usage example for testing one GPT-2 checkpoint. | 2026-01-23 |

<a id="old"></a>

## Earlier campaigns (May to July 2026), kept for the record

| Script | What it does | Added |
|---|---|---|
| [`run_phase1_1_combine_all.py`](run_phase1_1_combine_all.py) †<br>[`run_phase1_2_training_ready.py`](run_phase1_2_training_ready.py) †<br>[`run_phase1_2_training_ready_v3.py`](run_phase1_2_training_ready_v3.py) † | compounds data builds replaced by `run_phase1_1_combine_all_v3.py` and `run_phase1_2_training_ready_v4_packed.py`. | 2026-07-16 |
| [`verify_combine_all_dedup.py`](verify_combine_all_dedup.py) | Check that combining the compounds sources removes duplicates. | 2026-07-16 |
| [`audit_configs_phase0_5.py`](audit_configs_phase0_5.py) †<br>[`apply_phase0_5_config_updates.py`](apply_phase0_5_config_updates.py) †<br>[`apply_phase1_3_config_updates.py`](apply_phase1_3_config_updates.py) † | One-off edits that wrote the production values into the configs, and the audit beside them. | 2026-07-16 |
| [`verify_genome_f2_smallsample.py`](verify_genome_f2_smallsample.py) †<br>[`verify_streaming_split_equivalence.py`](verify_streaming_split_equivalence.py) | Checks of the genome pipeline rebuild on a small sample. | 2026-07-16 |
| `analyze_valset_{characterization,histograms}.py` (2 files) † | Statistics of the train and validation sets of nine genome subsets. | 2026-07-30 |
| [`eval_val_loss_phase4_arrow.py`](eval_val_loss_phase4_arrow.py)<br>[`workflows/eval-val-loss-phase4.sh`](../workflows/eval-val-loss-phase4.sh) | Re-evaluate the subset checkpoints after the Arrow split was fixed. | 2026-07-30 |
| [`workflows/eval-subset-pretrain-9runs.sh`](../workflows/eval-subset-pretrain-9runs.sh) | Submit the pretraining of the genome subsets (the name is older than its scope). | 2026-06-08 |
| [`eval_encoder_tier_a.py`](eval_encoder_tier_a.py)<br>[`workflows/eval-small-encoder-tier-a.sh`](../workflows/eval-small-encoder-tier-a.sh) | Perplexity and accuracy of the small encoder models on the uncapped corpus. | 2026-06-08 |
| `workflows/eval-{medium,remaining}-gpt2-tier-a.sh` (2 files) † | Perplexity of GPT-2 trained with the 50k-row cap and without it. | 2026-06-09 |
| [`workflows/eval-molnatlang-sizes-tier-a.sh`](../workflows/eval-molnatlang-sizes-tier-a.sh) † | The same for molnl medium, large and xl. | 2026-07-30 |
| `workflows/eval-{genome,molnatlang,protein}-old-vs-new-uncapped.sh` (3 files) | The same for GPT-2 small of the named modality. | 2026-06-08 |
| `eval_{genome,molnatlang,protein}_tier_b.py` (3 files)<br>`workflows/eval-{genome,molnatlang,protein}-tier-b.sh` (3 files) | Where the two models differ, by token and by position. | 2026-06-08 |
| [`submit_all_mlm_acc.sh`](submit_all_mlm_acc.sh) †<br>[`run_all_mlm_acc_sequential.sh`](run_all_mlm_acc_sequential.sh) †<br>[`run_all_mlm_acc_rocm.sbatch`](run_all_mlm_acc_rocm.sbatch) † | BERT accuracy over all models: one job each, one job in sequence, and an AMD version. | 2026-07-30 |
| [`assemble_genome_seq_tba.py`](assemble_genome_seq_tba.py) †<br>[`run_genome_seq_tba_mlm_acc.sbatch`](run_genome_seq_tba_mlm_acc.sbatch) † | Fill in the missing genome metrics of the earlier paper table. | 2026-07-30 |
| [`collect_metrics_discovery.py`](collect_metrics_discovery.py) †<br>[`render_metrics_markdown.py`](render_metrics_markdown.py) †<br>[`assemble_paper_metrics.py`](assemble_paper_metrics.py) † | Collect metrics for the earlier paper tables and render them. | 2026-07-30 |
| [`autopilot/coordinator.py`](autopilot/coordinator.py) †<br>[`autopilot/kickoff.sh`](autopilot/kickoff.sh) †<br>[`autopilot/state/enable_flags.sh`](autopilot/state/enable_flags.sh) † | The unattended four-day driver of July 2026: the loop, its start script, its gates. See `scripts/autopilot/README.md`. | 2026-07-16 |
| [`autopilot/bootstrap_fastas.sh`](autopilot/bootstrap_fastas.sh) †<br>[`autopilot/sbatch/genome_g2_subset_steps1_3.sbatch`](autopilot/sbatch/genome_g2_subset_steps1_3.sbatch) †<br>[`autopilot/sbatch/genome_g2_subset_step4.sbatch`](autopilot/sbatch/genome_g2_subset_step4.sbatch) † | autopilot: genome subset data preparation. | 2026-07-16 |
| `autopilot/sbatch/{compounds,subset}_train.sbatch` (2 files) †<br>[`autopilot/sbatch/subset_smoke.sbatch`](autopilot/sbatch/subset_smoke.sbatch) † | autopilot: training jobs and their smoke test. | 2026-07-16 |
| [`autopilot/kick_lr_sweep.sh`](autopilot/kick_lr_sweep.sh) †<br>[`autopilot/sbatch/subset_lr_sweep.sbatch`](autopilot/sbatch/subset_lr_sweep.sbatch) †<br>[`autopilot/analyzers/aggregate_lr_sweep.py`](autopilot/analyzers/aggregate_lr_sweep.py) † | autopilot: small learning-rate sweep and its summary. | 2026-07-16 |
| [`autopilot/sbatch/kick_lost17_rerun.sh`](autopilot/sbatch/kick_lost17_rerun.sh) † | autopilot: relaunch the 17 subset runs whose best checkpoint was lost. | 2026-07-30 |
| `autopilot/sbatch/bert_seed10_{smoke_debug,prod_path_smoke}.sbatch` (2 files) † | autopilot: diagnosis of a subset BERT run that failed at start-up. | 2026-07-30 |
| `autopilot/analyzers/{aggregate_realized_windows,parse_train_log_for_divergence,verify_byte_parity_iter_acgt_segments,verify_subset_configs_resolved}.py` (4 files) † | autopilot: window counts, divergence detection, segment parity, config check. | 2026-07-16 |

<a id="web"></a>

## Web viewer, experiment tracking, model hub

| Script | What it does | Added |
|---|---|---|
| [`workflows/web.sh`](../workflows/web.sh) | Start the `molcrawl-web` viewer in development mode. | 2026-01-23 |
| [`workflows/start_api_server.py`](../workflows/start_api_server.py) | Start the experiment-tracking API server. | 2026-01-23 |
| `workflows/{setup,start,demo}_experiment_system.sh` (3 files) | Set up (once), start and demonstrate the experiment-tracking system. | 2026-01-23 |
| [`misc/experiment_tracker_sample.py`](../misc/experiment_tracker_sample.py) | Sample code for the tracking API; its import path (`src.`) predates the current package. | 2025-10-15 |
| `workflows/upload_to_huggingface.{py,sh}` (2 files) | Upload a model to the Hugging Face Hub. | 2026-02-05 |
| `workflows/test_huggingface_download.{py,sh}` (2 files) | Download a model from the Hub and test it. | 2026-02-10 |
