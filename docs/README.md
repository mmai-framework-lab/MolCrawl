# Documentation Index

## 01 – Getting Started

- [Reproducing a pretraining run](01-getting_started/REPRODUCING_A_RUN.md) — download → corpus build → config → launch → checkpoint, per modality
- [Environment Setup](01-getting_started/README.md)
- [Path Configuration Management](01-getting_started/README_config.md)
- [Web Interface Guide](01-getting_started/README_webinterface.md)
- [LEARNING_SOURCE_DIR Directory Structure](01-getting_started/LEARNING_SOURCE_DIR_STRUCTURE.md)

## 02 – Datasets

- [Compounds Validation Guide](02-datasets/COMPOUNDS_VALIDATION_GUIDE.md)
- [Compounds Validation – Practical Examples](02-datasets/COMPOUNDS_VALIDATION_EXAMPLES.md)
- [Compounds Validation – Setup Completion Summary](02-datasets/COMPOUNDS_VALIDATION_SUMMARY.md)
- [NCBI Genome Species Browser – Large Dataset Performance](02-datasets/GENOME_SPECIES_API_PERFORMANCE.md)
- [MolCrawl Dataset Browser](02-datasets/MOLCRAWL_DATASET_BROWSER_GUIDE.md)
- [MolCrawl Dataset Browser – Implementation Report](02-datasets/MOLCRAWL_DATASET_BROWSER_IMPLEMENTATION_REPORT.md)
- [ZINC20 Download and Processing](02-datasets/ZINC20_DOWNLOAD_AND_CONVERSION_GUIDE.md)

## 03 – Training

- [Config Keys](03-training/README_config_keys.md) — every key a pretraining config can set, per entry point
- [BERT Configuration Parameters](03-training/README_bert.md)
- [GPT-2 Test](03-training/README_gpt2.md)
- [Molecule NL Training Guide](03-training/README_molecule_nat_lang_training.md)

## 04 – Evaluation

- [BERT Checkpoint Tester](04-evaluation/README_bert_tester.md)
- [GPT-2 Checkpoint Tester](04-evaluation/README_gpt2_tester.md)

## 05 – Experiment Tracking

- [Experiment Tracking System (overview)](05-experiment_tracking/EXPERIMENT_TRACKING_README.md)
- [Experiment Tracking – Quick Start](05-experiment_tracking/EXPERIMENT_TRACKING_QUICKSTART.md)
- [Experiment Tracking – Architecture](05-experiment_tracking/EXPERIMENT_TRACKING_ARCHITECTURE.md)
- [Experiment Tracking – Implementation Summary](05-experiment_tracking/EXPERIMENT_TRACKING_SUMMARY.md)

## 06 – Operations & Benchmarks

- [ProteinGym Evaluation for BERT Models](06-operations/README_proteingym_bert.md)
- [ProteinGym Evaluation for GPT-2 Models](06-operations/README_proteingym_gpt2.md)
- [Resuming a Run under torch >= 2.6](06-operations/CHECKPOINT_RESUME_TORCH26.md)
- [GPU Utilization, Power and Energy of a Training Run](06-operations/GPU_MONITORING.md)

## 07 – Reports

- [RIKEN Dataset Foundational Model Project (presentation)](07-reports/presen.md)
- [Experiment Tracking System – Startup Report](07-reports/SYSTEM_STARTED.md)
- [BERT Training Verification Report](07-reports/bert_training_verification_learning.md)
- [GPT-2 Training Verification Report](07-reports/gpt2_training_verification_learning.md)
- [Genome Sequence GPT-2 Compatibility Verification](07-reports/genome_sequence_compatibility_verification.md)
- [Molecule NL Dataset Structure Comparison Report](07-reports/molecule_nat_lang_dataset_comparison_report.md)
- [Compounds Workflow Verification Notes](07-reports/verification_in_compounds.md)

## 08 – Web Interface

- [MolCrawl Web – Overview & Quick Start](08-web_interface/README.md)
- [MolCrawl Web – Troubleshooting Guide](08-web_interface/TROUBLESHOOTING.md)
- [GPT-2 Model Inference Feature](08-web_interface/INFERENCE_FEATURE.md)
- [GPT-2 Inference – Visual Guide](08-web_interface/INFERENCE_VISUAL_GUIDE.md)

## 09 – Future / Next-Generation Models

- [ChemBERTa-2 Implementation Summary](09-future_models/CHEMBERTA2_IMPLEMENTATION_SUMMARY.md)
- [ChemBERTa-2 Training Guide](09-future_models/CHEMBERTA2_TRAINING_GUIDE.md)
- [DNABERT-2 Implementation Summary](09-future_models/DNABERT2_IMPLEMENTATION_SUMMARY.md)
- [DNABERT-2 Training Guide](09-future_models/DNABERT2_TRAINING_GUIDE.md)
- [ESM-2 Implementation Summary](09-future_models/ESM2_IMPLEMENTATION_SUMMARY.md)
- [ESM-2 Training Guide](09-future_models/ESM2_TRAINING_GUIDE.md)
- [GPN-MSA Genome Sequence Training](09-future_models/README_gpn.md)

## 10 – File Tree

- [Repository File Tree](10-file-tree/FILE_TREE.md)

## 11 – Decision Records

Standing decisions about this project's runs and reported values. Unlike 07, a
record here is revised as the campaign proceeds rather than describing one point
in time, so what it says is current.

- [Adopted Checkpoints – genome BERT](11-decisions/GENOME_ADOPTED_CHECKPOINTS_BERT.md)
- [Adopted Checkpoints – genome GPT-2](11-decisions/GENOME_ADOPTED_CHECKPOINTS_GPT2.md)

## 12 – Development

- [Coding Conventions](12-development/CODING_CONVENTIONS.md)
