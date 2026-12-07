# Config keys

[日本語](README_config_keys.ja.md)

Every key a pretraining config under
[`molcrawl/tasks/pretrain/configs/`](../../molcrawl/tasks/pretrain/configs/) can set,
for each training entry point, with its default and what it does. For which config was
launched when, see the [config index](../../molcrawl/tasks/pretrain/configs/README.md).

The key lists are complete. They come from parsing the entry points with
`scripts/list_config_keys.py`, and `tests/unit/test_config_keys_doc.py` fails when a
key is added to or removed from an entry point without this page (and its Japanese
version) following.

## How a config reaches the entry point

A config is not imported. The entry point's `configurator.py` `exec`s the file into
the entry point's globals, then applies `--key=value` arguments from the command line.
So what a config can set is decided by the entry point, in two ways:

- **config + CLI**: the entry point assigns the key a default before the configurator
  runs. A config may set it, and `--key=value` may override it; the value must have the
  default's type unless the default is `None`. Keys whose default is an `int` / `float`
  / `bool` / `str` are also recorded in the run's config dict and `run_manifest.json`.
- **config only**: the entry point reads the key later, through
  `globals().get("key", default)` or after checking `"key" in globals()`, without
  declaring it. A config can set it. On the command line, `--key=value` is refused with
  `Unknown config key` unless a config file earlier in the same command line has
  already set the key.

Any other name a config assigns is executed and never read. Many configs do this on
purpose for intermediate values (`dataset_dir`, `vocab`, `tmp_tokenizer`, path
constants), which they then use to build a key such as `dataset_params` or
`tokenizer`. `python scripts/list_config_keys.py --check-configs` lists every such
name with the number of configs that set it.

The descriptions below say what the code does with each key. They do not say which
values a run should use.

**"Hyperparameter" in this repository** means a value that changes the trained model or
the reported numbers. It does not mean every key on this page. Most keys under Model,
Optimizer and schedule, Batch, Data and Evaluation are hyperparameters in that sense.
Several keys that look operational also change results; they are marked
**changes results** in their row.

## Which entry point a config goes to

| Entry point | Source | Config files |
|---|---|---|
| GPT-2 | `molcrawl/models/gpt2/train.py` | `gpt2_*.py` |
| BERT | `molcrawl/models/bert/main.py` | `bert_*.py` |
| Llama | `molcrawl/models/llama/train.py` | `llama_*.py` |
| RoBERTa | `molcrawl/models/roberta/main.py` | `roberta_*.py` |
| DNABERT-2 | `molcrawl/models/dnabert2/main.py` | `genome_sequence/dnabert2.py` |
| ESM-2 | `molcrawl/models/esm2/main.py` | `protein_sequence/esm2.py` |
| ChemBERTa-2 | `molcrawl/models/chemberta2/main.py` | `compounds/chemberta2.py` |

## GPT-2

`molcrawl/models/gpt2/train.py` (nanoGPT). 61 keys: 50 config + CLI, 11 config only.

### Model

| Key | Default | Set from | Description |
|---|---|---|---|
| `n_layer` | `12` | config + CLI | Number of transformer blocks. |
| `n_head` | `12` | config + CLI | Attention heads per block. |
| `n_embd` | `768` | config + CLI | Hidden size. |
| `block_size` | `1024` | config + CLI | Context length in tokens; also the length of each training and evaluation sequence. |
| `dropout` | `0.0` | config + CLI | Dropout in residual, embedding and attention. |
| `bias` | `False` | config + CLI | Bias in LayerNorm and Linear layers. |
| `meta_vocab_size` | unset | config only | Vocabulary size of the model. Required unless `dataset == "rna"`, where the RNA loader sets it; `None` falls back to 50304. |
| `init_from` | `"scratch"` | config + CLI | `"scratch"` builds a new model; `"resume"` continues from a checkpoint in `out_dir` (or `pretrain_dir`); `"gpt2*"` loads OpenAI GPT-2 weights. |
| `pretrain_dir` | `""` | config + CLI | Where `init_from = "resume"` looks when `out_dir` has no checkpoint (continuing a pretrained run into a new directory). |

### Optimizer and schedule

The learning rate warms up linearly over `warmup_iters`, then follows a cosine from
`learning_rate` down to `min_lr` at `lr_decay_iters`, and stays at `min_lr` after that.

| Key | Default | Set from | Description |
|---|---|---|---|
| `learning_rate` | `6e-4` | config + CLI | Peak learning rate (AdamW). |
| `min_lr` | `6e-5` | config + CLI | Learning rate at the end of the cosine and after it. |
| `warmup_iters` | `2000` | config + CLI | Linear warmup length in steps. |
| `lr_decay_iters` | `60000` | config + CLI | Step at which the cosine reaches `min_lr`. |
| `decay_lr` | `True` | config + CLI | `False` holds the rate at `learning_rate` throughout. |
| `max_iters` | `60000` | config + CLI | Total optimizer steps. A checkpoint is always written at this step. |
| `weight_decay` | `1e-1` | config + CLI | AdamW weight decay. |
| `beta1` | `0.9` | config + CLI | AdamW β1. |
| `beta2` | `0.95` | config + CLI | AdamW β2. |
| `grad_clip` | `1.0` | config + CLI | Gradient-norm clip; `0.0` disables it. |

### Batch

| Key | Default | Set from | Description |
|---|---|---|---|
| `batch_size` | `12` | config + CLI | Sequences per micro-batch on one GPU. |
| `gradient_accumulation_steps` | `5 * 8` | config + CLI | Micro-batches per optimizer step **summed over all GPUs**: the entry point divides it by the number of GPUs. Global batch = `batch_size` × `gradient_accumulation_steps` (the BERT path multiplies by the GPU count instead). |
| `expected_global_batch` | `None` | config + CLI | When set, the run stops at startup if the global batch it would build differs. |

### Data

| Key | Default | Set from | Description |
|---|---|---|---|
| `dataset` | `"openwebtext"` | config + CLI | `"rna"` selects the RNA loaders below; any other value loads `dataset_params`. Also names the modality whose ambiguous tokens are excluded from the loss (**changes results**), and appears in run names and tags. |
| `dataset_params` | `{}` | config + CLI | Keyword arguments for `PreparedDataset` (e.g. `{"dataset_dir": ...}`). A dict, so it is not recorded in the config dict. |
| `rna_data_dir` | `"path-to-rna-parquet"` | config only | RNA parquet directory, used when `dataset == "rna"` and `rna_bin_dir` is unset. |
| `rna_vocab_file` | `"path-to-rna-vocab"` | config only | RNA vocabulary file. |
| `rna_bin_dir` | `None` | config only | Packed uint16 memmap of the RNA splits; when set, read instead of the parquet. |
| `tokenizer` | `None` | config only | Used only to resolve the ids of the modality's ambiguous tokens, which are then excluded from the loss. |
| `pad_token_id_for_loss` | `None` | config only | Targets equal to this id are excluded from the loss (compounds sets `0`). `None` excludes nothing. **Changes results.** |

### Evaluation

| Key | Default | Set from | Description |
|---|---|---|---|
| `eval_interval` | `2000` | config + CLI | Steps between evaluations. Each evaluation can save the best checkpoint and advances early stopping, so this decides which steps the adopted checkpoint can come from. **Changes results.** |
| `eval_iters` | `200` | config + CLI | Validation batches per evaluation. Ignored when `eval_sequences` is set. |
| `eval_sequences` | `None` | config + CLI | Validation sequences per evaluation; sets `eval_iters` from `batch_size` so sizes with different batch sizes average over the same number of sequences. |
| `deterministic_val_eval` | `False` | config + CLI | `True` scans the same fixed validation sequences at every evaluation instead of drawing at random. Training is unchanged. |
| `eval_only` | `False` | config + CLI | Exit after the first evaluation. |

### Checkpoints

A checkpoint is written whenever validation improves, at `max_iters`, and additionally
as the two periodic keys below ask.

| Key | Default | Set from | Description |
|---|---|---|---|
| `out_dir` | `"out-gpt2"` | config + CLI | Output directory for checkpoints and logs. |
| `save_hf_checkpoints` | `True` | config + CLI | Write checkpoints as `checkpoint-{step}/` in Hugging Face format. |
| `save_checkpoint_steps` | `None` | config + CLI | Also save every N steps (for resuming chained jobs). |
| `always_save_checkpoint` | `False` | config + CLI | Also save at every evaluation. |
| `max_checkpoints` | `3` | config + CLI | `checkpoint-*` directories kept; the best-validation one is never removed. |
| `keep_legacy_ckpt` | `False` | config + CLI | Also write `ckpt.pt` on every save; it is written on improvement regardless. |

### Stopping

| Key | Default | Set from | Description |
|---|---|---|---|
| `early_stopping` | `True` | config + CLI | Stop when validation loss has not improved for `early_stopping_patience` evaluations. A config that must run its full schedule sets `False`. The default was `False` until 2026-11-16 (commit ee318edf), so a run launched before then from a config that does not set the key ran without early stopping. |
| `early_stopping_patience` | `10` | config + CLI | Counted in evaluations, i.e. `early_stopping_patience × eval_interval` steps. |

### Seed

| Key | Default | Set from | Description |
|---|---|---|---|
| `seed` | `42` | config + CLI | Seeds torch, numpy and Python; each GPU adds its rank. Drives both the initial weights and the batch draw. |
| `data_seed` | `None` | config only | Not used for anything: a config that sets it to a value other than `seed` is refused at startup. |

### Precision and system

| Key | Default | Set from | Description |
|---|---|---|---|
| `dtype` | `"bfloat16"` if the GPU supports it, else `"float16"` | config + CLI | Autocast dtype: `"float32"`, `"bfloat16"` or `"float16"` (the last adds a GradScaler). **Changes results.** |
| `compile` | `False` | config + CLI | `torch.compile` the model. |
| `device` | `"cuda"` | config + CLI | Device string. |
| `backend` | `"nccl"` | config + CLI | DDP backend. |
| `mfu_peak_tflops` | `2250` | config + CLI | Hardware peak used only to report MFU. |

### Logging

| Key | Default | Set from | Description |
|---|---|---|---|
| `log_interval` | `1` | config + CLI | Steps between training-loss and MFU log lines. Logging only on this path. |
| `tensorboard` | `False` | config + CLI | Write TensorBoard logs. |
| `tensorboard_dir` | `"runs"` | config + CLI | TensorBoard directory. |
| `use_wandb` | env `USE_WANDB` | config + CLI | Log to Weights & Biases. |
| `wandb_project` | env `WANDB_PROJECT`, else `"gpt2-training"` | config + CLI | W&B project. |
| `wandb_run_name` | env `WANDB_RUN_NAME`, else generated | config + CLI | W&B run name. |
| `wandb_entity` | env `WANDB_ENTITY` | config + CLI | W&B entity. |
| `wandb_log_model` | env `WANDB_LOG_MODEL` | config + CLI | Upload checkpoints as W&B artifacts. |

### Recorded only

Written into `run_manifest.json`; training does not read them.

| Key | Default | Set from | Description |
|---|---|---|---|
| `eos_token_id` | `None` | config only | End-of-sequence / boundary id of the data. |
| `pad_token_id` | `None` | config only | Pad id of the data. |
| `bos_token_id` | `None` | config only | Beginning-of-sequence id of the data. |

## BERT

`molcrawl/models/bert/main.py` (Hugging Face `Trainer`). 80 keys: 53 config + CLI,
27 config only.

### Model

| Key | Default | Set from | Description |
|---|---|---|---|
| `model_size` | `None` | config + CLI | `"small"`, `"medium"`, `"large"` or `"xl"`; picks one of four architectures fixed in `main.py`: small is HF's `BertConfig` default (12 layers × 768), medium 24 × 1024, large 36 × 1152, xl 48 × 1600. Anything else stops the run. |
| `max_length` | `1024` | config + CLI | Sequence length; also sets `max_position_embeddings`. |
| `meta_vocab_size` | unset | config only | Vocabulary size; when unset it is `len(tokenizer)` rounded up to a multiple of 8. |
| `pretrain_model_path` | `""` | config + CLI | Start from the latest checkpoint in this directory when `model_path` has none. |
| `flash_attention` | `False` | config only | Requests FlashAttention 2, which this model class does not support: setting it makes model construction fail. |

### Optimizer and schedule

| Key | Default | Set from | Description |
|---|---|---|---|
| `learning_rate` | `6e-6` | config + CLI | Peak learning rate. |
| `warmup_steps` | `200` | config + CLI | Linear warmup length in steps. |
| `max_steps` | `60000` | config + CLI | Total optimizer steps; the schedule decays over this length. |
| `lr_scheduler_type` | `None` | config + CLI | Hugging Face scheduler name. `None` is HF's `"linear"`, which decays to exactly 0 at `max_steps`; `"constant"` / `"constant_with_warmup"` remove the decay (used to extend a run). |
| `weight_decay` | `1e-2` | config + CLI | AdamW weight decay, applied to 2-D weights except embeddings. |
| `adam_beta1` | `0.9` | config + CLI | AdamW β1. |
| `adam_beta2` | `0.95` | config + CLI | AdamW β2. |
| `max_grad_norm` | `1.0` | config only | Gradient-norm clip. |
| `optim` | `"adamw_torch"` | config only | Hugging Face optimizer name. |

### Batch

| Key | Default | Set from | Description |
|---|---|---|---|
| `batch_size` | `10` | config + CLI | Sequences per micro-batch on one GPU. |
| `gradient_accumulation_steps` | `5 * 8` | config + CLI | Micro-batches per optimizer step **on each GPU**. Global batch = `batch_size` × `gradient_accumulation_steps` × GPUs (the GPT-2 path divides by the GPU count instead). |
| `expected_global_batch` | unset | config only | When set, the run stops at startup if the global batch differs. |

### Data and masking

The masking rate is not a key. The default collator masks 20 % of tokens. A config
that needs another rate supplies its own `data_collator`.

| Key | Default | Set from | Description |
|---|---|---|---|
| `dataset_dir` | `""` | config + CLI | Prepared dataset directory. |
| `tokenizer` | `None` | config + CLI | Tokenizer object, built in the config. Required unless the config supplies `data_collator`. |
| `data_collator` | unset | config only | Collator object. When unset, an MLM collator with rate 0.2 is built (ambiguity-aware for modalities that have ambiguous tokens). |
| `preprocess_function` | unset | config only | Function mapped over the non-RNA datasets to add `attention_mask`. |
| `preprocess_num_proc` | `1` | config only | Processes for that mapping and for RNA preprocessing. |
| `use_custom_rna_dataset` | `False` | config + CLI | Use the RNA-specific loader. |
| `rna_vocab_file` | `None` | config only | Vocabulary file for that loader. |
| `document_masking` | `False` | config + CLI | Confine attention to one document inside a packed block. **Changes results.** |
| `boundary_token_id` | `None` | config + CLI | Id that separates documents in the packed data; `None` uses the tokenizer's `sep_token_id`. |
| `boundary_scan_rows` | `2000` | config + CLI | Rows scanned at startup to confirm the boundary id occurs. If it never occurs, the run stops. |
| `reset_position_ids` | `True` | config + CLI | With `document_masking`, restart position ids at each document. |
| `dataloader_num_workers` | `0` | config + CLI | DataLoader workers. **Changes results**: the masked positions depend on the worker count, so a grid must not mix values. |
| `dataloader_pin_memory` | `False` | config + CLI | Pinned host memory for batches. |
| `dataloader_persistent_workers` | `False` | config + CLI | Keep workers alive between epochs. |

### Evaluation

| Key | Default | Set from | Description |
|---|---|---|---|
| `log_interval` | `100` | config + CLI | Steps between log lines **and between evaluations** (`eval_steps`). Evaluations decide the best checkpoint and drive early stopping and collapse detection. **Changes results.** |
| `per_device_eval_batch_size` | `8` | config + CLI | Evaluation micro-batch. **Changes results** with `fixed_eval_mask`: it decides how rows are grouped, and so which positions are masked. |
| `judge_on` | `"eval_loss_mask"` | config + CLI | The metric runs are judged on; `metric_for_best_model`, `save_on_improve_metric` and `checkpoint_metric` follow it unless set. |
| `metric_for_best_model` | `None` | config + CLI | Metric for HF's best-model marker; `None` follows `judge_on`. |
| `eval_split_name` | `"valid"` | config only | Split used for evaluation. |
| `eval_subset_random` | `False` | config + CLI | Draw the 10,000-row evaluation subset at random instead of taking the split's first rows. |
| `eval_subset_seed` | `EVAL_SUBSET_SEED` (42) | config + CLI | Seed of that draw. `tests/unit/test_bert_eval_subset.py` refuses any config in the tree that sets it. |
| `fixed_eval_mask` | `False` | config + CLI | Mask the same positions at every evaluation. |
| `eval_mask_seed` | `42` | config + CLI | Seed mixed into that fixed mask. |
| `eval_only` | `False` | config + CLI | Score one existing checkpoint and train nothing. |
| `eval_only_checkpoint` | `""` | config + CLI | The checkpoint `eval_only` scores. |
| `eval_only_out` | `""` | config + CLI | JSON file for the `eval_only` metrics; empty puts it under `model_path`. |
| `include_num_input_tokens_seen` | `False` | config + CLI | Have HF count input tokens. |

### Checkpoints

| Key | Default | Set from | Description |
|---|---|---|---|
| `model_path` | `""` | config + CLI | Output directory of the run. |
| `save_steps` | `1000` | config + CLI | Steps between periodic checkpoints. |
| `save_on_improve` | `False` | config + CLI | Also save at every evaluation where the judged metric improves, so the checkpoint behind a reported minimum exists. |
| `save_on_improve_metric` | `None` | config + CLI | Metric for that; `None` follows `judge_on`. |
| `checkpoint_retention` | `True` | config only | Keep the best and latest checkpoints (below) instead of HF's oldest-first pruning. |
| `checkpoint_keep_best` | `10` | config only | Best checkpoints kept. |
| `checkpoint_keep_latest` | `1` | config only | Latest checkpoints kept. |
| `checkpoint_metric` | `None` | config only | Metric the retention ranks on; `None` follows `judge_on`. |
| `save_total_limit` | `5` | config only | HF's limit, used only when `checkpoint_retention = False`. |

### Stopping

| Key | Default | Set from | Description |
|---|---|---|---|
| `early_stopping` | `True` | config only | Stop when the judged metric has not improved for `early_stopping_patience` evaluations. Pretraining configs that must run their full schedule set `False`. |
| `early_stopping_patience` | `10` | config only | Counted in evaluations. |
| `stop_at_step` | `0` | config + CLI | End the run at this step while `max_steps` keeps setting the schedule's length. `0` is off. |
| `degenerate_loss_threshold` | `None` | config + CLI | Collapse detection: stop once `eval_loss_mask` stays above this value. `None` is off. |
| `degenerate_patience` | `5` | config + CLI | Consecutive evaluations above the threshold before stopping. |
| `degenerate_grace_steps` | `5000` | config + CLI | Steps before the detector may fire. |

### Seed

| Key | Default | Set from | Description |
|---|---|---|---|
| `seed` | `42` | config + CLI | Seeds the initial weights (`set_seed` right after the config is read) and HF's `seed` / `data_seed` (data order). |
| `data_seed` | `None` | config only | Not used for anything: a config that sets it to a value other than `seed` is refused at startup. |

### Precision and system

| Key | Default | Set from | Description |
|---|---|---|---|
| `bf16` | `False` | config + CLI | bf16 mixed precision. A config without this line trains in fp32. **Changes results.** |
| `tf32` | `False` | config + CLI | TF32 matmuls. **Changes results.** |
| `torch_compile` | `False` | config + CLI | `torch.compile` through HF. |
| `torch_compile_backend` | `""` | config + CLI | Its backend; `""` is HF's default. |
| `ddp_timeout` | `None` | config + CLI | Seconds a rank waits at a collective; `None` is HF's 1,800. |
| `ddp_find_unused_parameters` | `False` | config only | HF's DDP option. |
| `ddp_bucket_cap_mb` | `25` | config only | HF's DDP gradient bucket size. |

### Logging

| Key | Default | Set from | Description |
|---|---|---|---|
| `use_wandb` | env `USE_WANDB` | config + CLI | Log to Weights & Biases. |
| `wandb_project` | env `WANDB_PROJECT`, else `"bert-training"` | config + CLI | W&B project. |
| `wandb_run_name` | env `WANDB_RUN_NAME`, else generated | config + CLI | W&B run name. |
| `wandb_entity` | env `WANDB_ENTITY` | config + CLI | W&B entity. |
| `wandb_log_model` | env `WANDB_LOG_MODEL` | config + CLI | Declared but not read: the Trainer runs with `report_to="none"`. |

### Recorded only

Written into `run_manifest.json`; training does not read them.

| Key | Default | Set from | Description |
|---|---|---|---|
| `mlm_probability_effective` | unset | config only | Masking rate recorded in the manifest. The default collator sets it to 0.2 itself; with a config's own `data_collator`, the config should state the rate here. |
| `vocab_size` | `None` | config only | Vocabulary size recorded in the manifest. |
| `degenerate_baseline` | `None` | config only | Reference loss recorded in the manifest. |
| `max_steps_source` | `"config-derived"` | config only | How `max_steps` was arrived at. |
| `_N_EPOCH` | `None` | config only | Planned epochs. |
| `actual_tokenizer` | `None` | config only | Inner tokenizer used to find the `[MASK]` id for the per-position loss breakdown when the config brings its own collator. |

## Other entry points

Llama, RoBERTa, DNABERT-2, ESM-2 and ChemBERTa-2. None of them has a training job in
the [config index](../../molcrawl/tasks/pretrain/configs/README.md). A key with the
same name as a GPT-2 key (Llama) or a BERT key (the other four) means the same thing.
The rows after this table list the differences.

In the table, `—` means the entry point has no such key, and ᶜ means config only. DNABERT-2, ESM-2 and ChemBERTa-2 have
configurators of their own; see each one's `configurator.py` for how command-line
arguments are handled.

| Key | Llama | RoBERTa | DNABERT-2 | ESM-2 | ChemBERTa-2 |
|---|---|---|---|---|---|
| `model_size` | — | `None` | `None` | `None` | `None` |
| `n_layer` | `12` | — | — | — | — |
| `n_head` | `12` | — | — | — | — |
| `n_embd` | `768` | — | — | — | — |
| `block_size` | `1024` | — | — | — | — |
| `max_length` | — | `1024` | `512` | `1024` | `256` |
| `dropout` | `0.0` | — | — | — | — |
| `bias` | `False` | — | — | — | — |
| `meta_vocab_size` | unset ᶜ | unset ᶜ | unset ᶜ | unset ᶜ | `None` |
| `vocab_size` | — | — | — | — | `None` |
| `init_from` | `"scratch"` | — | — | — | — |
| `pretrain_dir` | `""` | — | — | — | — |
| `pretrain_model_path` | — | `""` | — | — | — |
| `learning_rate` | `6e-4` | `6e-6` | `3e-5` | `4e-4` | `6e-5` |
| `min_lr` | `6e-5` | — | — | — | — |
| `warmup_iters` | `2000` | — | — | — | — |
| `warmup_steps` | — | `200` | `10000` | `2000` | `10000` |
| `lr_decay_iters` | `60000` | — | — | — | — |
| `decay_lr` | `True` | — | — | — | — |
| `max_iters` | `60000` | — | — | — | — |
| `max_steps` | — | `60000` | `200000` | `500000` | `300000` |
| `weight_decay` | `1e-1` | `1e-1` | `0.01` | `0.01` | `0.01` |
| `beta1` | `0.9` | — | — | — | — |
| `beta2` | `0.95` | — | — | — | — |
| `grad_clip` | `1.0` | — | — | — | — |
| `batch_size` | `12` | `10` | `16` | `4` | `128` |
| `gradient_accumulation_steps` | `5 * 8` | `5 * 8` | `4` | `32` | `1` |
| `per_device_eval_batch_size` | — | `8` | `8` | `2` | `128` |
| `mlm_probability` | — | — | — | — | `0.15` |
| `dataset` | `"openwebtext"` | — | — | — | — |
| `dataset_params` | `{}` | — | — | — | — |
| `dataset_dir` | — | `""` | `""` | `""` | `None` |
| `tokenizer` | `None` ᶜ | `None` | `None` | `None` | `None` |
| `data_collator` | — | unset ᶜ | unset ᶜ | unset ᶜ | — |
| `preprocess_function` | — | unset ᶜ | unset ᶜ | unset ᶜ | `None` |
| `preprocess_num_proc` | — | `1` ᶜ | — | — | — |
| `use_custom_rna_dataset` | — | `False` | — | — | — |
| `use_custom_dataset_loader` | — | — | unset ᶜ | unset ᶜ | — |
| `rna_data_dir` | `"path-to-rna-parquet"` ᶜ | — | — | — | — |
| `rna_vocab_file` | `"path-to-rna-vocab"` ᶜ | `None` ᶜ | — | — | — |
| `eval_interval` | `2000` | — | — | — | — |
| `eval_iters` | `200` | — | — | — | — |
| `eval_only` | `False` | — | — | — | — |
| `log_interval` | `1` | `100` | `100` | `100` | `100` |
| `out_dir` | `"out-llama"` | — | — | — | — |
| `model_path` | — | `""` | `""` | `""` | `None` |
| `save_steps` | — | `1000` | `5000` | `5000` | `5000` |
| `save_hf_checkpoints` | `False` | — | — | — | — |
| `save_checkpoint_steps` | `None` | — | — | — | — |
| `always_save_checkpoint` | `False` | — | — | — | — |
| `max_checkpoints` | `3` | — | — | — | — |
| `keep_legacy_ckpt` | `True` | — | — | — | — |
| `early_stopping` | `False` | `True` ᶜ | — | — | — |
| `early_stopping_patience` | `10` | `10` ᶜ | — | — | — |
| `seed` | `42` | — | — | — | — |
| `dtype` | `"bfloat16"` if supported, else `"float16"` | — | — | — | — |
| `fp16` | — | — | — | `not bf16` ᶜ | `True` |
| `bf16` | — | `False` ᶜ | — | `False` ᶜ | — |
| `tf32` | — | `False` ᶜ | — | `False` ᶜ | — |
| `compile` | `False` | — | — | — | — |
| `device` | `"cuda"` | — | — | — | — |
| `backend` | `"nccl"` | — | — | — | — |
| `dataloader_num_workers` | — | `0` ᶜ | — | `4` ᶜ | — |
| `dataloader_pin_memory` | — | `False` ᶜ | — | `False` ᶜ | — |
| `ddp_find_unused_parameters` | — | `False` ᶜ | — | `False` ᶜ | — |
| `tensorboard` | `False` | — | — | — | — |
| `tensorboard_dir` | `"runs"` | — | — | — | — |
| `use_wandb` | env | env | env | env | env |
| `wandb_project` | env | env | env | env | env |
| `wandb_run_name` | env | env | env | env | — |
| `wandb_entity` | env | env | env | env | env |
| `wandb_log_model` | env | env | env | env | — |

Differences from GPT-2 / BERT:

- **Defaults.** Llama defaults to `early_stopping = False`, `save_hf_checkpoints = False`
  and `keep_legacy_ckpt = True`, where GPT-2 defaults to the opposite three. The other
  four set their own learning rates, steps and batches, as the table shows.
- **`seed`.** Only Llama reads it. RoBERTa, DNABERT-2, ESM-2 and ChemBERTa-2 have no
  `seed` key and do not pass one to `TrainingArguments`, so they run at HF's default
  of 42. The 18 configs for them that set `seed = 42` match that default by
  coincidence; a different value there would have no effect.
- **`mlm_probability`** (ChemBERTa-2) is the masking rate; the other MLM entry points
  take it from their collator.
- **`fp16`** (ESM-2, ChemBERTa-2) turns on fp16 mixed precision. ESM-2 defaults it to
  the opposite of `bf16`.
- **`use_custom_dataset_loader`** (DNABERT-2, ESM-2) selects the modality's own
  dataset loader.
- **`wandb_log_model`** is declared but not read in RoBERTa, DNABERT-2 and ESM-2, as
  in BERT.
