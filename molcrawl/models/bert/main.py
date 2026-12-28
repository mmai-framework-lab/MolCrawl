import json
import os
from pathlib import Path

import pyarrow as pa

try:
    from datasets import Dataset, load_from_disk
    from transformers import (
        BertConfig,
        BertForMaskedLM,
        Trainer,
        TrainingArguments,
        set_seed,
    )
except ImportError:
    pass  # Not available in documentation-only environments (e.g. pdoc)

# Allow numpy globals embedded in HF Trainer rng_state.pth to deserialize
# under torch >= 2.6 (default weights_only=True). See molcrawl/core/torch_compat.
from molcrawl.core.torch_compat import enable_full_torch_load

enable_full_torch_load()

DEFAULT_EVAL_SPLIT = "valid"


EVAL_SUBSET_ROWS = 10000
# Deliberately not the training seed. Every config carries its own (compounds BERT is
# 7 / 8 / 9, protein 77 / 78 / 82), so drawing the eval sample with it would hand each
# ladder size a different set of rows - the cross-size measurement mismatch this
# sampling exists to avoid. One fixed value keeps every run on the same rows.
EVAL_SUBSET_SEED = 42


def subsample_eval_split(dataset, random_sample=False, seed=EVAL_SUBSET_SEED, rows: int = EVAL_SUBSET_ROWS):
    """Cut the eval split down to ``rows``, from the front or at random.

    Evaluating the whole split at every eval point is too slow, so a subset stands in
    for it. Taking the *first* rows only represents the split when the split is in
    random order:

    - protein, RNA and genome shuffle in prep, so their leading rows already are a
      random sample and ``random_sample`` buys them nothing - it would only move the
      number by resampling noise and break continuity with everything measured so far.
    - the compounds sets are written in source-parquet order, whose first million rows
      top out at 68 tokens against 128 for the whole file. A leading slice of that is
      shorter and easier than the split it stands for, so the reported loss sits below
      the split's own value.

    Hence opt-in per config rather than a global switch. Where it is on, the sample is
    drawn with EVAL_SUBSET_SEED rather than the run's training seed, so every eval
    point and every ladder size sees the same rows, and the model sits on the same
    footing as the MLM baselines (unigram, degenerate, neighbour look-up), which were
    measured on a random sample all along.
    """
    if len(dataset) <= rows:
        return dataset
    if not random_sample:
        print(f"📊 Eval on the first {rows} rows of {len(dataset)}")
        return dataset.select(range(rows))
    sampled = dataset.shuffle(seed=seed).select(range(rows))
    print(f"📊 Eval on a random {rows}-row sample of {len(dataset)} (seed {seed})")
    return sampled


def _scan_boundary_id(dataset, boundary_id, n_rows=2000):
    """How often ``boundary_id`` actually occurs in the packed data.

    Answers two questions with one pass: whether document masking has anything
    to key on at all, and how many documents a block holds. Returns zeros rather
    than raising when the rows cannot be read -- the caller decides what an
    absent boundary means.
    """
    rows = positions = count = 0
    try:
        total = len(dataset)
    except TypeError:
        return {"rows": 0, "positions": 0, "count": 0, "rate": 0.0, "per_block": 0.0}
    for i in range(min(int(n_rows), total)):
        try:
            ids = dataset[i]["input_ids"]
        except (KeyError, IndexError, TypeError):
            break
        rows += 1
        positions += len(ids)
        count += sum(1 for t in ids if int(t) == boundary_id)
    return {
        "rows": rows,
        "positions": positions,
        "count": count,
        "rate": (count / positions) if positions else 0.0,
        "per_block": (count / rows) if rows else 0.0,
    }


def resume_failure_action(exc, resume_checkpoint, pretrain_model_path):
    """What to do when ``trainer.train(resume_from_checkpoint=...)`` raises.

    Returns one of:

    ``"reraise"``
        Not a resume problem, or there was nothing to resume from. The original
        exception is the answer.
    ``"restart_finetune"``
        A fine-tune checkpoint will not load, and the pretrained weights it started
        from are still there. Those weights are the asset and a fine-tune is cheap,
        so reload them and start the fine-tune again.
    ``"stop"``
        A pretraining checkpoint will not load and there is nothing to fall back to.
        Restarting would train randomly initialised weights under the same name and
        the run would read as complete, so stop instead.

    The three substrings are what the recovery was originally written for: torch's
    weights-only loader reports failures as "Weights only load failed" and names
    ``WeightsUnpickler``, and the Trainer's own messages say "checkpoint". A
    corrupt safetensors header ("Error while deserializing header") and a bad
    pickle ("invalid load key") match none of them and reraise, which is why those
    two failures already stopped a run before this function existed.
    """
    if not resume_checkpoint:
        return "reraise"
    text = str(exc).lower()
    if not any(k in text for k in ("checkpoint", "weights only", "weightsunpickler")):
        return "reraise"
    if pretrain_model_path and os.path.exists(pretrain_model_path):
        return "restart_finetune"
    return "stop"


def resolve_eval_split(available, requested=DEFAULT_EVAL_SPLIT):
    """Pick the split that feeds ``Trainer.eval_dataset``.

    That dataset drives ``metric_for_best_model`` and ``load_best_model_at_end``,
    so whatever is returned here is the split the best checkpoint is selected on.
    It defaults to ``valid`` to keep ``test`` held out for final reporting; a
    config may set ``eval_split_name`` to pin a different split explicitly.

    Precedence: the requested split, then ``valid``, then ``test``. Returns
    ``None`` when the dataset carries none of them.
    """
    available = set(available)
    for name in (requested, DEFAULT_EVAL_SPLIT, "test"):
        if name and name in available:
            return name
    return None


class RNADatasetForBERT:
    """Custom dataset class for loading RNA data"""

    def __init__(self, data_dir, split="train", vocab_file=None, test_size=0.1):
        self.data_dir = data_dir
        self.split = split
        self.test_size = test_size

        print(f"📂 Attempting to load BERT data from {data_dir}")

        # Load vocabulary if provided
        if vocab_file and os.path.exists(vocab_file):
            with open(vocab_file, "r") as f:
                self.vocab = json.load(f)
            print(f"📖 Loaded vocabulary: {len(self.vocab)} tokens")
        else:
            print("⚠️ No vocabulary file provided")
            self.vocab = None

        # Load data from Arrow files
        try:
            arrow_files = list(Path(data_dir).glob("*.arrow"))
            if arrow_files:
                print(f"📁 Found {len(arrow_files)} arrow files: {[f.name for f in arrow_files]}")

                all_batches = []
                for arrow_file in arrow_files:
                    try:
                        print(f"📖 Reading {arrow_file.name}...")
                        with pa.memory_map(str(arrow_file), "r") as mmap:
                            with pa.ipc.open_stream(mmap) as reader:
                                table = reader.read_all()
                                print(f"🔢 Read table via stream: {len(table)} rows")
                                all_batches.append(table)
                    except Exception as e:
                        print(f"❌ Failed to read {arrow_file.name}: {e}")
                        continue

                if all_batches:
                    # Combine all tables
                    combined_table = pa.concat_tables(all_batches)
                    print(f"📊 Combined {len(all_batches)} tables: {len(combined_table)} total rows")

                    # Convert PyArrow table to pandas DataFrame, then to HuggingFace Dataset
                    df = combined_table.to_pandas()
                    print(f"📋 Converted to pandas DataFrame: {len(df)} rows")

                    # Convert numpy arrays to lists for HuggingFace compatibility
                    if "token" in df.columns:
                        df["token"] = df["token"].apply(lambda x: x.tolist() if hasattr(x, "tolist") else x)

                    # Create dataset from pandas DataFrame (bypasses metadata issues)
                    self.dataset = Dataset.from_pandas(df)
                    print("✅ Created HuggingFace Dataset from pandas DataFrame")
                    print(f"🔍 Dataset columns: {self.dataset.column_names}")
                else:
                    raise ValueError("No arrow files could be read successfully")
            else:
                raise FileNotFoundError(f"No .arrow files found in {data_dir}")

        except Exception as e:
            print(f"❌ Arrow loading failed: {e}")
            raise FileNotFoundError(f"Could not load data from {data_dir}") from e

        # Split into train/valid if needed
        if hasattr(self.dataset, "keys") and isinstance(self.dataset, dict) and "train" in self.dataset:
            # Already has splits
            if split == "train":
                self.data = self.dataset["train"]
            elif split in ["valid", "val", "test"]:
                self.data = self.dataset.get("valid", self.dataset.get("test", self.dataset["train"]))
        else:
            # Create splits
            if test_size > 0:
                split_dataset = self.dataset.train_test_split(test_size=test_size, seed=42)
                if split == "train":
                    self.data = split_dataset["train"]
                elif split in ["valid", "val", "test"]:
                    self.data = split_dataset["test"]
            else:
                self.data = self.dataset

        print(f"Loaded {len(self.data)} samples for {split}")

        # Show sample
        if len(self.data) > 0:
            sample = self.data[0]
            print("Sample keys:", list(sample.keys()))
            for key, value in sample.items():
                if isinstance(value, list):
                    print(f"  {key}: {type(value)} of length {len(value)}")
                else:
                    print(f"  {key}: {type(value)} = {value}")

    def get_dataset(self):
        """Return the HuggingFace Dataset object"""
        return self.data


if __name__ == "__main__":
    # PyTorch >= 2.6 changed the default of torch.load to weights_only=True.
    # Older HuggingFace checkpoints (optimizer states, RNG states) contain
    # arbitrary Python objects that cannot be enumerated upfront.  Patch
    # torch.load to restore the pre-2.6 behaviour for this process only.
    # This is safe because we only load checkpoints from our own training runs.
    try:
        import torch as _torch

        _orig_torch_load = _torch.load

        def _patched_torch_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_torch_load(*args, **kwargs)

        _torch.load = _patched_torch_load
        del _torch  # _orig_torch_load must NOT be deleted — the closure captures it by name
    except Exception:
        pass

    model_size = None
    use_custom_rna_dataset = False
    tokenizer = None

    # wandb settings (can be overridden by environment variables, config file, or command line args)
    use_wandb = os.environ.get("USE_WANDB", "False").lower() in (
        "true",
        "1",
        "yes",
    )  # log training metrics to wandb
    wandb_project = os.environ.get("WANDB_PROJECT", "bert-training")  # wandb project name
    wandb_run_name = os.environ.get("WANDB_RUN_NAME", None)  # wandb run name (None = auto-generate)
    wandb_entity = os.environ.get("WANDB_ENTITY", None)  # wandb entity/team name (None = default)
    wandb_log_model = os.environ.get("WANDB_LOG_MODEL", "False").lower() in (
        "true",
        "1",
        "yes",
    )  # log model checkpoints as wandb artifacts

    model_path = ""
    pretrain_model_path = ""  # Path to pretraining checkpoint dir; used when no fine-tune checkpoint exists
    max_length = 1024
    dataset_dir = ""
    learning_rate = 6e-6
    weight_decay = 1e-2  # BERT default (production spec 2026-07-08). Applied 2D-only via _WeightDecayNoEmbedTrainer.
    # AdamW betas. (0.9, 0.95) is the GPT-2-side production spec (2026-07-08) that
    # was carried over to BERT; MLM's own literature uses 0.999. Declared here so
    # the configurator accepts a per-config / CLI override — the default is
    # unchanged, so no existing run moves without an explicit opt-in.
    adam_beta1 = 0.9
    adam_beta2 = 0.95
    # Draw the eval subset at random instead of taking the split's first rows. Off by
    # default: it is only a correction for splits written in source order (compounds,
    # molecule_nat_lang), and turning it on elsewhere just moves the number by
    # resampling noise. The seed is separate from `seed` on purpose - see
    # EVAL_SUBSET_SEED. Both declared so the configurator accepts overrides.
    eval_subset_random = False
    # Declared so the configurator accepts --include_num_input_tokens_seen from
    # the command line. HF leaves it off, which is why num_input_tokens_seen has
    # read 0 in every run; the forward-pass cost is measured before it is turned
    # on anywhere near production.
    include_num_input_tokens_seen = False
    # The metric everything downstream is judged on. metric_for_best_model and the
    # checkpoint retention both default to it, so the three cannot drift apart --
    # that drift is what put HF's marker on a different checkpoint from the adopted
    # one in 9 of the 21 genome BERT runs.
    judge_on = "eval_loss_mask"
    metric_for_best_model = None  # None => follow judge_on
    eval_subset_seed = EVAL_SUBSET_SEED
    # Where the input is fetched and in what precision the step runs. Read into
    # TrainingArguments below, and until these lines existed they were read through
    # globals().get(..., False): a config that did not mention them ran with all four
    # off and its manifest had nothing to say about it, and --bf16=True from the
    # command line was rejected as an unknown key. Declared with the value that
    # fallback gave, so no existing run moves -- turning any of them on is a config's
    # decision, not this file's.
    bf16 = False
    tf32 = False
    dataloader_num_workers = 0
    dataloader_pin_memory = False
    # Declared on the same terms: the value the old fallback gave, so no run moves.
    # torch_compile_backend is "" rather than None because config_keys only snapshots
    # int / float / bool / str -- a None default would be declared and still not
    # recorded. "" means "not set" and is turned back into None before HF sees it.
    # dataloader_persistent_workers was already passed to TrainingArguments through
    # globals().get; it is declared here, not newly wired.
    torch_compile = False
    torch_compile_backend = ""
    dataloader_persistent_workers = False
    # End the training loop at this step while max_steps stays the length the
    # learning-rate schedule decays over (see models/bert/_stop_at_step). 0 = off.
    stop_at_step = 0
    # Confine attention to one document inside a packed block (see
    # models/_collators/document_masking). Declared so the configurator accepts it.
    document_masking = False
    # Give evaluation the same masked positions every time it runs (see
    # models/_collators/fixed_eval_mask). Read through globals() until now, which meant
    # a launch could not turn it on from the command line -- the configurator refuses a
    # key no default declares. Declared with the value that fallback gave, so no
    # existing run moves.
    fixed_eval_mask = False
    eval_mask_seed = 42
    # Score one checkpoint that already exists and train nothing (see
    # models/bert/_eval_only). Off by default: it replaces the training call, so a run
    # only takes this path when a launch asks for it by name. The checkpoint is named
    # rather than searched for, because which point on the curve is being measured is
    # the measurement. eval_only_out is the JSON the metrics are written to; empty
    # puts it under model_path, which eval-only requires to be a directory separate
    # from the run it measures.
    eval_only = False
    eval_only_checkpoint = ""
    eval_only_out = ""
    # Ask for a checkpoint at every step the judged metric improves, on top of the
    # save interval (see models/bert/_save_on_improve). Declared here so the
    # configurator accepts it and so the manifest can record which runs had it:
    # it decides whether the checkpoint behind a reported number still exists.
    save_on_improve = False
    save_on_improve_metric = None  # None => follow judge_on
    # How long a rank waits at a collective before the NCCL watchdog aborts the run.
    # None keeps HF's 1,800 s, which is the window a rank-0 checkpoint write has to
    # finish inside while the other ranks sit at the next collective. Measured by the
    # mtime span inside one checkpoint of each size: small 995 MB in 1 s, medium
    # 3,492 MB in 4 s, large 6,605 MB in 8 s, xl 16,947 MB in 18 s. 1,800 s is two
    # orders of magnitude more than the largest of those.
    #
    # The compounds BERT seed-42 runs aborted at save boundaries on 2026-10-16 and
    # again on 2026-10-19 were NOT short of this window: the second attempt ran at
    # 7,200 s, logged Timeout(ms)=7200000 and died the same way. The cause was a rank
    # divergence in the save decision: the eval_loss_mask reaching the save callback
    # was each rank's own eval shard, so a step where one rank failed to improve sent
    # the others into the save path alone and the collectives stopped lining up. No
    # timeout cures that, and a wider window only delays the report.
    ddp_timeout = None  # seconds; None => HF default
    # Learning-rate schedule. None keeps HF's default, which is "linear": the rate
    # decays from the peak to exactly 0.0 at max_steps. Measured on compounds BERT
    # small seed 42 (job 187287), the last two logged values are 7.4074e-06 at step
    # 14,900 and 0.0 at 15,000.
    #
    # That is why this key exists. A run extended past its original max_steps cannot
    # keep a decaying schedule: HF has no separate decay length, so the schedule is
    # recomputed over the new max_steps and the continuation is a different run.
    # Setting "constant" (or "constant_with_warmup") removes the decay, which is what
    # makes an extension a continuation rather than a rewrite.
    #
    # Any value HF's SchedulerType accepts is passed through unchanged; nothing is
    # validated here, so a typo surfaces as HF's own error naming the valid names.
    lr_scheduler_type = None  # e.g. "constant"; None => HF default ("linear")
    # The id the packer wrote between documents. None falls back to the
    # tokenizer's sep_token_id, which is only right when the packer used it.
    boundary_token_id = None
    boundary_scan_rows = 2000
    reset_position_ids = True
    # Collapse detection (see models/bert/_mlm_diagnostics). Declared here so the
    # configurator accepts --degenerate_loss_threshold from the command line;
    # None keeps the detector inert, which is the behaviour every current config
    # already has.
    degenerate_loss_threshold = None
    # Consecutive evaluations above the threshold before stopping, and the number of
    # optimizer steps to let pass first. MLM plateaus at the degenerate level for
    # 1,500-2,750 steps before breaking out, so the grace period is what keeps a
    # healthy run alive; patience alone counts evaluations and means different step
    # counts at different log_interval values.
    degenerate_patience = 5
    degenerate_grace_steps = 5000
    warmup_steps = 200
    max_steps = 60000
    batch_size = 10

    gradient_accumulation_steps = 5 * 8
    per_device_eval_batch_size = 8
    log_interval = 100
    save_steps = 1000  # Default value, can be overridden in config
    # Training seed (base). Each config file overrides this via the configurator,
    # and since 2026-11-10 every config in the tree names 42 as well -- only the
    # variance arms name 1 and 17. Used in two places below, which together are
    # what makes the value take effect: set_seed(seed) right after the configurator
    # runs, which fixes the weights' initialisation, and seed= on TrainingArguments,
    # which is what transformers re-seeds from at the start of training and so fixes
    # the data order. A config that names a seed and gets another one is refused at
    # startup. HF Trainer's default is 42 — keeping that as the base, so a config
    # that names no seed runs at 42, and so does the GPT-2 path.
    seed = 42
    # -----------------------------------------------------------------------------
    config_keys = [k for k, v in globals().items() if not k.startswith("_") and isinstance(v, (int, float, bool, str))]
    # The same names *before* the configurator runs. run_manifest.json reports the
    # resolved value beside this, so "the run took the default" is written down
    # rather than inferred from the two happening to match. Snapshotted here
    # because a config file, an env var read inside one, and --key=value all
    # overwrite these globals in place, leaving no trace of what they replaced.
    config_defaults = {k: globals()[k] for k in config_keys}
    # Handle configurator path (support repo-root invocation and direct invocation)
    _this_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists(os.path.join(_this_dir, "configurator.py")):
        configurator_path = os.path.join(_this_dir, "configurator.py")
    elif os.path.exists("src/bert/configurator.py"):
        configurator_path = "src/bert/configurator.py"
    elif os.path.exists("bert/configurator.py"):
        configurator_path = "bert/configurator.py"
    else:
        configurator_path = "configurator.py"
    exec(open(configurator_path).read())  # overrides from command line or config file
    # One seed, and a config that asks for two is refused rather than ignored.
    #
    # transformers 4.45.1 stores data_seed on TrainingArguments and never reads it:
    # the training sampler is a plain RandomSampler, so the order is drawn from the
    # global RNG that set_seed(seed) fixed. A config declaring data_seed therefore
    # promises a separation between the weights' seed and the data's seed that no
    # code here delivers -- and because config_keys is snapshotted before this line,
    # the declaration would not even reach run_manifest.json. Fail loudly instead.
    _declared_data_seed = globals().get("data_seed")
    if _declared_data_seed is not None and int(_declared_data_seed) != int(seed):
        raise SystemExit(
            f"config declares data_seed={_declared_data_seed} beside seed={seed},"
            " but nothing reads data_seed: transformers 4.45.1 never consults it and"
            " the data order follows set_seed(seed). Drop data_seed from the config"
            " and set seed alone, or implement the separation before declaring it."
        )
    # Seed everything here, the moment the configurator has resolved the value and
    # before anything random has happened. The model is built further down, and
    # Trainer.__init__ does not exist yet, so its own set_seed(args.seed) call
    # (trainer.py:406) would land after the weights were already drawn: between
    # 2026-10-02 and 2026-10-30 nothing seeded the initialisation at all, and
    # before that the restored seed= still only reached it after construction.
    # transformers' set_seed covers random, numpy and torch (CPU and CUDA).
    set_seed(int(seed))
    print(f"🌱 seed {int(seed)} — weights initialisation and data order", flush=True)

    config = {k: globals()[k] for k in config_keys}  # will be useful for logging
    # The same filter again, now that the config file has run. What it adds are
    # names a config *introduced* rather than overrode -- expected_global_batch,
    # degenerate_baseline, the dataloader settings -- which sources cannot report
    # because there is no default to compare against. Kept out of `config` so
    # nothing that already reads it changes.
    config_introduced = {
        k: v
        for k, v in globals().items()
        if not k.startswith("_") and isinstance(v, (int, float, bool, str))
    }
    # -----------------------------------------------------------------------------

    if not ("meta_vocab_size" in vars() and "meta_vocab_size" in globals()):
        try:
            meta_vocab_size = (len(tokenizer) // 8 + 1) * 8
        except Exception as e:
            raise ImportError(
                "Please initialize the variable meta_vocab_size in the *_config.py file with the size of your vocabulary."
            ) from e

    if model_size == "small":
        model_config = BertConfig(vocab_size=meta_vocab_size, max_position_embeddings=max_length)
    elif model_size == "medium":
        # Note that this would be bert-large but the size is equivalent to gpt2-medium so we name it medium here as well
        model_config = BertConfig(
            vocab_size=meta_vocab_size,
            max_position_embeddings=max_length,
            hidden_size=1024,  # Dimensionality of the encoder layers and the pooler layer
            num_hidden_layers=24,  # Number of hidden layers in the Transformer encoder
            num_attention_heads=16,  # Number of attention heads
            intermediate_size=4096,  # Dimensionality of the "intermediate" (feed-forward) layer
        )
    elif model_size == "large":
        # Custom config to match the size of gpt2 large model.
        model_config = BertConfig(
            vocab_size=meta_vocab_size,
            max_position_embeddings=max_length,
            hidden_size=1152,  # Hidden layer size
            num_hidden_layers=36,  # Number of transformer layers
            num_attention_heads=18,  # Number of attention heads
            intermediate_size=4608,  # Size of intermediate (feed-forward) layer
        )
    elif model_size == "xl":
        # Custom config matching GPT-2 XL scale (n_embd=1600, n_layer=48,
        # n_head=25). hidden / num_attention_heads = 64 per head,
        # intermediate = 4 × hidden. ~1.5B params.
        model_config = BertConfig(
            vocab_size=meta_vocab_size,
            max_position_embeddings=max_length,
            hidden_size=1600,
            num_hidden_layers=48,
            num_attention_heads=25,
            intermediate_size=6400,
        )
    else:
        raise ValueError(
            f"model_size '{model_size}' is not supported. "
            "Choose: small, medium, large, xl"
        )

    # ``flash_attention = True`` asks for Flash Attention 2. It does NOT fall back:
    # transformers 4.45.1's BERT supports only "eager" and "sdpa"
    # (BERT_SELF_ATTENTION_CLASSES in modeling_bert.py) and does not set
    # ``_supports_flash_attn_2``, so building the model raises ValueError
    # ("does not support Flash Attention 2.0 yet"). No config sets it. Left
    # undeclared on purpose, so it cannot look like a working setting in a
    # manifest; the attention actually used is SDPA by default.
    if globals().get("flash_attention", False):
        model_config._attn_implementation = "flash_attention_2"

    # Determine whether fine-tune checkpoints already exist in model_path
    _has_finetune_ckpt = os.path.exists(model_path) and any(d.startswith("checkpoint-") for d in os.listdir(model_path))

    if _has_finetune_ckpt:
        # Trainer.train(resume_from_checkpoint=...) will load weights; just
        # need the architecture here.
        print(f"Fine-tune checkpoint found in {model_path} — will resume.")
        model = BertForMaskedLM(config=model_config)
    elif pretrain_model_path and os.path.exists(pretrain_model_path):
        # Load weights from pretraining checkpoint.
        # Find the latest checkpoint-N sub-directory if present.
        _ckpt_dirs = sorted(
            [d for d in os.listdir(pretrain_model_path) if d.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[1]),
        )
        _load_path = os.path.join(pretrain_model_path, _ckpt_dirs[-1]) if _ckpt_dirs else pretrain_model_path
        print(f"Loading pretraining weights from {_load_path}")
        model = BertForMaskedLM.from_pretrained(_load_path, config=model_config, ignore_mismatched_sizes=True)
    else:
        if pretrain_model_path:
            raise ValueError(
                f"pretrain_model_path={pretrain_model_path!r} is set but does not exist.\n"
                "Run pretraining first, or unset pretrain_model_path to train from scratch."
            )
        model = BertForMaskedLM(config=model_config)

    # Initialize wandb if enabled
    wandb_run = None
    if use_wandb:
        from datetime import datetime

        import wandb

        # Generate run name if not provided
        if wandb_run_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            wandb_run_name = f"bert-{model_size}-{timestamp}"

        # Determine dataset name from config
        dataset_name = config.get("dataset_name", "unknown")

        # Add metadata tags for experiment management
        tags = ["bert", "training", model_size, dataset_name]

        # Add experiment metadata to config
        experiment_config = {
            **config,
            "experiment_type": "training",
            "model_type": "bert",
            "dataset_type": dataset_name,
            "model_size": model_size,
        }

        # Initialize wandb
        wandb_run = wandb.init(  # type: ignore[attr-defined]
            project=wandb_project,
            entity=wandb_entity,
            name=wandb_run_name,
            config=experiment_config,
            tags=tags,
            resume="allow",  # Allow resuming if run exists
        )
        print(f"Wandb initialized: {wandb_run.url}")

    # Use custom data collator if defined in config, otherwise use the
    # ambiguity-aware default. The wrapper falls back to a plain
    # DataCollatorForLanguageModeling when no ambiguous tokens are configured
    # for the modality (compounds / rna / molecule_nat_lang).
    # Resolve the underlying tokenizer up front. Both the default-collator branch and
    # the document-masking wrap further down need it, and a config that supplies its
    # own data_collator otherwise never reaches this resolution.
    tokenizer_obj = globals().get("tokenizer", None)
    # If tokenizer is a wrapper class (like MoleculeNatLangTokenizer), extract the actual tokenizer
    if tokenizer_obj is not None and hasattr(tokenizer_obj, "tokenizer"):
        actual_tokenizer = tokenizer_obj.tokenizer
    else:
        actual_tokenizer = tokenizer_obj

    if "data_collator" in globals():
        print("Using custom data collator from config")
        # data_collator is already defined in the config file
    else:
        # Verify we have a valid tokenizer
        if actual_tokenizer is None:
            raise ValueError("No tokenizer found in config. Please define 'tokenizer' in your config file.")

        from molcrawl.models._collators import (
            ambiguous_tokens_for_modality,
            infer_modality_from_path,
            make_mlm_collator,
        )

        _modality = infer_modality_from_path(globals().get("dataset_dir")) \
            or infer_modality_from_path(globals().get("model_path"))
        _ambig = ambiguous_tokens_for_modality(_modality) if _modality else []
        print(
            f"Using {'AmbiguityAwareMLMCollator' if _ambig else 'DataCollatorForLanguageModeling'} "
            f"(modality={_modality!r}, ambiguous_tokens={_ambig})"
        )
        # Named rather than inlined so run_manifest.json can report the value
        # that was actually used. It is 0.2 here, not the HF default of 0.15.
        mlm_probability_effective = 0.2
        data_collator = make_mlm_collator(
            actual_tokenizer, ambiguous_tokens=_ambig,
            mlm_probability=mlm_probability_effective,
        )

    # Packed blocks concatenate multiple unrelated documents, and nothing stops a
    # masked token from attending across those boundaries. Confine attention to the
    # document a position belongs to. This MUST wrap whichever collator we ended up
    # with: a config that supplies its own data_collator (protein, …) previously
    # skipped masking entirely because this block lived inside the else branch above,
    # so the packed run silently collapsed.
    if bool(globals().get("document_masking", False)):
        from molcrawl.models._collators import DocumentMaskingCollator

        # Which id marks a boundary is a property of the packing, not of the
        # tokenizer. RNA separates cells with token 0 while its tokenizer
        # resolves sep_token_id to 25428, an id the data never contains: the
        # collator then found zero boundaries and passed the batch through
        # unchanged, with no error and no warning. A config that knows what its
        # packer wrote says so; the tokenizer stays the fallback.
        _boundary_id = globals().get("boundary_token_id")
        if _boundary_id is None:
            _boundary_id = getattr(actual_tokenizer, "sep_token_id", None)
            _boundary_from = "tokenizer.sep_token_id"
        else:
            _boundary_id = int(_boundary_id)
            _boundary_from = "config.boundary_token_id"
        if _boundary_id is None:
            raise ValueError(
                "document_masking=True needs a boundary id: set boundary_token_id "
                "in the config, or give the tokenizer a sep_token_id."
            )
        _sep_id = int(_boundary_id)
        print(f"Document boundary id {_sep_id} (from {_boundary_from})")
        # Counted once the data is loaded, below.
        _boundary_stats = None

        data_collator = DocumentMaskingCollator(
            data_collator,
            separator_id=_sep_id,
            reset_position_ids=bool(globals().get("reset_position_ids", True)),
        )
        print(f"Document masking on: attention confined per document (separator id {_sep_id})")

    # Evaluation masks at collate time from the global RNG, so every evaluation sees a
    # different draw of positions and two evaluations of one model differ by the draw as
    # well as by the model. On the molecule_nat_lang grid that draw was worth about as
    # much as the gap between two learning rates (2026-09-24 report, 2026-09-25 order
    # §2.4). Opt in per config: a run already in flight must not change what it measures.
    eval_data_collator = None
    if bool(globals().get("fixed_eval_mask", False)):
        from molcrawl.models._collators import FixedEvalMaskCollator

        _eval_mask_seed = int(globals().get("eval_mask_seed", 42))
        eval_data_collator = FixedEvalMaskCollator(data_collator, seed=_eval_mask_seed)
        print(f"Fixed evaluation mask on: seed {_eval_mask_seed}, evaluation only "
              "(training masks are untouched, so no gradient changes)")

    # Early stopping configuration
    # On by default -- kept so on 2026-11-16, with GPT-2 brought to the same default
    # (matsubara). Until LoggedMetricEarlyStopping it never fired; see
    # models/bert/_early_stopping. A config that must run its full schedule says
    # early_stopping = False.
    early_stopping = globals().get("early_stopping", True)  # Enable by default
    early_stopping_patience = globals().get("early_stopping_patience", 10)  # Default patience
    if early_stopping:
        print(f"⏰ Early stopping enabled with patience={early_stopping_patience}")
    else:
        print("⏰ Early stopping disabled")

    # Resolve compilation before building TrainingArguments. HF turns compilation
    # on whenever a backend (or mode) is set at all:
    #     if (torch_compile_mode is not None or torch_compile_backend is not None) \
    #             and not torch_compile: torch_compile = True
    # so passing `str(globals().get("torch_compile_backend", "inductor"))`
    # unconditionally -- as this did from 2026-06-25 -- always produced a non-None
    # string and forced compilation on. The `torch_compile=False` default below it
    # was dead, and BERT compiled with inductor on every run of every modality,
    # with no way to turn it off from a config.
    #
    # Keep the backend None unless compilation is actually asked for, so the
    # declared default is honoured and `torch_compile=True` remains the opt-in.
    _torch_compile = bool(torch_compile)
    _torch_compile_backend = torch_compile_backend or None
    if _torch_compile_backend is None and _torch_compile:
        _torch_compile_backend = "inductor"
    if _torch_compile_backend is not None:
        _torch_compile_backend = str(_torch_compile_backend)
    print(f"🛠️  torch.compile: {'ON (' + str(_torch_compile_backend) + ')' if _torch_compile else 'OFF'}")

    training_args = TrainingArguments(
        output_dir=model_path,  # output directory to where save model checkpoint
        logging_strategy="steps",  # log every `logging_steps`
        logging_steps=log_interval,  # log every 1000 steps
        eval_strategy="steps",  # evaluate each `logging_steps` steps
        eval_steps=log_interval,  # evaluate every log_interval steps
        overwrite_output_dir=True,
        max_steps=max_steps,  # number of training epochs, feel free to tweak
        per_device_train_batch_size=batch_size,  # the training batch size, put it as high as your GPU memory fits
        gradient_accumulation_steps=gradient_accumulation_steps,  # accumulating the gradients before updating the weights
        per_device_eval_batch_size=per_device_eval_batch_size,  # evaluation batch size
        save_steps=save_steps,  # Use save_steps from config
        warmup_steps=warmup_steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        # Training seed from config (per-config sequential value, boss directive
        # 2026-08-03). seed= is read by transformers: Trainer.__init__ and the start
        # of the training loop both call set_seed(args.seed) (trainer.py:406, :2010),
        # which is what fixes the data order. Dropping this line on 2026-10-02 left
        # args.seed at HF's default 42, so six runs asked for seed 1 or 17 and ran at
        # 42 (measured 2026-10-28 across 310 BERT runs).
        seed=seed,
        # data_seed= has no effect of its own in transformers 4.45.1 (see the refusal
        # above; trainer.py never reads it). It is passed so run_manifest.json records
        # the one seed under both names.
        data_seed=seed,
        # AdamW optimizer settings — production spec (2026-07-08):
        # betas = (0.9, 0.95) instead of HF default (0.9, 0.999).
        # 2026-08-06: made config-overridable while investigating the MLM stall.
        # beta2=0.95 comes from the GPT-2 side; MLM's own literature uses 0.999,
        # and a CPU A/B on 64 packed compounds blocks measured 0.815 (0.999) vs
        # 1.293 (0.95) after 400 steps at lr 1e-3. Default is unchanged so no
        # existing run's behaviour moves without an explicit config opt-in.
        adam_beta1=float(globals().get("adam_beta1", 0.9)),
        adam_beta2=float(globals().get("adam_beta2", 0.95)),
        # Config-overridable for the same reason adam_beta2 above is: molecule_nat_lang
        # xl diverges at every rate that trains in reasonable time and holds only at
        # rates that barely learn, and a tighter clip is one of the two things worth
        # trying against that. Default unchanged, so no existing run moves.
        max_grad_norm=float(globals().get("max_grad_norm", 1.0)),  # grad clip (production spec 1.0)
        report_to="none",  # Disable wandb integration to prevent artifact bloat
        # charter § 1.1 comparability rule: subsets are compared on the best-val
        # checkpoint, so load_best_model_at_end stays on independently of
        # early_stopping. That also shields the best-val checkpoint from
        # save_total_limit's FIFO eviction.
        # Boss GO 2026-07-24 (reply-0724-bestckpt-retention-flag.md).
        load_best_model_at_end=True,
        # Select on the metric we judge on. eval_loss averages over every position
        # including the ~10% whose answer is visible in the input, where loss falls
        # to ~0.22 whether or not the model has learned anything; eval_loss_mask is
        # the [MASK] positions alone. In the 21 genome BERT runs the two picked
        # different checkpoints in 9 of them.
        #
        # Downgraded to eval_loss further below if the breakdown turns out to be
        # unavailable -- HF raises KeyError when metric_for_best_model names a key
        # the eval metrics do not carry.
        metric_for_best_model=str(globals().get("metric_for_best_model") or judge_on),
        greater_is_better=False,  # Lower loss is better
        # Retention is handled by BestNCheckpointRetention (models/bert/_checkpoint_retention),
        # which keeps the best N by the metric we judge on plus the newest few.
        # save_total_limit would prune oldest-first alongside it, so it is off.
        # Set `checkpoint_retention = False` in a config to fall back to the old
        # FIFO behaviour.
        save_total_limit=(None if bool(globals().get("checkpoint_retention", True))
                          else int(globals().get("save_total_limit", 5))),
        # save_safetensors=True is the HF default; tied weights are restored
        # at resume time by molcrawl.core.utils.trainer_utils.install_tie_weights_on_resume.
        # Setting this to False would break resume from existing safetensors-only
        # checkpoints (HF Trainer 4.45 _load_from_checkpoint requires args.save_safetensors=True
        # to enter the safetensors load branch).
        save_safetensors=True,
        # Performance opt-ins (read from the per-config globals so existing
        # configs are unaffected; subset configs can flip these on individually).
        #   bf16=True                      : bf16 mixed precision on Hopper/Blackwell
        #   tf32=True                      : TF32 matmuls on Ampere+ (GB200/Blackwell)
        #   dataloader_num_workers=N       : multi-process input pipeline
        #   dataloader_pin_memory=True     : pinned CPU buffers for H2D transfer
        #   ddp_find_unused_parameters     : BERT uses every parameter each step,
        #                                    so leave False to skip the DDP scan.
        bf16=bool(bf16),
        tf32=bool(tf32),
        dataloader_num_workers=int(dataloader_num_workers),
        dataloader_pin_memory=bool(dataloader_pin_memory),
        ddp_find_unused_parameters=bool(globals().get("ddp_find_unused_parameters", False)),
        **({"ddp_timeout": int(globals()["ddp_timeout"])}
           if globals().get("ddp_timeout") else {}),
        # Passed only when the config asked for one, so every config that does not
        # mention it keeps HF's default and no existing run changes.
        **({"lr_scheduler_type": str(globals()["lr_scheduler_type"])}
           if globals().get("lr_scheduler_type") else {}),
        # XL-scale opt-ins (defaults preserve existing config behaviour):
        #   torch_compile=True               : inductor kernel fusion,
        #                                      ~20-40% speedup after warmup
        #   optim="adamw_torch_fused"        : fused CUDA AdamW kernel,
        #                                      ~10-20% optimizer step speedup
        #   dataloader_persistent_workers=T  : skip per-epoch worker
        #                                      respawn cost
        #   ddp_bucket_cap_mb=512            : larger AllReduce buckets
        #                                      (HF default 25 MB) → better
        #                                      8-GPU comms efficiency
        torch_compile=_torch_compile,
        torch_compile_backend=_torch_compile_backend,
        # Ground truth for tokens consumed. HF leaves this off by default, which
        # is why num_input_tokens_seen reads 0 in every run so far. Opt-in per
        # config until the forward-pass cost is measured.
        include_num_input_tokens_seen=bool(globals().get("include_num_input_tokens_seen", False)),
        optim=str(globals().get("optim", "adamw_torch")),
        dataloader_persistent_workers=bool(dataloader_persistent_workers),
        ddp_bucket_cap_mb=int(globals().get("ddp_bucket_cap_mb", 25)),
    )

    # The seed that will actually take effect, checked against the one the config
    # named. A mismatch is what went unnoticed for four weeks: TrainingArguments
    # silently keeps its default when the value is not passed, and the only place it
    # showed up afterwards was run_manifest.json, which records both names and was
    # read for the first time on 2026-10-28. Printed on every run, and fatal when it
    # disagrees, so the next such edit cannot reach a result.
    if int(training_args.seed) != int(seed):
        raise SystemExit(
            f"config asked for seed={seed} but TrainingArguments resolved to"
            f" seed={training_args.seed}: transformers would seed the data order from"
            " its own value. Pass seed= through to TrainingArguments."
        )
    print(f"🌱 TrainingArguments.seed {training_args.seed}"
          f" (data_seed {training_args.data_seed}, unread by transformers 4.45.1)",
          flush=True)

    # A run whose effective global batch is not the one the schedule was derived
    # from is not the model it claims to be, and cannot be compared with the rest
    # of its ladder. Under HF the effective batch is
    # per_device x grad_accum x world_size, so it moves with the GPU count, and
    # GPUs are asked for with --gpus=N while the scheduler decides the placement:
    # a request for 4 can arrive as 2 nodes with 2 each, and the launchers here
    # hard-code --nproc_per_node with --standalone and no MASTER_ADDR, so they
    # would drive one node and half the batch.
    #
    # placement.world_size_matches_allocation records that after the fact, which
    # is the right treatment for it -- an allocation that disagrees with the world
    # can be deliberate, and a run that says so can be re-labelled later. This is
    # the other half and a different kind of event: the batch itself is not what
    # the config declared, so the run is not usable as that generation of the
    # model at all. Failing at startup costs nothing; finding out afterwards costs
    # up to the time limit.
    #
    # Only checked when the config states the number, so configs that have not
    # declared one are unaffected. A declared config run on a different GPU count
    # on purpose -- a smoke test on one card -- passes the intended value at launch
    # (--expected_global_batch=640), which keeps the deviation explicit and lands it
    # in the manifest rather than being waved through by a silent default.
    _declared = globals().get("expected_global_batch")
    if _declared is not None:
        _actual = (
            training_args.per_device_train_batch_size
            * training_args.gradient_accumulation_steps
            * training_args.world_size
        )
        if int(_declared) != _actual:
            raise SystemExit(
                f"effective global batch is {_actual}"
                f" ({training_args.per_device_train_batch_size}"
                f" x {training_args.gradient_accumulation_steps}"
                f" x world_size {training_args.world_size}),"
                f" but the config declares expected_global_batch={int(_declared)}."
                " The schedule was derived from the declared value, so this run"
                " would not be comparable with the rest of its ladder."
                " Check the launcher's --nproc_per_node against the allocation,"
                " or update the config if the change is intended."
            )
        print(f"✅ effective global batch {_actual} matches the declared"
              f" expected_global_batch")

    # Check if we should use custom dataset loading (for RNA data)
    if "use_custom_rna_dataset" in globals() and use_custom_rna_dataset:
        print("🧬 Using custom RNA dataset loader")

        # Get vocab file path if available
        vocab_file_path = globals().get("rna_vocab_file", None)

        # Load training and test datasets using custom loader
        train_data_loader = RNADatasetForBERT(dataset_dir, split="train", vocab_file=vocab_file_path, test_size=0.1)
        test_data_loader = RNADatasetForBERT(dataset_dir, split="test", vocab_file=vocab_file_path, test_size=0.1)

        train_dataset = train_data_loader.get_dataset()
        test_dataset = test_data_loader.get_dataset()

        test_dataset = subsample_eval_split(test_dataset, eval_subset_random, eval_subset_seed)
    else:
        print("📂 Using standard HuggingFace dataset loading")
        from pathlib import Path

        dataset_path = Path(dataset_dir)

        # Split used for eval → best-checkpoint selection. ``valid`` by default so
        # ``test`` stays held out for final reporting; override per config with
        # ``eval_split_name`` when a run must evaluate on something else.
        eval_split_name = str(globals().get("eval_split_name", DEFAULT_EVAL_SPLIT))

        # Try new multi-dataset loader first (for compounds)
        train_dataset = None
        test_dataset = None

        try:
            # Check if this is a compounds dataset by looking at the parent directory structure
            if "compounds" in str(dataset_path):
                from molcrawl.data.compounds.dataset.multi_loader import MultiDatasetLoader

                # Determine compounds directory
                compounds_dir = dataset_path
                if dataset_path.name in [
                    "train",
                    "test",
                    "valid",
                    "train.arrow",
                    "test.arrow",
                    "valid.arrow",
                ]:
                    compounds_dir = dataset_path.parent

                loader = MultiDatasetLoader(compounds_dir)
                available = loader.get_available_datasets()

                if available:
                    print(f"📊 Found {len(available)} available compound datasets: {[d.value for d in available]}")

                    # Load and combine all available datasets
                    dataset_dict = loader.load_datasets(combine=True)

                    train_dataset = dataset_dict.get("train")
                    eval_split = resolve_eval_split(dataset_dict.keys(), eval_split_name)
                    test_dataset = dataset_dict.get(eval_split) if eval_split else None
                    if eval_split:
                        print(f"📏 Eval split (best-checkpoint selection): {eval_split}")

                    if train_dataset and test_dataset:
                        print(f"✓ Loaded combined datasets: train={len(train_dataset)}, test={len(test_dataset)}")
                    else:
                        print("⚠ Multi-loader succeeded but missing splits, falling back to legacy loader")
                        train_dataset = None
                        test_dataset = None
        except Exception as e:
            print(f"⚠ Multi-loader failed ({e}), falling back to legacy single-dataset loader")

        # Legacy loader (if multi-loader failed or not applicable)
        if train_dataset is None or test_dataset is None:
            # Try to load from arrow format (with .arrow suffix)
            train_arrow = dataset_path / "train.arrow"
            test_arrow = dataset_path / "test.arrow"
            valid_arrow = dataset_path / "valid.arrow"

            if train_arrow.exists():
                print(f"Loading from arrow format: {train_arrow}")
                train_dataset = load_from_disk(str(train_arrow))
                arrow_by_split = {"valid": valid_arrow, "test": test_arrow}
                present = [name for name, path in arrow_by_split.items() if path.exists()]
                eval_split = resolve_eval_split(present, eval_split_name)
                if eval_split is None:
                    raise FileNotFoundError(f"No valid or test split found in {dataset_path}")
                print(f"📏 Eval split (best-checkpoint selection): {eval_split}")
                test_dataset = load_from_disk(str(arrow_by_split[eval_split]))
            else:
                # Fall back to standard format
                dataset = load_from_disk(dataset_dir)
                train_dataset = dataset["train"]
                eval_split = resolve_eval_split(dataset.keys(), eval_split_name)
                if eval_split is None:
                    raise FileNotFoundError(f"No valid or test split found in {dataset_dir}")
                print(f"📏 Eval split (best-checkpoint selection): {eval_split}")
                test_dataset = dataset[eval_split]

        test_dataset = subsample_eval_split(test_dataset, eval_subset_random, eval_subset_seed)

    # Apply preprocessing for RNA data if using custom dataset
    if "use_custom_rna_dataset" in globals() and globals().get("use_custom_rna_dataset", False):
        print("🧬 Applying RNA-specific preprocessing...")

        def preprocess_rna_for_bert(examples):
            """Convert RNA token data to BERT format"""
            input_ids = []
            attention_masks = []

            for tokens in examples["token"]:
                # Ensure tokens is a list
                if not isinstance(tokens, list):
                    tokens = tokens.tolist() if hasattr(tokens, "tolist") else [tokens]

                # Truncate or pad to max_length
                if len(tokens) > max_length - 2:  # -2 for [CLS] and [SEP]
                    tokens = tokens[: max_length - 2]

                # Add [CLS] at beginning and [SEP] at end (using token IDs)
                # Note: These should be actual token IDs from vocabulary
                cls_token_id = 1  # Assuming CLS token ID
                sep_token_id = 2  # Assuming SEP token ID

                input_id = [cls_token_id] + tokens + [sep_token_id]
                attention_mask = [1] * len(input_id)

                # Pad to max_length
                while len(input_id) < max_length:
                    input_id.append(0)  # PAD token ID
                    attention_mask.append(0)

                input_ids.append(input_id)
                attention_masks.append(attention_mask)

            return {"input_ids": input_ids, "attention_mask": attention_masks}

        print("🔄 Mapping preprocessing function to datasets...")
        # Use parallel preprocessing when configured
        preprocess_num_proc: int = int(globals().get("preprocess_num_proc", 1))
        train_dataset = train_dataset.map(
            preprocess_rna_for_bert,
            batched=True,
            remove_columns=train_dataset.column_names,
            num_proc=preprocess_num_proc,
        )
        test_dataset = test_dataset.map(
            preprocess_rna_for_bert,
            batched=True,
            remove_columns=test_dataset.column_names,
            num_proc=preprocess_num_proc,
        )

        print("✅ RNA preprocessing completed.")
        print("Train dataset columns after preprocessing:", train_dataset.column_names)
        print("Test dataset columns after preprocessing:", test_dataset.column_names)

        # Verify format
        sample = train_dataset[0]
        print("Sample keys:", list(sample.keys()))
        print(f"Sample input_ids length: {len(sample['input_ids'])}")
        print(f"Sample attention_mask length: {len(sample['attention_mask'])}")

    # Apply preprocessing function if it exists in config (for non-RNA datasets)
    elif "preprocess_function" in globals() and callable(globals()["preprocess_function"]):
        print("Applying preprocessing function to add attention_mask...")
        # Use parallel preprocessing when configured
        preprocess_num_proc = int(globals().get("preprocess_num_proc", 1))
        train_dataset = train_dataset.map(globals()["preprocess_function"], batched=True, num_proc=preprocess_num_proc)
        test_dataset = test_dataset.map(globals()["preprocess_function"], batched=True, num_proc=preprocess_num_proc)
        print("Preprocessing completed.")
        print("Train dataset columns after preprocessing:", train_dataset.column_names)
        print("Test dataset columns after preprocessing:", test_dataset.column_names)

        # Verify attention_mask was added
        sample = train_dataset[0]
        print("Sample keys:", list(sample.keys()))
        if "attention_mask" in sample:
            print("✓ attention_mask successfully added")
        else:
            print("✗ attention_mask not found after preprocessing")
    else:
        print("No preprocessing function found or not callable.")

    # Configure callbacks
    callbacks = []
    if early_stopping:
        # Not HF's EarlyStoppingCallback: it reads the metric in on_evaluate, before
        # MlmBreakdownMixin has added eval_loss_mask, and so never stopped a run
        # (job 355167). See models/bert/_early_stopping.
        from molcrawl.models.bert._early_stopping import LoggedMetricEarlyStopping

        callbacks.append(LoggedMetricEarlyStopping(early_stopping_patience=early_stopping_patience))
        print(f"📋 Added LoggedMetricEarlyStopping (patience={early_stopping_patience})")

    # HF Trainer's default get_decay_parameter_names excludes bias and LayerNorm
    # from the weight-decay group but INCLUDES nn.Embedding.weight (word_embeddings,
    # position_embeddings, token_type_embeddings for BERT). Production spec (2026-07-08)
    # requires weight decay be applied to 2D matmul weights only — bias, LayerNorm
    # and embeddings all get wd=0. Subclass Trainer to also drop embedding names.
    import torch as _torch

    # Split the MLM eval by position type (investigation of 2026-08-06). A single
    # eval_loss is diluted by the 10% of positions whose answer is visible in the
    # input, which hid a run that had learned no context at all. Judge on
    # eval_loss_mask instead.
    from molcrawl.models.bert._mlm_diagnostics import (
        CollapseDetectionCallback,
        MlmBreakdownMixin,
    )

    class _WeightDecayNoEmbedTrainer(MlmBreakdownMixin, Trainer):
        """Trainer that additionally excludes nn.Embedding.weight from weight decay."""

        def get_eval_dataloader(self, eval_dataset=None):
            """Build the evaluation loader with the fixed-mask collator, if there is one.

            Swapping the attribute around the call is what keeps training out of it:
            Trainer reads self.data_collator when it builds either loader, and the
            training loader is built from the unwrapped one.
            """
            fixed = getattr(self, "eval_data_collator", None)
            if fixed is None:
                return super().get_eval_dataloader(eval_dataset)
            training_collator = self.data_collator
            self.data_collator = fixed
            try:
                return super().get_eval_dataloader(eval_dataset)
            finally:
                self.data_collator = training_collator

        def get_decay_parameter_names(self, model):
            names = super().get_decay_parameter_names(model)
            embedding_names = set()
            for module_name, module in model.named_modules():
                if isinstance(module, _torch.nn.Embedding):
                    for pn, _ in module.named_parameters(recurse=False):
                        embedding_names.add(f"{module_name}.{pn}" if module_name else pn)
            return [n for n in names if n not in embedding_names]

    # A collapsed run never recovers, so stop it once detected. The threshold is
    # modality-specific (2.395 for compounds packed); stopping only engages when a
    # config sets ``degenerate_loss_threshold``.
    _degenerate_threshold = globals().get("degenerate_loss_threshold", None)
    callbacks.append(
        CollapseDetectionCallback(
            degenerate_threshold=_degenerate_threshold,
            patience=int(globals().get("degenerate_patience", 5)),
            grace_steps=int(globals().get("degenerate_grace_steps", 5000)),
        )
    )
    if _degenerate_threshold:
        print(
            f"Collapse detection on: stop once eval_loss_mask stays above "
            f"{_degenerate_threshold}"
        )

    if bool(globals().get("checkpoint_retention", True)):
        from molcrawl.models.bert._checkpoint_retention import BestNCheckpointRetention

        _keep_best = int(globals().get("checkpoint_keep_best", 10))
        _keep_latest = int(globals().get("checkpoint_keep_latest", 1))
        _rank_on = str(globals().get("checkpoint_metric") or judge_on)
        callbacks.append(
            BestNCheckpointRetention(
                metric=_rank_on, keep_best=_keep_best, keep_latest=_keep_latest,
            )
        )
        print(f"📦 Checkpoint retention: best {_keep_best} by {_rank_on} + newest {_keep_latest}")
        # A checkpoint can only be ranked if its step also carried an eval, which
        # holds whenever save_steps is a multiple of the eval interval -- not only
        # when they are equal. Every config in the repo satisfies that today
        # (100/1000, 50/100, 100/5000); warn on the case that actually breaks.
        if log_interval <= 0 or save_steps % log_interval != 0:
            print(f"⚠️  save_steps={save_steps} is not a multiple of the eval interval "
                  f"{log_interval}. Saved checkpoints that miss an eval cannot be ranked "
                  f"and are only held by keep_latest.")

    # An eval point reads a fixed EVAL_SUBSET_ROWS rows however it is batched, so a
    # per_device_eval_batch_size well below the training micro-batch buys nothing and
    # costs wall time in proportion. genome ran 160 for training and 8 for evaluation:
    # 8.08 s per eval against a 0.40 s training step, which is 16.3 % of the run at
    # eval_interval=100, and the interval was widened to 1,000 to pay for it (4972a37).
    # The shapes drift apart because raising the training micro-batch is a throughput
    # change and the eval line sits elsewhere in the file. Matching them is safe:
    # evaluation runs two no_grad forwards per batch (HF's own, and the breakdown in
    # _mlm_diagnostics), and two of those peak below the one forward+backward training
    # already does at that width.
    if per_device_eval_batch_size * 2 <= batch_size:
        print(f"⚠️  per_device_eval_batch_size={per_device_eval_batch_size} against a "
              f"training micro-batch of {batch_size}. Evaluation reads the same "
              f"{EVAL_SUBSET_ROWS:,} rows either way, so this only makes each eval point "
              f"slower -- about {batch_size / per_device_eval_batch_size:.0f}x here.")

    # The checkpoint we report and the checkpoint downstream evaluation reads are
    # the same only when the minimum lands on a save step. Evaluating every 100
    # steps and saving every 1,000 makes that the exception. Opt-in, because it
    # changes which checkpoints a run writes.
    if int(stop_at_step) > 0:
        if int(stop_at_step) >= int(max_steps):
            raise SystemExit(
                f"stop_at_step={stop_at_step} is not before max_steps={max_steps}; "
                "max_steps already ends the run there. Set stop_at_step below max_steps "
                "or leave it at 0."
            )
        from molcrawl.models.bert._stop_at_step import StopAtStep

        callbacks.append(StopAtStep(int(stop_at_step)))
        print(f"⏹️  stop_at_step: training ends at step {int(stop_at_step)}; "
              f"the schedule still runs over max_steps={int(max_steps)}")

    if bool(globals().get("save_on_improve", False)):
        from molcrawl.models.bert._save_on_improve import SaveOnMetricImprovement

        _improve_on = str(globals().get("save_on_improve_metric") or judge_on)
        # Stop only on a name this config chose. eval_loss_mask is computed for every
        # BERT run and reaches on_log, so the default cannot go missing; a typed name
        # can, and the callback would then never fire with nothing in the log to say so.
        _require_improve_metric = _improve_on != "eval_loss_mask"
        callbacks.append(SaveOnMetricImprovement(
            metric=_improve_on, require_metric=_require_improve_metric))
        print(f"💾 Save-on-improve: an extra checkpoint whenever {_improve_on} reaches a new best")
        if _require_improve_metric:
            print(f"   {_improve_on} is named by this config, not the default; the run stops "
                  f"if it has not arrived after two evaluations")

    # An id that never appears turns document masking into a no-op. That is how
    # it went unnoticed on protein, on molecule_nat_lang and on RNA: the collator
    # found zero boundaries and passed the batch through, with no error and no
    # warning, and the run looked normal. Checked here rather than left to the
    # first batch, because a rare boundary can miss a single batch by chance.
    if bool(globals().get("document_masking", False)):
        _boundary_stats = _scan_boundary_id(
            train_dataset, _sep_id,
            n_rows=int(globals().get("boundary_scan_rows", 2000)),
        )
        print(
            f"Boundary scan: id {_sep_id} occurs {_boundary_stats['count']:,} times in "
            f"{_boundary_stats['positions']:,} positions ({_boundary_stats['rate']:.4%}), "
            f"{_boundary_stats['per_block']:.2f} per block over "
            f"{_boundary_stats['rows']:,} rows"
        )
        if _boundary_stats["count"] == 0:
            raise SystemExit(
                f"document_masking=True but id {_sep_id} does not occur in "
                f"{_boundary_stats['rows']:,} sampled rows. Document masking would "
                "be a no-op and the run would look normal. Check what the packer "
                "wrote between documents, and set boundary_token_id to it."
            )

    if bool(eval_only):
        from molcrawl.models.bert import _eval_only as _evalonly

        _evalonly.guard(str(eval_only_checkpoint), model_path,
                        bool(globals().get("fixed_eval_mask", False)))
        # Every callback here acts on training: retention and save-on-improve write
        # checkpoints, collapse detection and early stopping end the run, stop_at_step
        # counts steps. An evaluation outside training would fire them against a step
        # count of zero, and the save paths would write into this measurement's output
        # directory as if it were a run.
        if callbacks:
            print(f"eval-only: {len(callbacks)} training callback(s) not installed")
        callbacks = []

    trainer = _WeightDecayNoEmbedTrainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        callbacks=callbacks if callbacks else None,
    )
    trainer.eval_data_collator = eval_data_collator

    # The breakdown needs the [MASK] id; without it the extra metrics are skipped.
    # actual_tokenizer is absent when a config brings its own collator, so fall
    # back to the config's tokenizer and then to its inner tokenizer.
    _tok_for_mask = globals().get("actual_tokenizer") or globals().get("tokenizer")
    if _tok_for_mask is not None and not hasattr(_tok_for_mask, "mask_token_id"):
        _tok_for_mask = getattr(_tok_for_mask, "tokenizer", None)
    trainer.mlm_mask_token_id = getattr(_tok_for_mask, "mask_token_id", None)
    if trainer.mlm_mask_token_id is None:
        print("WARNING: no mask_token_id found — the eval breakdown (eval_loss_mask) is disabled")
        # Without the breakdown those keys never reach the eval metrics, and HF
        # raises KeyError at the first save. Fall back rather than fail.
        if training_args.metric_for_best_model in ("eval_loss_mask", "eval_loss_copy", "eval_loss_random"):
            print(f"   metric_for_best_model={training_args.metric_for_best_model} is unavailable; "
                  f"falling back to eval_loss")
            training_args.metric_for_best_model = "eval_loss"
        for _cb in (callbacks or []):
            if getattr(_cb, "metric", None) in ("eval_loss_mask", "eval_loss_copy", "eval_loss_random"):
                _cb.metric = "eval_loss"

    # Resume from checkpoint by default if available
    # Check if checkpoints exist in output directory
    resume_checkpoint = None
    if os.path.exists(model_path):
        checkpoints = [d for d in os.listdir(model_path) if d.startswith("checkpoint-")]
        if checkpoints:
            # Find the latest checkpoint
            checkpoints.sort(key=lambda x: int(x.split("-")[1]))
            latest_checkpoint = os.path.join(model_path, checkpoints[-1])
            resume_checkpoint = latest_checkpoint
            print(f"✅ Found {len(checkpoints)} checkpoint(s) in {model_path}")
            print(f"   Resuming training from: {latest_checkpoint}")
        else:
            print(f"ℹ️  No checkpoints found in {model_path}")
            print("   Starting training from scratch...")
    else:
        print(f"ℹ️  Output directory {model_path} does not exist")
        print("   Starting training from scratch...")

    # model_path defaults to a location derived from LEARNING_SOURCE_DIR, so a
    # run that does not override it writes checkpoints into the corpus it reads.
    # Checked before training rather than at the first save.
    from molcrawl.core.output_guard import assert_output_dir

    assert_output_dir(model_path, what="model_path")

    # The window length is baked into the arrow features, so a config aimed at a
    # dataset built for another length does not fail -- it trains with position
    # embeddings that do not line up with the rows. Compare the two before the
    # first step rather than discovering it in the loss.
    _row_len = len(train_dataset[0]["input_ids"])
    if _row_len != max_length:
        raise ValueError(
            f"max_length does not match the data.\n"
            f"  config max_length : {max_length}\n"
            f"  arrow row length  : {_row_len}\n"
            f"  dataset           : {globals().get('dataset_dir')}\n"
            f"Point LEARNING_SOURCE_DIR at a build of the same length."
        )


    # One human-readable file per run recording what the run actually is. The
    # batch composition and the selection metric otherwise live only in
    # training_args.bin (a pickle), and the data provenance, masking and eval
    # subset live only in the config that produced the run.
    try:
        from molcrawl.models.bert._run_manifest import dirty_tree_warning, write_manifest

        _resumed_step = (
            int(os.path.basename(resume_checkpoint).split("-")[1]) if resume_checkpoint else None
        )
        _threshold = globals().get("degenerate_loss_threshold", None)
        _manifest = write_manifest(
            model_path,
            training_args,
            config={
                "max_steps_source": globals().get("max_steps_source", "config-derived"),
                "expected_global_batch": globals().get("expected_global_batch"),
                "epochs_planned": globals().get("_N_EPOCH"),
                "retention": (
                    {
                        "mode": "best-n-plus-latest",
                        "metric": str(globals().get("checkpoint_metric") or globals().get("judge_on", "eval_loss_mask")),
                        "keep_best": int(globals().get("checkpoint_keep_best", 10)),
                        "keep_latest": int(globals().get("checkpoint_keep_latest", 1)),
                    }
                    if bool(globals().get("checkpoint_retention", True))
                    else {"mode": "save_total_limit-fifo"}
                ),
                "collapse_detection": {
                    "degenerate_loss_threshold": _threshold,
                    "degenerate_patience": int(globals().get("degenerate_patience", 5)),
                    "degenerate_grace_steps": int(globals().get("degenerate_grace_steps", 5000)),
                    "enabled": bool(_threshold),
                },
            },
            data={
                "dataset_dir": globals().get("dataset_dir"),
                "rows": {"train": len(train_dataset), "eval": len(test_dataset)},
                # The arrow row count, not dataset_info.json -- those disagree on
                # this tree by 100,000 rows on train and by orders of magnitude on
                # valid/test.
                "rows_from": "arrow (len of the loaded split)",
                "learning_source_dir": os.environ.get("LEARNING_SOURCE_DIR"),
                "staged_to_local_nvme": os.environ.get("LEARNING_SOURCE_DIR", "").startswith("/tmp"),
            },
            objective={
                "task": "mlm",
                "mlm_probability": globals().get("mlm_probability_effective"),
                "collator": type(data_collator).__name__,
                "seq_len": globals().get("max_length"),
                "vocab_size": globals().get("vocab_size"),
                # Which id marks a boundary is not a detail. RNA packs cells into
                # 1,024-token blocks separated by token 0 -- the same id as its
                # pad -- while document masking keys on sep_token_id, which the
                # tokenizer resolves to 25428, a value the data never contains.
                # That mismatch lived only in the prep script and the tokenizer.
                # _tok_for_mask, not actual_tokenizer: a config that brings its
                # own collator never sets the latter, and the manifest write is
                # wrapped, so a NameError here would degrade to "could not write"
                # rather than to a missing field.
                "document_boundary": (
                    {"id": _sep_id, "from": _boundary_from, **_boundary_stats}
                    if bool(globals().get("document_masking", False))
                    else None
                ),
                "sep_token_id": getattr(_tok_for_mask, "sep_token_id", None),
                "pad_token_id": getattr(_tok_for_mask, "pad_token_id", None),
                "mask_token_id": getattr(_tok_for_mask, "mask_token_id", None),
                "cls_token_id": getattr(_tok_for_mask, "cls_token_id", None),
            },
            evaluation={
                "rows": len(test_dataset),
                "subset_random": bool(globals().get("eval_subset_random", False)),
                "subset_seed": globals().get("eval_subset_seed"),
                # Whether the masked positions are the same at every evaluation. A run
                # with this on is not measuring the same thing as one without it.
                "fixed_mask": {
                    "enabled": bool(globals().get("fixed_eval_mask", False)),
                    "seed": (int(globals().get("eval_mask_seed", 42))
                             if bool(globals().get("fixed_eval_mask", False)) else None),
                    "applies_to": "evaluation only; training masks unchanged",
                },
                "metrics": ["eval_loss", "eval_loss_mask", "eval_loss_copy", "eval_loss_random"],
                "judge_on": str(globals().get("judge_on", "eval_loss_mask")),
                "degenerate_baseline": globals().get("degenerate_baseline"),
                "seq_len": globals().get("max_length"),
            },
            # The whole globals snapshot, after the configurator and before it.
            # sources is derived from the pair: the curated `config` above cannot
            # say whether a value was chosen or inherited.
            resolved=config,
            defaults=config_defaults,
            introduced=config_introduced,
            configurator_path=configurator_path,
            resumed_from_step=_resumed_step,
        )
        print(f"📝 Wrote {model_path}/run_manifest.json")
        _dirty = dirty_tree_warning(_manifest["run"]["git"])
        if _dirty:
            print(f"⚠️  {_dirty}")

        # Echo the measured values into the log as well. HF writes its own
        # "***** Running training *****" banner carrying most of them, but at
        # logger.info while transformers defaults to WARNING, so across 855 job
        # logs on this tree it appears zero times -- the numbers were never
        # recoverable from a finished run. Turning INFO on globally would get
        # this block by changing the log volume of every running job, so
        # they are printed here instead. The manifest is the record; this is so
        # a run that fails before writing one still says what it was.
        _b, _p = _manifest["batch"], _manifest["placement"]
        print("=== measured at run time (not read from the config) ===")
        print(f"    nodes / nodelist        : {_p['nodes']} / {_p['nodelist']}")
        print(f"    GPUs allocated          : {_p['gpus_allocated']}"
              f" (this node: {_p['gpus_on_this_node']})")
        print(f"    world_size (seen)       : {_b['world_size']}")
        print(f"    per_device x grad_accum : {_b['per_device_train_batch_size']}"
              f" x {_b['gradient_accumulation_steps']}")
        print(f"    effective global batch  : {_b['effective_global_batch']}")
        print(f"    tokens per step         : {_b['tokens_per_step']}")
        print(f"    train rows read         : {len(train_dataset)}")
        print(f"    max_steps               : {_manifest['schedule']['max_steps']}")
        if _p["world_size_matches_allocation"] is False:
            # The processes are not driving every GPU the job is being charged
            # for, so the effective batch is not what the schedule was derived
            # from. Loud, but not fatal: killing a run over a launcher flag would
            # be worse than letting it finish with the mismatch on the record.
            print(f"⚠️  world_size {_b['world_size']} does not match the"
                  f" {_p['gpus_allocated']} GPUs allocated: the effective batch is"
                  f" {_b['effective_global_batch']}, not"
                  f" {_b['per_device_train_batch_size'] * _b['gradient_accumulation_steps'] * _p['gpus_allocated']}."
                  " Check the launcher's --nproc_per_node against the allocation.")
    except Exception as _e:  # never let bookkeeping stop a run
        print(f"⚠️  Could not write run_manifest.json: {_e}")

    # Train with or without checkpoint
    # If resume_checkpoint is None, training starts from scratch
    # If resume_checkpoint is provided, training resumes from that checkpoint
    from molcrawl.core.utils.trainer_utils import install_tie_weights_on_resume
    install_tie_weights_on_resume(trainer)
    # GPU utilization, power and temperature for as long as train() runs (issue #462).
    from molcrawl.core.gpu_monitor import install_on_trainer
    install_on_trainer(trainer, seq_len=max_length)
    if bool(eval_only):
        # One evaluation of one checkpoint, and then out. The conditions go into the
        # record with the number: the fixed mask only repeats while the rows are
        # grouped the same way, so the evaluation micro-batch and the process count
        # are part of the measurement.
        _out = str(eval_only_out) or os.path.join(
            model_path,
            f"eval_only-{os.path.basename(os.path.normpath(str(eval_only_checkpoint)))}.json")
        _where = _evalonly.conditions(
            checkpoint=str(eval_only_checkpoint),
            eval_batch=int(per_device_eval_batch_size),
            world_size=int(os.environ.get("WORLD_SIZE", 1)),
            subset_rows=EVAL_SUBSET_ROWS,
            subset_random=bool(eval_subset_random),
            subset_seed=int(eval_subset_seed),
            mask_seed=int(globals().get("eval_mask_seed", 42)),
            # Absent when a config brings its own collator, as the manifest block
            # also assumes; the record then says so rather than raising here.
            mask_rate=globals().get("mlm_probability_effective") or 0.0,
            judged_on=str(globals().get("metric_for_best_model") or judge_on),
        )
        _evalonly.score(trainer, str(eval_only_checkpoint), _where, _out)
        if wandb_run is not None:
            wandb_run.finish()
        raise SystemExit(0)
    try:
        trainer.train(resume_from_checkpoint=resume_checkpoint)
    except Exception as e:
        _action = resume_failure_action(e, resume_checkpoint, pretrain_model_path)
        if _action != "reraise":
            print(f"⚠️  Failed to resume from checkpoint: {e}")
            # Re-initialise the model with pretrain weights and restart fine-tuning.
            # A fine-tune is cheap and the pretrained weights are the asset, so a
            # fine-tune checkpoint that will not load is worth starting over from them.
            if _action == "restart_finetune":
                _ckpt_dirs = sorted(
                    [d for d in os.listdir(pretrain_model_path) if d.startswith("checkpoint-")],
                    key=lambda x: int(x.split("-")[1]),
                )
                _load_path = os.path.join(pretrain_model_path, _ckpt_dirs[-1]) if _ckpt_dirs else pretrain_model_path
                print(f"   Reloading pretrain weights from {_load_path} and restarting fine-tuning...")
                trainer.model = BertForMaskedLM.from_pretrained(_load_path, config=model_config, ignore_mismatched_sizes=True)
                trainer.train(resume_from_checkpoint=None)
            else:
                # Pretraining. There are no weights to fall back to, so the restart
                # this used to do began from random ones and silently discarded every
                # step the checkpoint held. A run cut by the time limit and continued
                # is the ordinary case for the larger sizes -- compounds BERT xl runs
                # about 100 hours against a 96-hour limit -- and such a run would
                # finish, report, and look complete while being a different run that
                # started over. Stop instead, and say what to do.
                # The step comes from the checkpoint's own name rather than from
                # _resumed_step, which is assigned inside the manifest block and so
                # may not exist here -- reading it would raise NameError and hide the
                # error this message is about.
                _ckpt_step = os.path.basename(str(resume_checkpoint)).split("-")[-1]
                raise RuntimeError(
                    f"Failed to resume pretraining from {resume_checkpoint}.\n"
                    f"  original error: {type(e).__name__}: {e}\n"
                    f"Not restarting from scratch: that would discard the {_ckpt_step} "
                    "steps this checkpoint holds and train randomly initialised weights "
                    "under the same name, which reads as a completed run.\n"
                    "Either repair or remove the unreadable checkpoint and continue from "
                    "an earlier one, or move the directory aside to start a genuinely "
                    "fresh run."
                ) from e
        else:
            raise
    finally:
        # Finish wandb run
        if wandb_run is not None:
            wandb_run.finish()
            print("Wandb run finished.")
