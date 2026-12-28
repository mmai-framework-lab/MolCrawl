# Pretraining config index

[日本語](README.ja.md)

Which config under this directory was launched on which day, and what it is.

**Generated** by `scripts/pretrain_config_index.py` (run through
`workflows/pretrain-config-index.sbatch`); do not edit by hand -- rerun it.

How each column is obtained:

- **Description**: the first line of the config's own header comment or docstring.
- **Added**: the date the file first appeared in git history (a renamed file counts from its rename).
- **Launched on**: the Slurm submit dates (JST) of the jobs that loaded the config. A job counts
  when its stdout log has the entry point's `Overriding config with <config>` (or the grid
  scripts' `config: <config>`) line; when the log no longer exists, the config path in the
  job's submit line is used instead. Resubmitted segments of one run each count, so one run
  can span several dates. Four dates or more are written as first … last (number of days).
- **Jobs**: training jobs that ran / training jobs submitted (a job cancelled while pending did not run).
- **GPU-h**: elapsed time x allocated GPUs, summed over the training jobs.
- **Other uses**: jobs that loaded the config without training on it -- re-evaluation, loss floors
  and baselines, audits, formatting passes. They are not counted in the three columns before it.

One row is one file, not one run. Runs that share a config and differ only by what the job
script passes on top of it (genome's species subsets and seeds, for example) are counted
together in that row; the job names in the per-job TSV tell them apart.

**How a config gets added.** A config of a sweep is not written by hand and not copied from
its neighbour. The script that owns the sweep derives it from the rule the directive fixes:
for the rna batch-size grid that is `scripts/rna_batch_sweep_configs.py`, whose
`--only-missing` writes only the files that are absent and leaves every file that already
exists exactly as it is, so an arm in flight cannot have its config rewritten underneath it.
One file is one arm, and the file name carries the batch and the learning rate it was derived
for. A config added that way shows up here the next time this index is rebuilt: its **Added**
date comes from git, and **Launched on** stays empty until a job loads it. Nine such files
entered the rna grid on 2026-12-16 and were submitted the same day.

Accounting covered: jobs submitted 2026-07-23 to 2026-12-28 by the account that ran this project's production. Runs launched from other accounts or before that period are not here; a config with an empty **Launched on** has no job in that record, which does not prove it was never run.

Snapshot: 2026-12-28. Training jobs matched: 1437 from the log, 956 from the submit line only; 122 other jobs.

## Summary

| Modality | Configs | Trained on | No training job in the record | GPU-h |
|---|---:|---:|---:|---:|
| [compounds](#compounds) | 187 | 139 | 48 | 35,163 |
| [genome_sequence](#genome_sequence) | 25 | 3 | 22 | 11,726 |
| [molecule_nat_lang](#molecule_nat_lang) | 245 | 214 | 31 | 27,653 |
| [protein_sequence](#protein_sequence) | 175 | 156 | 19 | 46,007 |
| [rna](#rna) | 175 | 160 | 15 | 140,932 |

## compounds

Ordered by first launch; configs with no training job in the record come last.

| Config | Description | Added | Launched on | Jobs | GPU-h | Other uses |
|---|---|---|---|---:|---:|---:|
| [`gpt2_small.py`](compounds/gpt2_small.py) | compounds GPT-2 small — packed 1024 ladder (v4 data, 2026-08-05) | 2026-04-30 | 2026-07-28, 2026-08-05, 2026-08-21 | 8 / 8 | 6.4 | 2 |
| [`bert_small.py`](compounds/bert_small.py) | compounds BERT small — packed 1024 ladder | 2026-04-30 | 2026-07-29 … 2026-09-29 (10 days) | 31 / 31 | 945.6 | 4 |
| [`gpt2_large.py`](compounds/gpt2_large.py) | compounds GPT-2 large — packed 1024 ladder (v4 data, 2026-08-05) | 2026-04-30 | 2026-08-05, 2026-08-21 | 2 / 2 | 22.4 |  |
| [`gpt2_medium.py`](compounds/gpt2_medium.py) | compounds GPT-2 medium — packed 1024 ladder (v4 data, 2026-08-05) | 2026-04-30 | 2026-08-05, 2026-08-21 | 2 / 2 | 10.2 |  |
| [`gpt2_xl.py`](compounds/gpt2_xl.py) | compounds GPT-2 xl — packed 1024 ladder (v4 data, 2026-08-05) | 2026-04-30 | 2026-08-05, 2026-08-21 | 2 / 2 | 52.5 |  |
| [`bert_large.py`](compounds/bert_large.py) | compounds BERT large — packed 1024 ladder | 2026-04-30 | 2026-08-05 | 1 / 1 | 50.1 | 3 |
| [`bert_medium.py`](compounds/bert_medium.py) | compounds BERT medium — packed 1024 ladder | 2026-04-30 | 2026-08-05, 2026-08-06 | 11 / 11 | 75.1 | 3 |
| [`bert_small_tput_bf16.py`](compounds/bert_small_tput_bf16.py) | Throughput measurement: the compounds small base config with bf16 on. | 2026-09-17 | 2026-09-17 | 1 / 1 | 0.8 | 4 |
| [`bert_small_lr1e3.py`](compounds/bert_small_lr1e3.py) | compounds BERT small — learning-rate grid, point 2 of 3 (lr 0.001) | 2026-09-15 | 2026-09-17, 2026-10-16 | 8 / 8 | 47.7 | 1 |
| [`bert_small_lr2e3.py`](compounds/bert_small_lr2e3.py) | compounds BERT small — learning-rate grid, point 3 of 3 (lr 0.002) | 2026-09-15 | 2026-09-17 | 2 / 2 | 38.3 | 1 |
| [`bert_small_lr5e4.py`](compounds/bert_small_lr5e4.py) | compounds BERT small — learning-rate grid, point 1 of 3 (lr 0.0005) | 2026-09-15 | 2026-09-17 | 2 / 2 | 38.2 | 1 |
| [`bert_large_lr1p5e4.py`](compounds/bert_large_lr1p5e4.py) | compounds BERT large — learning-rate grid, point 1 of 3 (lr 0.00015) | 2026-09-30 | 2026-09-30 | 2 / 2 | 156.3 |  |
| [`bert_xl_lr1p5e4.py`](compounds/bert_xl_lr1p5e4.py) | compounds BERT xl — learning-rate grid, point 2 of 3 (lr 0.00015) | 2026-09-30 | 2026-09-30 | 1 / 1 | 64.4 |  |
| [`bert_xl_lr2p8e4.py`](compounds/bert_xl_lr2p8e4.py) | compounds BERT xl — learning-rate grid, point 3 of 3 (lr 0.00028) | 2026-09-30 | 2026-09-30 | 1 / 1 | 64.4 |  |
| [`bert_xl_lr8e5.py`](compounds/bert_xl_lr8e5.py) | compounds BERT xl — learning-rate grid, point 1 of 3 (lr 8e-05) | 2026-09-30 | 2026-09-30 | 1 / 2 | 305.1 |  |
| [`bert_large_lr2p8e4.py`](compounds/bert_large_lr2p8e4.py) | compounds BERT large — learning-rate grid, point 2 of 3 (lr 0.00028) | 2026-09-30 | 2026-09-30 | 2 / 2 | 156.3 | 1 |
| [`bert_large_lr5e4.py`](compounds/bert_large_lr5e4.py) | compounds BERT large — learning-rate grid, point 3 of 3 (lr 0.0005) | 2026-09-30 | 2026-09-30 | 1 / 1 | 64.4 |  |
| [`bert_medium_lr1e3.py`](compounds/bert_medium_lr1e3.py) | compounds BERT medium — learning-rate grid, point 3 of 3 (lr 0.001) | 2026-09-30 | 2026-09-30 | 1 / 1 | 64.4 |  |
| [`bert_medium_lr2p8e4.py`](compounds/bert_medium_lr2p8e4.py) | compounds BERT medium — learning-rate grid, point 1 of 3 (lr 0.00028) | 2026-09-30 | 2026-09-30 | 2 / 2 | 83.7 | 4 |
| [`bert_medium_lr5e4.py`](compounds/bert_medium_lr5e4.py) | compounds BERT medium — learning-rate grid, point 2 of 3 (lr 0.0005) | 2026-09-30 | 2026-09-30 | 1 / 1 | 64.4 |  |
| [`bert_small_lr1e3_seed1.py`](compounds/bert_small_lr1e3_seed1.py) | compounds BERT small — seed 1 of the 1e-3 arm | 2026-09-30 | 2026-09-30 | 2 / 2 | 38.6 |  |
| [`bert_small_lr1e3_seed17.py`](compounds/bert_small_lr1e3_seed17.py) | compounds BERT small — seed 17 of the 1e-3 arm | 2026-09-30 | 2026-09-30 | 2 / 2 | 38.4 |  |
| [`bert_small_lr5e4_seed1.py`](compounds/bert_small_lr5e4_seed1.py) | compounds BERT small — seed 1 of the 5e-4 arm | 2026-09-30 | 2026-09-30 | 2 / 2 | 38.4 |  |
| [`bert_small_lr5e4_seed17.py`](compounds/bert_small_lr5e4_seed17.py) | compounds BERT small — seed 17 of the 5e-4 arm | 2026-09-30 | 2026-09-30 | 2 / 2 | 38.6 |  |
| [`bert_medium_lr1p5e4.py`](compounds/bert_medium_lr1p5e4.py) | compounds BERT medium — learning-rate grid, point added below the original three | 2026-10-01 | 2026-10-01 | 2 / 2 | 84.0 |  |
| [`bert_xl_lr4p5e5.py`](compounds/bert_xl_lr4p5e5.py) | compounds BERT xl — learning-rate grid, point added below the original three | 2026-10-01 | 2026-10-01 | 1 / 2 | 306.4 |  |
| [`bert_large_lr8e5.py`](compounds/bert_large_lr8e5.py) | compounds BERT large — learning-rate grid, point added below the original three | 2026-10-01 | 2026-10-01 | 2 / 2 | 156.4 |  |
| [`gpt2_large_lr1p6e3.py`](compounds/gpt2_large_lr1p6e3.py) | compounds GPT-2 large — learning-rate sweep point 0.0016 | 2026-10-01 | 2026-10-01 | 1 / 1 | 33.5 |  |
| [`gpt2_xl_lr1p6e3.py`](compounds/gpt2_xl_lr1p6e3.py) | compounds GPT-2 xl — learning-rate sweep point 0.0016 | 2026-10-01 | 2026-10-01 | 1 / 1 | 81.7 |  |
| [`gpt2_xl_lr4e4.py`](compounds/gpt2_xl_lr4e4.py) | compounds GPT-2 xl — learning-rate sweep point 0.0004 | 2026-10-01 | 2026-10-01 | 1 / 1 | 78.0 |  |
| [`gpt2_xl_lr8e4.py`](compounds/gpt2_xl_lr8e4.py) | compounds GPT-2 xl — learning-rate sweep point 0.0008 | 2026-10-01 | 2026-10-01 | 1 / 1 | 85.7 |  |
| [`gpt2_medium_lr8e4_seed42.py`](compounds/gpt2_medium_lr8e4_seed42.py) | compounds GPT-2 medium — 8e-4, seed 42, fixed evaluation set | 2026-10-14 | 2026-10-14 | 1 / 1 | 15.9 |  |
| [`gpt2_small_lr8e4_seed42.py`](compounds/gpt2_small_lr8e4_seed42.py) | compounds GPT-2 small — 8e-4, seed 42, fixed evaluation set | 2026-10-14 | 2026-10-14 | 1 / 1 | 7.9 | 4 |
| [`bert_large_lr2p8e4_seed42.py`](compounds/bert_large_lr2p8e4_seed42.py) | compounds BERT large — this size's best rate, rerun at seed 42 | 2026-10-16 | 2026-10-16, 2026-10-19 | 4 / 4 | 125.6 |  |
| [`bert_medium_lr2p8e4_seed42.py`](compounds/bert_medium_lr2p8e4_seed42.py) | compounds BERT medium — this size's best rate, rerun at seed 42 | 2026-10-16 | 2026-10-16, 2026-10-19 | 4 / 4 | 118.7 |  |
| [`bert_small_lr1e3_seed42.py`](compounds/bert_small_lr1e3_seed42.py) | compounds BERT small — this size's best rate, rerun at seed 42 | 2026-10-16 | 2026-10-16, 2026-10-19 | 5 / 5 | 60.9 |  |
| [`bert_xl_lr4p5e5_seed42.py`](compounds/bert_xl_lr4p5e5_seed42.py) | compounds BERT xl — this size's best rate, rerun at seed 42 | 2026-10-16 | 2026-10-16, 2026-10-19 | 5 / 5 | 246.0 |  |
| [`bert_large_lr1p5e4_seed42.py`](compounds/bert_large_lr1p5e4_seed42.py) | compounds BERT large — lr 1.5e-4 at seed 42, after 2.8e-4 collapsed there | 2026-10-20 | 2026-10-20 | 1 / 1 | 96.6 |  |
| [`bert_medium_lr2p8e4_seed42_ext30k.py`](compounds/bert_medium_lr2p8e4_seed42_ext30k.py) | compounds BERT medium — the seed-42 run continued from step 15,000 to 30,000 | 2026-10-20 | 2026-10-20, 2026-10-23 | 2 / 2 | 93.1 |  |
| [`bert_small_lr1e3_seed42_ext30k.py`](compounds/bert_small_lr1e3_seed42_ext30k.py) | compounds BERT small — the seed-42 run continued from step 15,000 to 30,000 | 2026-10-20 | 2026-10-20, 2026-10-23 | 2 / 2 | 47.0 |  |
| [`gpt2_large_b1024_lr1p01e3.py`](compounds/gpt2_large_b1024_lr1p01e3.py) | compounds GPT-2 large — batch 1024, lr 1.01e-03 | 2026-11-19 | 2026-11-19 | 1 / 1 | 15.3 |  |
| [`gpt2_large_b2048_lr1p43e3.py`](compounds/gpt2_large_b2048_lr1p43e3.py) | compounds GPT-2 large — batch 2048, lr 1.43e-03 | 2026-11-19 | 2026-11-19 | 1 / 1 | 16.3 |  |
| [`gpt2_large_b4096_lr2p02e3.py`](compounds/gpt2_large_b4096_lr2p02e3.py) | compounds GPT-2 large — batch 4096, lr 2.02e-03 | 2026-11-19 | 2026-11-19 | 1 / 1 | 16.1 |  |
| [`gpt2_large_b512_lr7p16e4.py`](compounds/gpt2_large_b512_lr7p16e4.py) | compounds GPT-2 large — batch 512, lr 7.16e-04 | 2026-11-19 | 2026-11-19 | 1 / 1 | 15.9 |  |
| [`gpt2_medium_b1024_lr5p06e4.py`](compounds/gpt2_medium_b1024_lr5p06e4.py) | compounds GPT-2 medium — batch 1024, lr 5.06e-04 | 2026-11-19 | 2026-11-19 | 1 / 1 | 8.9 |  |
| [`gpt2_medium_b2048_lr7p16e4.py`](compounds/gpt2_medium_b2048_lr7p16e4.py) | compounds GPT-2 medium — batch 2048, lr 7.16e-04 | 2026-11-19 | 2026-11-19 | 1 / 1 | 8.9 |  |
| [`gpt2_medium_b4096_lr1p01e3.py`](compounds/gpt2_medium_b4096_lr1p01e3.py) | compounds GPT-2 medium — batch 4096, lr 1.01e-03 | 2026-11-19 | 2026-11-19 | 1 / 1 | 8.9 |  |
| [`gpt2_medium_b512_lr3p58e4.py`](compounds/gpt2_medium_b512_lr3p58e4.py) | compounds GPT-2 medium — batch 512, lr 3.58e-04 | 2026-11-19 | 2026-11-19 | 1 / 1 | 7.9 |  |
| [`gpt2_small_b1024_lr5p06e4.py`](compounds/gpt2_small_b1024_lr5p06e4.py) | compounds GPT-2 small — batch 1024, lr 5.06e-04 | 2026-11-19 | 2026-11-19 | 1 / 1 | 7.8 |  |
| [`gpt2_small_b2048_lr7p16e4.py`](compounds/gpt2_small_b2048_lr7p16e4.py) | compounds GPT-2 small — batch 2048, lr 7.16e-04 | 2026-11-19 | 2026-11-19 | 1 / 1 | 9.1 |  |
| [`gpt2_small_b4096_lr1p01e3.py`](compounds/gpt2_small_b4096_lr1p01e3.py) | compounds GPT-2 small — batch 4096, lr 1.01e-03 | 2026-11-19 | 2026-11-19 | 1 / 1 | 8.6 |  |
| [`gpt2_small_b512_lr3p58e4.py`](compounds/gpt2_small_b512_lr3p58e4.py) | compounds GPT-2 small — batch 512, lr 3.58e-04 | 2026-11-19 | 2026-11-19 | 1 / 1 | 9.1 |  |
| [`gpt2_xl_b1024_lr1p01e3.py`](compounds/gpt2_xl_b1024_lr1p01e3.py) | compounds GPT-2 xl — batch 1024, lr 1.01e-03 | 2026-11-19 | 2026-11-19 | 1 / 1 | 29.9 |  |
| [`gpt2_xl_b2048_lr1p43e3.py`](compounds/gpt2_xl_b2048_lr1p43e3.py) | compounds GPT-2 xl — batch 2048, lr 1.43e-03 | 2026-11-19 | 2026-11-19 | 1 / 1 | 29.2 |  |
| [`gpt2_xl_b4096_lr2p02e3.py`](compounds/gpt2_xl_b4096_lr2p02e3.py) | compounds GPT-2 xl — batch 4096, lr 2.02e-03 | 2026-11-19 | 2026-11-19 | 1 / 1 | 23.4 |  |
| [`gpt2_xl_b512_lr7p16e4.py`](compounds/gpt2_xl_b512_lr7p16e4.py) | compounds GPT-2 xl — batch 512, lr 7.16e-04 | 2026-11-19 | 2026-11-19 | 1 / 1 | 23.4 |  |
| [`bert_medium_b1024_lr1p24e4.py`](compounds/bert_medium_b1024_lr1p24e4.py) | compounds BERT medium — batch 1024, lr 1.24e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 277.9 |  |
| [`bert_medium_b512_lr1p25e4.py`](compounds/bert_medium_b512_lr1p25e4.py) | compounds BERT medium — batch 512, lr 1.25e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 280.7 |  |
| [`bert_medium_b512_lr8p77e5.py`](compounds/bert_medium_b512_lr8p77e5.py) | compounds BERT medium — batch 512, lr 8.77e-05 | 2026-11-19 | 2026-11-20 | 4 / 4 | 280.9 |  |
| [`bert_small_b1024_lr4p43e4.py`](compounds/bert_small_b1024_lr4p43e4.py) | compounds BERT small — batch 1024, lr 4.43e-04 | 2026-11-19 | 2026-11-20 | 3 / 3 | 123.7 |  |
| [`bert_small_b1024_lr6p32e4.py`](compounds/bert_small_b1024_lr6p32e4.py) | compounds BERT small — batch 1024, lr 6.32e-04 | 2026-11-19 | 2026-11-20 | 3 / 3 | 88.3 |  |
| [`bert_small_b2048_lr1p25e3.py`](compounds/bert_small_b2048_lr1p25e3.py) | compounds BERT small — batch 2048, lr 1.25e-03 | 2026-11-19 | 2026-11-20 | 3 / 3 | 124.0 |  |
| [`bert_small_b2048_lr6p26e4.py`](compounds/bert_small_b2048_lr6p26e4.py) | compounds BERT small — batch 2048, lr 6.26e-04 | 2026-11-19 | 2026-11-20 | 3 / 3 | 123.5 |  |
| [`bert_small_b2048_lr8p94e4.py`](compounds/bert_small_b2048_lr8p94e4.py) | compounds BERT small — batch 2048, lr 8.94e-04 | 2026-11-19 | 2026-11-20 | 3 / 3 | 123.2 |  |
| [`bert_small_b4096_lr1p26e3.py`](compounds/bert_small_b4096_lr1p26e3.py) | compounds BERT small — batch 4096, lr 1.26e-03 | 2026-11-19 | 2026-11-20 | 3 / 3 | 122.8 |  |
| [`bert_small_b4096_lr1p77e3.py`](compounds/bert_small_b4096_lr1p77e3.py) | compounds BERT small — batch 4096, lr 1.77e-03 | 2026-11-19 | 2026-11-20 | 3 / 3 | 122.6 |  |
| [`bert_small_b4096_lr8p85e4.py`](compounds/bert_small_b4096_lr8p85e4.py) | compounds BERT small — batch 4096, lr 8.85e-04 | 2026-11-19 | 2026-11-20 | 3 / 3 | 123.5 |  |
| [`bert_small_b512_lr3p13e4.py`](compounds/bert_small_b512_lr3p13e4.py) | compounds BERT small — batch 512, lr 3.13e-04 | 2026-11-19 | 2026-11-20 | 3 / 3 | 125.5 |  |
| [`bert_small_b512_lr4p47e4.py`](compounds/bert_small_b512_lr4p47e4.py) | compounds BERT small — batch 512, lr 4.47e-04 | 2026-11-19 | 2026-11-20 | 3 / 3 | 75.7 |  |
| [`bert_large_b1024_lr6p64e5.py`](compounds/bert_large_b1024_lr6p64e5.py) | compounds BERT large — batch 1024, lr 6.64e-05 | 2026-11-19 | 2026-11-20 | 4 / 4 | 477.2 |  |
| [`bert_large_b1024_lr9p49e5.py`](compounds/bert_large_b1024_lr9p49e5.py) | compounds BERT large — batch 1024, lr 9.49e-05 | 2026-11-19 | 2026-11-20 | 4 / 4 | 477.6 |  |
| [`bert_large_b2048_lr9p39e5.py`](compounds/bert_large_b2048_lr9p39e5.py) | compounds BERT large — batch 2048, lr 9.39e-05 | 2026-11-19 | 2026-11-20 | 4 / 4 | 474.4 |  |
| [`bert_large_b512_lr4p7e5.py`](compounds/bert_large_b512_lr4p7e5.py) | compounds BERT large — batch 512, lr 4.70e-05 | 2026-11-19 | 2026-11-20 | 4 / 4 | 488.1 |  |
| [`bert_large_b512_lr6p71e5.py`](compounds/bert_large_b512_lr6p71e5.py) | compounds BERT large — batch 512, lr 6.71e-05 | 2026-11-19 | 2026-11-20 | 4 / 4 | 490.2 |  |
| [`bert_medium_b1024_lr1p77e4.py`](compounds/bert_medium_b1024_lr1p77e4.py) | compounds BERT medium — batch 1024, lr 1.77e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 279.1 |  |
| [`bert_medium_b2048_lr1p75e4.py`](compounds/bert_medium_b2048_lr1p75e4.py) | compounds BERT medium — batch 2048, lr 1.75e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 277.5 |  |
| [`bert_medium_b2048_lr2p5e4.py`](compounds/bert_medium_b2048_lr2p5e4.py) | compounds BERT medium — batch 2048, lr 2.50e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 276.4 |  |
| [`bert_medium_b2048_lr3p51e4.py`](compounds/bert_medium_b2048_lr3p51e4.py) | compounds BERT medium — batch 2048, lr 3.51e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 277.3 |  |
| [`bert_medium_b4096_lr2p48e4.py`](compounds/bert_medium_b4096_lr2p48e4.py) | compounds BERT medium — batch 4096, lr 2.48e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 276.2 |  |
| [`bert_medium_b4096_lr3p54e4.py`](compounds/bert_medium_b4096_lr3p54e4.py) | compounds BERT medium — batch 4096, lr 3.54e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 276.8 |  |
| [`bert_medium_b4096_lr4p96e4.py`](compounds/bert_medium_b4096_lr4p96e4.py) | compounds BERT medium — batch 4096, lr 4.96e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 276.2 |  |
| [`bert_large_b2048_lr1p34e4.py`](compounds/bert_large_b2048_lr1p34e4.py) | compounds BERT large — batch 2048, lr 1.34e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 476.2 |  |
| [`bert_large_b2048_lr1p88e4.py`](compounds/bert_large_b2048_lr1p88e4.py) | compounds BERT large — batch 2048, lr 1.88e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 476.8 |  |
| [`bert_large_b4096_lr1p33e4.py`](compounds/bert_large_b4096_lr1p33e4.py) | compounds BERT large — batch 4096, lr 1.33e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 475.9 |  |
| [`bert_large_b4096_lr1p9e4.py`](compounds/bert_large_b4096_lr1p9e4.py) | compounds BERT large — batch 4096, lr 1.90e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 476.0 |  |
| [`bert_large_b4096_lr2p66e4.py`](compounds/bert_large_b4096_lr2p66e4.py) | compounds BERT large — batch 4096, lr 2.66e-04 | 2026-11-19 | 2026-11-20 | 4 / 4 | 475.9 |  |
| [`bert_xl_b1024_lr1p99e5.py`](compounds/bert_xl_b1024_lr1p99e5.py) | compounds BERT xl — batch 1024, lr 1.99e-05 | 2026-11-19 | 2026-11-20 | 6 / 6 | 941.3 |  |
| [`bert_xl_b1024_lr2p85e5.py`](compounds/bert_xl_b1024_lr2p85e5.py) | compounds BERT xl — batch 1024, lr 2.85e-05 | 2026-11-19 | 2026-11-20 | 6 / 6 | 940.8 |  |
| [`bert_xl_b2048_lr2p82e5.py`](compounds/bert_xl_b2048_lr2p82e5.py) | compounds BERT xl — batch 2048, lr 2.82e-05 | 2026-11-19 | 2026-11-20 | 6 / 6 | 919.9 |  |
| [`bert_xl_b512_lr1p41e5.py`](compounds/bert_xl_b512_lr1p41e5.py) | compounds BERT xl — batch 512, lr 1.41e-05 | 2026-11-19 | 2026-11-20 | 6 / 6 | 945.0 |  |
| [`bert_xl_b512_lr2p01e5.py`](compounds/bert_xl_b512_lr2p01e5.py) | compounds BERT xl — batch 512, lr 2.01e-05 | 2026-11-19 | 2026-11-20 | 6 / 6 | 964.9 |  |
| [`bert_xl_b2048_lr4p02e5.py`](compounds/bert_xl_b2048_lr4p02e5.py) | compounds BERT xl — batch 2048, lr 4.02e-05 | 2026-11-19 | 2026-11-20 | 6 / 6 | 938.8 |  |
| [`bert_xl_b2048_lr5p63e5.py`](compounds/bert_xl_b2048_lr5p63e5.py) | compounds BERT xl — batch 2048, lr 5.63e-05 | 2026-11-19 | 2026-11-20 | 6 / 6 | 919.6 |  |
| [`bert_xl_b4096_lr3p98e5.py`](compounds/bert_xl_b4096_lr3p98e5.py) | compounds BERT xl — batch 4096, lr 3.98e-05 | 2026-11-19 | 2026-11-20 | 6 / 6 | 919.0 |  |
| [`bert_xl_b4096_lr5p69e5.py`](compounds/bert_xl_b4096_lr5p69e5.py) | compounds BERT xl — batch 4096, lr 5.69e-05 | 2026-11-19 | 2026-11-20 | 6 / 6 | 919.4 |  |
| [`bert_xl_b4096_lr7p97e5.py`](compounds/bert_xl_b4096_lr7p97e5.py) | compounds BERT xl — batch 4096, lr 7.97e-05 | 2026-11-19 | 2026-11-20 | 6 / 6 | 226.4 |  |
| [`bert_small_b256_lr2p21e4.py`](compounds/bert_small_b256_lr2p21e4.py) | compounds BERT small — batch 256, lr 2.21e-04 | 2026-11-20 | 2026-11-20 | 3 / 3 | 118.6 |  |
| [`bert_medium_b256_lr6p2e5.py`](compounds/bert_medium_b256_lr6p2e5.py) | compounds BERT medium — batch 256, lr 6.20e-05 | 2026-11-20 | 2026-11-20 | 4 / 4 | 274.1 |  |
| [`bert_medium_b256_lr8p85e5.py`](compounds/bert_medium_b256_lr8p85e5.py) | compounds BERT medium — batch 256, lr 8.85e-05 | 2026-11-20 | 2026-11-20 | 4 / 4 | 275.9 |  |
| [`bert_small_b256_lr3p16e4.py`](compounds/bert_small_b256_lr3p16e4.py) | compounds BERT small — batch 256, lr 3.16e-04 | 2026-11-20 | 2026-11-20 | 3 / 3 | 85.0 |  |
| [`bert_large_b256_lr3p32e5.py`](compounds/bert_large_b256_lr3p32e5.py) | compounds BERT large — batch 256, lr 3.32e-05 | 2026-11-20 | 2026-11-20 | 4 / 4 | 478.9 |  |
| [`bert_large_b256_lr4p74e5.py`](compounds/bert_large_b256_lr4p74e5.py) | compounds BERT large — batch 256, lr 4.74e-05 | 2026-11-20 | 2026-11-20 | 4 / 4 | 480.9 |  |
| [`bert_xl_b256_lr1p42e5.py`](compounds/bert_xl_b256_lr1p42e5.py) | compounds BERT xl — batch 256, lr 1.42e-05 | 2026-11-20 | 2026-11-20 | 6 / 6 | 960.8 |  |
| [`bert_xl_b256_lr9p96e6.py`](compounds/bert_xl_b256_lr9p96e6.py) | compounds BERT xl — batch 256, lr 9.96e-06 | 2026-11-20 | 2026-11-20 | 6 / 6 | 961.5 |  |
| [`gpt2_small_b256_lr2p53e4.py`](compounds/gpt2_small_b256_lr2p53e4.py) | compounds GPT-2 small — batch 256, lr 2.53e-04 | 2026-11-20 | 2026-11-20 | 1 / 1 | 7.7 |  |
| [`gpt2_large_b256_lr5p06e4.py`](compounds/gpt2_large_b256_lr5p06e4.py) | compounds GPT-2 large — batch 256, lr 5.06e-04 | 2026-11-20 | 2026-11-20 | 1 / 1 | 13.7 |  |
| [`gpt2_medium_b256_lr2p53e4.py`](compounds/gpt2_medium_b256_lr2p53e4.py) | compounds GPT-2 medium — batch 256, lr 2.53e-04 | 2026-11-20 | 2026-11-20 | 1 / 1 | 8.0 |  |
| [`gpt2_xl_b256_lr5p06e4.py`](compounds/gpt2_xl_b256_lr5p06e4.py) | compounds GPT-2 xl — batch 256, lr 5.06e-04 | 2026-11-20 | 2026-11-20 | 1 / 1 | 23.1 |  |
| [`gpt2_large_lr1p6e3_seed1.py`](compounds/gpt2_large_lr1p6e3_seed1.py) | compounds GPT-2 large — batch 2,560, lr 1.6e-3, seed 1 (variance of the three) | 2026-11-20 | 2026-11-20 | 1 / 1 | 30.6 |  |
| [`gpt2_large_lr1p6e3_seed17.py`](compounds/gpt2_large_lr1p6e3_seed17.py) | compounds GPT-2 large — batch 2,560, lr 1.6e-3, seed 17 (variance of the three) | 2026-11-20 | 2026-11-20 | 1 / 1 | 31.8 |  |
| [`gpt2_large_lr1p6e3_sv42.py`](compounds/gpt2_large_lr1p6e3_sv42.py) | compounds GPT-2 large — batch 2,560, lr 1.6e-3, seed 42 (the control of the three) | 2026-11-20 | 2026-11-20 | 1 / 1 | 33.5 |  |
| [`bert_small_b256_lr1p58e4.py`](compounds/bert_small_b256_lr1p58e4.py) | compounds BERT small — batch 256, lr 1.58e-04 | 2026-11-27 | 2026-11-27 | 3 / 3 | 117.9 |  |
| [`bert_large_b1024_lr1p33e4.py`](compounds/bert_large_b1024_lr1p33e4.py) | compounds BERT large — batch 1024, lr 1.33e-04 | 2026-11-27 | 2026-11-27 | 3 / 3 | 478.0 |  |
| [`bert_large_b256_lr2p37e5.py`](compounds/bert_large_b256_lr2p37e5.py) | compounds BERT large — batch 256, lr 2.37e-05 | 2026-11-27 | 2026-11-27 | 4 / 4 | 488.7 |  |
| [`bert_large_b512_lr3p35e5.py`](compounds/bert_large_b512_lr3p35e5.py) | compounds BERT large — batch 512, lr 3.35e-05 | 2026-11-27 | 2026-11-27 | 3 / 3 | 480.3 |  |
| [`bert_medium_b1024_lr2p48e4.py`](compounds/bert_medium_b1024_lr2p48e4.py) | compounds BERT medium — batch 1024, lr 2.48e-04 | 2026-11-27 | 2026-11-27 | 3 / 3 | 269.2 |  |
| [`bert_medium_b2048_lr5p01e4.py`](compounds/bert_medium_b2048_lr5p01e4.py) | compounds BERT medium — batch 2048, lr 5.01e-04 | 2026-11-27 | 2026-11-27 | 3 / 3 | 268.0 |  |
| [`bert_medium_b256_lr1p24e4.py`](compounds/bert_medium_b256_lr1p24e4.py) | compounds BERT medium — batch 256, lr 1.24e-04 | 2026-11-27 | 2026-11-27 | 4 / 4 | 275.9 |  |
| [`bert_medium_b4096_lr7p08e4.py`](compounds/bert_medium_b4096_lr7p08e4.py) | compounds BERT medium — batch 4096, lr 7.08e-04 | 2026-11-27 | 2026-11-27 | 3 / 3 | 34.8 |  |
| [`bert_medium_b512_lr1p75e4.py`](compounds/bert_medium_b512_lr1p75e4.py) | compounds BERT medium — batch 512, lr 1.75e-04 | 2026-11-27 | 2026-11-27 | 3 / 3 | 271.7 |  |
| [`bert_small_b1024_lr3p16e4.py`](compounds/bert_small_b1024_lr3p16e4.py) | compounds BERT small — batch 1024, lr 3.16e-04 | 2026-11-27 | 2026-11-27 | 2 / 2 | 114.6 |  |
| [`bert_small_b2048_lr4p47e4.py`](compounds/bert_small_b2048_lr4p47e4.py) | compounds BERT small — batch 2048, lr 4.47e-04 | 2026-11-27 | 2026-11-27 | 2 / 2 | 113.9 |  |
| [`bert_small_b4096_lr6p32e4.py`](compounds/bert_small_b4096_lr6p32e4.py) | compounds BERT small — batch 4096, lr 6.32e-04 | 2026-11-27 | 2026-11-27 | 2 / 2 | 112.7 |  |
| [`bert_small_b512_lr2p24e4.py`](compounds/bert_small_b512_lr2p24e4.py) | compounds BERT small — batch 512, lr 2.24e-04 | 2026-11-27 | 2026-11-27 | 2 / 2 | 115.5 |  |
| [`bert_large_b4096_lr3p79e4.py`](compounds/bert_large_b4096_lr3p79e4.py) | compounds BERT large — batch 4096, lr 3.79e-04 | 2026-11-27 | 2026-11-27 | 3 / 3 | 71.8 |  |
| [`bert_medium_b1024_lr3p54e4.py`](compounds/bert_medium_b1024_lr3p54e4.py) | compounds BERT medium — batch 1024, lr 3.54e-04 | 2026-11-27 | 2026-12-01 | 3 / 4 | 268.5 |  |
| [`bert_medium_b2048_lr7p01e4.py`](compounds/bert_medium_b2048_lr7p01e4.py) | compounds BERT medium — batch 2048, lr 7.01e-04 | 2026-11-27 | 2026-12-01 | 3 / 4 | 129.8 |  |
| [`bert_medium_b256_lr1p77e4.py`](compounds/bert_medium_b256_lr1p77e4.py) | compounds BERT medium — batch 256, lr 1.77e-04 | 2026-11-27 | 2026-12-01 | 4 / 5 | 278.2 |  |
| [`bert_medium_b512_lr2p5e4.py`](compounds/bert_medium_b512_lr2p5e4.py) | compounds BERT medium — batch 512, lr 2.50e-04 | 2026-11-27 | 2026-12-01 | 3 / 4 | 271.7 |  |
| [`bert_xl_b1024_lr3p98e5.py`](compounds/bert_xl_b1024_lr3p98e5.py) | compounds BERT xl — batch 1024, lr 3.98e-05 | 2026-12-02 | 2026-12-02, 2026-12-14 | 5 / 6 | 925.0 |  |
| [`bert_xl_b256_lr1p99e5.py`](compounds/bert_xl_b256_lr1p99e5.py) | compounds BERT xl — batch 256, lr 1.99e-05 | 2026-12-02 | 2026-12-02, 2026-12-14 | 6 / 7 | 969.8 |  |
| [`bert_xl_b512_lr2p82e5.py`](compounds/bert_xl_b512_lr2p82e5.py) | compounds BERT xl — batch 512, lr 2.82e-05 | 2026-12-02 | 2026-12-02, 2026-12-14 | 5 / 6 | 946.2 |  |
| [`bert_medium_b256_lr2p48e4.py`](compounds/bert_medium_b256_lr2p48e4.py) | compounds BERT medium — batch 256, lr 2.48e-04 | 2026-11-27 | 2026-12-07 | 4 / 4 | 136.3 |  |
| [`bert_medium_b1024_lr4p96e4.py`](compounds/bert_medium_b1024_lr4p96e4.py) | compounds BERT medium — batch 1024, lr 4.96e-04 | 2026-11-27 | 2026-12-07 | 3 / 3 | 216.4 |  |
| [`bert_medium_b512_lr3p51e4.py`](compounds/bert_medium_b512_lr3p51e4.py) | compounds BERT medium — batch 512, lr 3.51e-04 | 2026-11-27 | 2026-12-07 | 3 / 3 | 107.9 |  |
| [`bert_xl_b1024_lr5p69e5.py`](compounds/bert_xl_b1024_lr5p69e5.py) | compounds BERT xl — batch 1024, lr 5.69e-05 | 2026-12-02 | 2026-12-15 | 5 / 5 | 157.4 |  |
| [`bert_xl_b256_lr2p85e5.py`](compounds/bert_xl_b256_lr2p85e5.py) | compounds BERT xl — batch 256, lr 2.85e-05 | 2026-12-02 | 2026-12-15, 2026-12-25 | 9 / 9 | 997.6 |  |
| [`bert_xl_b512_lr4p02e5.py`](compounds/bert_xl_b512_lr4p02e5.py) | compounds BERT xl — batch 512, lr 4.02e-05 | 2026-12-02 | 2026-12-15 | 5 / 5 | 948.0 |  |
| [`bert_small_b512_lr1p57e4.py`](compounds/bert_small_b512_lr1p57e4.py) | compounds BERT small — batch 512, lr 1.57e-04 | 2026-11-27 | 2026-12-16 | 2 / 2 | 116.5 |  |
| [`bert_chembl_large.py`](compounds/bert_chembl_large.py) | BERT (large) fine-tuning config for ChEMBL | 2026-04-30 |  |  |  |  |
| [`bert_chembl_medium.py`](compounds/bert_chembl_medium.py) | BERT (medium) fine-tuning config for ChEMBL | 2026-04-30 |  |  |  |  |
| [`bert_chembl_small.py`](compounds/bert_chembl_small.py) | BERT (small) fine-tuning config for ChEMBL | 2026-04-30 |  |  |  |  |
| [`bert_guacamol_large.py`](compounds/bert_guacamol_large.py) | BERT (large) fine-tuning config for GuacaMol | 2026-04-30 |  |  |  |  |
| [`bert_guacamol_medium.py`](compounds/bert_guacamol_medium.py) | BERT (medium) fine-tuning config for GuacaMol | 2026-04-30 |  |  |  |  |
| [`bert_guacamol_small.py`](compounds/bert_guacamol_small.py) | BERT (small) fine-tuning config for GuacaMol | 2026-04-30 |  |  |  |  |
| [`bert_large_b1024_lr1p9e4.py`](compounds/bert_large_b1024_lr1p9e4.py) | compounds BERT large — batch 1024, lr 1.90e-04 | 2026-11-27 |  |  |  |  |
| [`bert_large_b1024_lr2p66e4.py`](compounds/bert_large_b1024_lr2p66e4.py) | compounds BERT large — batch 1024, lr 2.66e-04 | 2026-11-27 |  |  |  |  |
| [`bert_large_b256_lr1p19e5.py`](compounds/bert_large_b256_lr1p19e5.py) | compounds BERT large — batch 256, lr 1.19e-05 | 2026-11-27 |  |  |  |  |
| [`bert_large_b256_lr1p66e5.py`](compounds/bert_large_b256_lr1p66e5.py) | compounds BERT large — batch 256, lr 1.66e-05 | 2026-11-27 |  |  |  |  |
| [`bert_large_b4096_lr5p31e4.py`](compounds/bert_large_b4096_lr5p31e4.py) | compounds BERT large — batch 4096, lr 5.31e-04 | 2026-11-27 |  |  |  |  |
| [`bert_large_b4096_lr7p59e4.py`](compounds/bert_large_b4096_lr7p59e4.py) | compounds BERT large — batch 4096, lr 7.59e-04 | 2026-11-27 |  |  |  |  |
| [`bert_large_b512_lr1p68e5.py`](compounds/bert_large_b512_lr1p68e5.py) | compounds BERT large — batch 512, lr 1.68e-05 | 2026-11-27 |  |  |  |  |
| [`bert_large_b512_lr2p35e5.py`](compounds/bert_large_b512_lr2p35e5.py) | compounds BERT large — batch 512, lr 2.35e-05 | 2026-11-27 |  |  |  |  |
| [`bert_large_lr1p5e4_seed42_ext30k.py`](compounds/bert_large_lr1p5e4_seed42_ext30k.py) | compounds BERT large — the seed-42 run continued from step 15,000 to 30,000 | 2026-10-23 |  |  |  |  |
| [`bert_large_lr1p5e4_seed42_ext45k.py`](compounds/bert_large_lr1p5e4_seed42_ext45k.py) | compounds BERT large — the seed-42 run continued from step 30,000 to 45,000 | 2026-10-28 |  |  |  | 5 |
| [`bert_medium_b2048_lr1e3.py`](compounds/bert_medium_b2048_lr1e3.py) | compounds BERT medium — batch 2048, lr 1.00e-03 | 2026-11-27 |  |  |  |  |
| [`bert_medium_b4096_lr1p42e3.py`](compounds/bert_medium_b4096_lr1p42e3.py) | compounds BERT medium — batch 4096, lr 1.42e-03 | 2026-11-27 |  |  |  |  |
| [`bert_medium_b4096_lr9p92e4.py`](compounds/bert_medium_b4096_lr9p92e4.py) | compounds BERT medium — batch 4096, lr 9.92e-04 | 2026-11-27 |  |  |  |  |
| [`bert_medium_lr2p8e4_seed42_ext45k.py`](compounds/bert_medium_lr2p8e4_seed42_ext45k.py) | compounds BERT medium — the seed-42 run continued from step 30,000 to 45,000 | 2026-10-28 |  |  |  | 5 |
| [`bert_small_b1024_lr1p58e4.py`](compounds/bert_small_b1024_lr1p58e4.py) | compounds BERT small — batch 1024, lr 1.58e-04 | 2026-11-27 |  |  |  |  |
| [`bert_small_b1024_lr2p21e4.py`](compounds/bert_small_b1024_lr2p21e4.py) | compounds BERT small — batch 1024, lr 2.21e-04 | 2026-11-27 |  |  |  |  |
| [`bert_small_b2048_lr2p24e4.py`](compounds/bert_small_b2048_lr2p24e4.py) | compounds BERT small — batch 2048, lr 2.24e-04 | 2026-11-27 |  |  |  |  |
| [`bert_small_b2048_lr3p13e4.py`](compounds/bert_small_b2048_lr3p13e4.py) | compounds BERT small — batch 2048, lr 3.13e-04 | 2026-11-27 |  |  |  |  |
| [`bert_small_b256_lr1p11e4.py`](compounds/bert_small_b256_lr1p11e4.py) | compounds BERT small — batch 256, lr 1.11e-04 | 2026-11-27 |  |  |  |  |
| [`bert_small_b256_lr7p91e5.py`](compounds/bert_small_b256_lr7p91e5.py) | compounds BERT small — batch 256, lr 7.91e-05 | 2026-11-27 |  |  |  |  |
| [`bert_small_b4096_lr3p16e4.py`](compounds/bert_small_b4096_lr3p16e4.py) | compounds BERT small — batch 4096, lr 3.16e-04 | 2026-11-27 |  |  |  |  |
| [`bert_small_b4096_lr4p43e4.py`](compounds/bert_small_b4096_lr4p43e4.py) | compounds BERT small — batch 4096, lr 4.43e-04 | 2026-11-27 |  |  |  |  |
| [`bert_small_b512_lr1p12e4.py`](compounds/bert_small_b512_lr1p12e4.py) | compounds BERT small — batch 512, lr 1.12e-04 | 2026-11-27 |  |  |  |  |
| [`bert_small_lr1e3_seed42_ext45k.py`](compounds/bert_small_lr1e3_seed42_ext45k.py) | compounds BERT small — the seed-42 run continued from step 30,000 to 45,000 | 2026-10-28 |  |  |  | 9 |
| [`bert_xl.py`](compounds/bert_xl.py) | compounds BERT xl — packed 1024 ladder | 2026-06-25 |  |  |  | 3 |
| [`bert_xl_lr4p5e5_seed42_ext30k.py`](compounds/bert_xl_lr4p5e5_seed42_ext30k.py) | compounds BERT xlarge — the seed-42 run continued from step 15,000 to 30,000 | 2026-10-23 |  |  |  |  |
| [`bert_xl_lr4p5e5_seed42_ext45k.py`](compounds/bert_xl_lr4p5e5_seed42_ext45k.py) | compounds BERT xlarge — the seed-42 run continued from step 30,000 to 45,000 | 2026-10-28 |  |  |  | 5 |
| [`chemberta2.py`](compounds/chemberta2.py) |  | 2026-04-30 |  |  |  |  |
| [`gpt2_chembl_large.py`](compounds/gpt2_chembl_large.py) | GPT-2 (large) fine-tuning config for ChEMBL | 2026-04-30 |  |  |  |  |
| [`gpt2_chembl_medium.py`](compounds/gpt2_chembl_medium.py) | GPT-2 (medium) fine-tuning config for ChEMBL | 2026-04-30 |  |  |  |  |
| [`gpt2_chembl_small.py`](compounds/gpt2_chembl_small.py) | GPT-2 (small) fine-tuning config for ChEMBL | 2026-04-30 |  |  |  |  |
| [`gpt2_chembl_xl.py`](compounds/gpt2_chembl_xl.py) | GPT-2 (xl) fine-tuning config for ChEMBL | 2026-04-30 |  |  |  |  |
| [`gpt2_guacamol_large.py`](compounds/gpt2_guacamol_large.py) | GPT-2 (large) fine-tuning config for GuacaMol benchmark | 2026-04-30 |  |  |  |  |
| [`gpt2_guacamol_medium.py`](compounds/gpt2_guacamol_medium.py) | GPT-2 (medium) fine-tuning config for GuacaMol benchmark | 2026-04-30 |  |  |  |  |
| [`gpt2_guacamol_small.py`](compounds/gpt2_guacamol_small.py) | GPT-2 (small) fine-tuning config for GuacaMol benchmark | 2026-04-30 |  |  |  |  |
| [`gpt2_guacamol_xl.py`](compounds/gpt2_guacamol_xl.py) | GPT-2 (xl) fine-tuning config for GuacaMol benchmark | 2026-04-30 |  |  |  |  |
| [`llama_large.py`](compounds/llama_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_medium.py`](compounds/llama_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_small.py`](compounds/llama_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`roberta_large.py`](compounds/roberta_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`roberta_medium.py`](compounds/roberta_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`roberta_small.py`](compounds/roberta_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |

## genome_sequence

Ordered by first launch; configs with no training job in the record come last.

| Config | Description | Added | Launched on | Jobs | GPU-h | Other uses |
|---|---|---|---|---:|---:|---:|
| [`gpt2_small_subset.py`](genome_sequence/gpt2_small_subset.py) | Genome GPT-2 (small) — single-nucleotide / subset (Evo2 species) flow. | 2026-06-05 | 2026-08-01 … 2026-10-22 (10 days) | 96 / 96 | 5,720.5 | 5 |
| [`bert_small_subset.py`](genome_sequence/bert_small_subset.py) | Genome BERT (small) — single-nucleotide / subset (Evo2 species) flow. | 2026-06-05 | 2026-08-03 … 2026-09-25 (10 days) | 64 / 64 | 6,005.9 | 14 |
| [`bert_large.py`](genome_sequence/bert_large.py) |  | 2026-04-30 | 2026-12-25 | 1 / 1 | 0.0 |  |
| [`bert_clinvar_large.py`](genome_sequence/bert_clinvar_large.py) | BERT (large) fine-tuning config for ClinVar genome sequences | 2026-04-30 |  |  |  |  |
| [`bert_clinvar_medium.py`](genome_sequence/bert_clinvar_medium.py) | BERT (medium) fine-tuning config for ClinVar genome sequences | 2026-04-30 |  |  |  |  |
| [`bert_clinvar_small.py`](genome_sequence/bert_clinvar_small.py) | BERT (small) fine-tuning config for ClinVar genome sequences | 2026-04-30 |  |  |  |  |
| [`bert_medium.py`](genome_sequence/bert_medium.py) |  | 2026-04-30 |  |  |  | 1 |
| [`bert_small.py`](genome_sequence/bert_small.py) |  | 2026-04-30 |  |  |  | 1 |
| [`dnabert2.py`](genome_sequence/dnabert2.py) |  | 2026-04-30 |  |  |  |  |
| [`gpt2_clinvar_large.py`](genome_sequence/gpt2_clinvar_large.py) | GPT-2 (large) fine-tuning config for ClinVar genome sequences | 2026-04-30 |  |  |  |  |
| [`gpt2_clinvar_medium.py`](genome_sequence/gpt2_clinvar_medium.py) | GPT-2 (medium) fine-tuning config for ClinVar genome sequences | 2026-04-30 |  |  |  |  |
| [`gpt2_clinvar_small.py`](genome_sequence/gpt2_clinvar_small.py) | GPT-2 (small) fine-tuning config for ClinVar genome sequences | 2026-04-30 |  |  |  |  |
| [`gpt2_clinvar_xl.py`](genome_sequence/gpt2_clinvar_xl.py) | GPT-2 (xl) fine-tuning config for ClinVar genome sequences | 2026-04-30 |  |  |  |  |
| [`gpt2_large.py`](genome_sequence/gpt2_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 |  |  |  |  |
| [`gpt2_medium.py`](genome_sequence/gpt2_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 |  |  |  |  |
| [`gpt2_small.py`](genome_sequence/gpt2_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 |  |  |  |  |
| [`gpt2_small_extend.py`](genome_sequence/gpt2_small_extend.py) | Resume genome_sequence × gpt2-small from iter 50000 with extended training and | 2026-06-08 |  |  |  |  |
| [`gpt2_xl.py`](genome_sequence/gpt2_xl.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 |  |  |  |  |
| [`llama_large.py`](genome_sequence/llama_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_medium.py`](genome_sequence/llama_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_small.py`](genome_sequence/llama_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_xl.py`](genome_sequence/llama_xl.py) | Llama-style decoder XL config for genome_sequence. | 2026-07-16 |  |  |  |  |
| [`roberta_large.py`](genome_sequence/roberta_large.py) |  | 2026-05-19 |  |  |  |  |
| [`roberta_medium.py`](genome_sequence/roberta_medium.py) |  | 2026-05-19 |  |  |  |  |
| [`roberta_small.py`](genome_sequence/roberta_small.py) |  | 2026-05-19 |  |  |  |  |

## molecule_nat_lang

Ordered by first launch; configs with no training job in the record come last.

| Config | Description | Added | Launched on | Jobs | GPU-h | Other uses |
|---|---|---|---|---:|---:|---:|
| [`bert_small.py`](molecule_nat_lang/bert_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-08-06 … 2026-09-17 (4 days) | 4 / 4 | 507.2 | 4 |
| [`gpt2_small.py`](molecule_nat_lang/gpt2_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-08-06 … 2026-08-22 (4 days) | 5 / 5 | 10.7 |  |
| [`gpt2_large.py`](molecule_nat_lang/gpt2_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-08-17, 2026-08-21, 2026-08-22 | 4 / 4 | 32.7 |  |
| [`gpt2_medium.py`](molecule_nat_lang/gpt2_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-08-17, 2026-08-21, 2026-08-22 | 4 / 4 | 18.8 |  |
| [`gpt2_xl.py`](molecule_nat_lang/gpt2_xl.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-08-17, 2026-08-21, 2026-08-22 | 4 / 4 | 60.9 |  |
| [`bert_medium.py`](molecule_nat_lang/bert_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-09-01, 2026-09-08, 2026-09-11 | 5 / 5 | 499.3 | 3 |
| [`bert_large.py`](molecule_nat_lang/bert_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-09-08, 2026-09-11 | 7 / 7 | 797.9 | 3 |
| [`bert_medium_lr1e3.py`](molecule_nat_lang/bert_medium_lr1e3.py) | mol_nl BERT medium — learning-rate grid, point 3 of 3 (lr 1e-3) | 2026-09-15 | 2026-09-15, 2026-09-17 | 3 / 3 | 179.2 | 1 |
| [`bert_medium_lr1e4.py`](molecule_nat_lang/bert_medium_lr1e4.py) | mol_nl BERT medium — learning-rate grid, point 1 of 3 (lr 1e-4) | 2026-09-15 | 2026-09-15, 2026-09-17 | 3 / 3 | 176.8 | 1 |
| [`bert_medium_lr3e4.py`](molecule_nat_lang/bert_medium_lr3e4.py) | mol_nl BERT medium — learning-rate grid, point 2 of 3 (lr 3e-4) | 2026-09-15 | 2026-09-15, 2026-09-17 | 3 / 3 | 173.9 | 1 |
| [`bert_small_lr1e3.py`](molecule_nat_lang/bert_small_lr1e3.py) | mol_nl BERT small — learning-rate grid, point 3 of 3 (lr 1e-3) | 2026-09-15 | 2026-09-15, 2026-09-17 | 3 / 3 | 121.4 | 1 |
| [`bert_small_lr1e4.py`](molecule_nat_lang/bert_small_lr1e4.py) | mol_nl BERT small — learning-rate grid, point 1 of 3 (lr 1e-4) | 2026-09-15 | 2026-09-15, 2026-09-17 | 3 / 3 | 123.1 | 1 |
| [`bert_small_lr3e4.py`](molecule_nat_lang/bert_small_lr3e4.py) | mol_nl BERT small — learning-rate grid, point 2 of 3 (lr 3e-4) | 2026-09-15 | 2026-09-15, 2026-09-17 | 3 / 3 | 121.4 | 1 |
| [`bert_large_lr1e3.py`](molecule_nat_lang/bert_large_lr1e3.py) | mol_nl BERT large — learning-rate grid, point 3 of 3 (lr 1e-3) | 2026-09-15 | 2026-09-15, 2026-09-17 | 3 / 3 | 230.6 | 1 |
| [`bert_large_lr1e4.py`](molecule_nat_lang/bert_large_lr1e4.py) | mol_nl BERT large — learning-rate grid, point 1 of 3 (lr 1e-4) | 2026-09-15 | 2026-09-15, 2026-09-17 | 3 / 3 | 230.8 | 1 |
| [`bert_large_lr3e4.py`](molecule_nat_lang/bert_large_lr3e4.py) | mol_nl BERT large — learning-rate grid, point 2 of 3 (lr 3e-4) | 2026-09-15 | 2026-09-15, 2026-09-17 | 3 / 3 | 230.3 | 1 |
| [`bert_small_tput_bf16.py`](molecule_nat_lang/bert_small_tput_bf16.py) | Throughput measurement: the molecule_nat_lang small base config with bf16 on. | 2026-09-17 | 2026-09-17 | 1 / 1 | 1.3 | 4 |
| [`bert_large_24k_lr1e4.py`](molecule_nat_lang/bert_large_24k_lr1e4.py) | mol_nl BERT large at 24,000 steps, learning rate 1e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 320.5 |  |
| [`bert_large_24k_lr1p3e4.py`](molecule_nat_lang/bert_large_24k_lr1p3e4.py) | mol_nl BERT large at 24,000 steps, learning rate 1.3e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 328.0 |  |
| [`bert_large_24k_lr1p7e4.py`](molecule_nat_lang/bert_large_24k_lr1p7e4.py) | mol_nl BERT large at 24,000 steps, learning rate 1.7e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 319.5 |  |
| [`bert_large_24k_lr2p3e4.py`](molecule_nat_lang/bert_large_24k_lr2p3e4.py) | mol_nl BERT large at 24,000 steps, learning rate 2.3e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 317.5 |  |
| [`bert_medium_24k_lr1e4.py`](molecule_nat_lang/bert_medium_24k_lr1e4.py) | mol_nl BERT medium at 24,000 steps, learning rate 1e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 201.1 |  |
| [`bert_medium_24k_lr3e4.py`](molecule_nat_lang/bert_medium_24k_lr3e4.py) | mol_nl BERT medium at 24,000 steps, learning rate 3e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 202.8 | 4 |
| [`bert_medium_24k_lr4p1e4.py`](molecule_nat_lang/bert_medium_24k_lr4p1e4.py) | mol_nl BERT medium at 24,000 steps, learning rate 4.1e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 202.9 | 3 |
| [`bert_medium_24k_lr5p5e4.py`](molecule_nat_lang/bert_medium_24k_lr5p5e4.py) | mol_nl BERT medium at 24,000 steps, learning rate 5.5e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 202.7 |  |
| [`bert_medium_24k_lr7p4e4.py`](molecule_nat_lang/bert_medium_24k_lr7p4e4.py) | mol_nl BERT medium at 24,000 steps, learning rate 7.4e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 203.7 |  |
| [`bert_small_24k_lr1e3.py`](molecule_nat_lang/bert_small_24k_lr1e3.py) | mol_nl BERT small at 24,000 steps, learning rate 1e-3. | 2026-09-25 | 2026-09-25 | 2 / 2 | 106.9 | 5 |
| [`bert_small_24k_lr1e4.py`](molecule_nat_lang/bert_small_24k_lr1e4.py) | mol_nl BERT small at 24,000 steps, learning rate 1e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 106.0 |  |
| [`bert_small_24k_lr2e3.py`](molecule_nat_lang/bert_small_24k_lr2e3.py) | mol_nl BERT small at 24,000 steps, learning rate 2e-3. | 2026-09-25 | 2026-09-25 | 1 / 1 | 15.6 | 9 |
| [`bert_small_24k_lr3e4.py`](molecule_nat_lang/bert_small_24k_lr3e4.py) | mol_nl BERT small at 24,000 steps, learning rate 3e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 102.2 |  |
| [`gpt2_large_1500_lr1p2e3.py`](molecule_nat_lang/gpt2_large_1500_lr1p2e3.py) | mol_nl GPT-2 large at learning rate 1.2e-3, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 13.5 |  |
| [`gpt2_large_1500_lr3e4.py`](molecule_nat_lang/gpt2_large_1500_lr3e4.py) | mol_nl GPT-2 large at learning rate 3e-4, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 13.7 |  |
| [`gpt2_large_1500_lr6e4.py`](molecule_nat_lang/gpt2_large_1500_lr6e4.py) | mol_nl GPT-2 large at learning rate 6e-4, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 13.6 |  |
| [`gpt2_medium_1500_lr1p2e3.py`](molecule_nat_lang/gpt2_medium_1500_lr1p2e3.py) | mol_nl GPT-2 medium at learning rate 1.2e-3, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 7.7 |  |
| [`gpt2_medium_1500_lr3e4.py`](molecule_nat_lang/gpt2_medium_1500_lr3e4.py) | mol_nl GPT-2 medium at learning rate 3e-4, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 7.7 |  |
| [`gpt2_medium_1500_lr6e4.py`](molecule_nat_lang/gpt2_medium_1500_lr6e4.py) | mol_nl GPT-2 medium at learning rate 6e-4, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 7.7 |  |
| [`gpt2_small_1500_lr1p2e3.py`](molecule_nat_lang/gpt2_small_1500_lr1p2e3.py) | mol_nl GPT-2 small at learning rate 1.2e-3, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 4.3 | 1 |
| [`gpt2_small_1500_lr3e4.py`](molecule_nat_lang/gpt2_small_1500_lr3e4.py) | mol_nl GPT-2 small at learning rate 3e-4, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 4.3 |  |
| [`gpt2_small_1500_lr6e4.py`](molecule_nat_lang/gpt2_small_1500_lr6e4.py) | mol_nl GPT-2 small at learning rate 6e-4, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 4.3 |  |
| [`gpt2_xl_1500_lr1p2e3.py`](molecule_nat_lang/gpt2_xl_1500_lr1p2e3.py) | mol_nl GPT-2 xl at learning rate 1.2e-3, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 27.9 |  |
| [`gpt2_xl_1500_lr3e4.py`](molecule_nat_lang/gpt2_xl_1500_lr3e4.py) | mol_nl GPT-2 xl at learning rate 3e-4, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 30.1 |  |
| [`gpt2_xl_1500_lr6e4.py`](molecule_nat_lang/gpt2_xl_1500_lr6e4.py) | mol_nl GPT-2 xl at learning rate 6e-4, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 25.8 |  |
| [`bert_small_24k_lr1p3e3.py`](molecule_nat_lang/bert_small_24k_lr1p3e3.py) | mol_nl BERT small at 24,000 steps, learning rate 1.3e-3. | 2026-09-25 | 2026-09-25 | 2 / 2 | 98.1 |  |
| [`gpt2_large_1500_lr1p5e4.py`](molecule_nat_lang/gpt2_large_1500_lr1p5e4.py) | mol_nl GPT-2 large at learning rate 1.5e-4, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 13.6 |  |
| [`gpt2_small_1500_lr2p4e3.py`](molecule_nat_lang/gpt2_small_1500_lr2p4e3.py) | mol_nl GPT-2 small at learning rate 2.4e-3, on the 1,500-iteration grid. | 2026-09-25 | 2026-09-25 | 1 / 1 | 4.4 |  |
| [`bert_large_24k_lr1p7e4_seed1.py`](molecule_nat_lang/bert_large_24k_lr1p7e4_seed1.py) | mol_nl BERT large at 24,000 steps, learning rate 1.7e-4, seed 1. | 2026-09-30 | 2026-09-30, 2026-10-06 | 2 / 3 | 319.5 | 1 |
| [`bert_large_24k_lr1p7e4_seed17.py`](molecule_nat_lang/bert_large_24k_lr1p7e4_seed17.py) | mol_nl BERT large at 24,000 steps, learning rate 1.7e-4, seed 17. | 2026-09-30 | 2026-09-30, 2026-10-06 | 2 / 3 | 320.3 | 1 |
| [`bert_medium_24k_lr4p1e4_seed1.py`](molecule_nat_lang/bert_medium_24k_lr4p1e4_seed1.py) | mol_nl BERT medium at 24,000 steps, learning rate 4.1e-4, seed 1. | 2026-09-30 | 2026-09-30 | 2 / 2 | 203.1 | 1 |
| [`bert_medium_24k_lr4p1e4_seed17.py`](molecule_nat_lang/bert_medium_24k_lr4p1e4_seed17.py) | mol_nl BERT medium at 24,000 steps, learning rate 4.1e-4, seed 17. | 2026-09-30 | 2026-09-30 | 1 / 1 | 115.5 | 1 |
| [`bert_small_24k_lr1e3_seed1.py`](molecule_nat_lang/bert_small_24k_lr1e3_seed1.py) | mol_nl BERT small at 24,000 steps, learning rate 1e-3, seed 1. | 2026-09-30 | 2026-09-30 | 2 / 2 | 104.0 | 1 |
| [`bert_small_24k_lr1e3_seed17.py`](molecule_nat_lang/bert_small_24k_lr1e3_seed17.py) | mol_nl BERT small at 24,000 steps, learning rate 1e-3, seed 17. | 2026-09-30 | 2026-09-30 | 2 / 2 | 98.2 | 1 |
| [`bert_xl_24k_lr1p2e4.py`](molecule_nat_lang/bert_xl_24k_lr1p2e4.py) | mol_nl BERT xl at 24,000 steps, learning rate 1.2e-4. | 2026-09-30 | 2026-09-30 | 1 / 1 | 96.6 | 1 |
| [`bert_xl_24k_lr1p7e4.py`](molecule_nat_lang/bert_xl_24k_lr1p7e4.py) | mol_nl BERT xl at 24,000 steps, learning rate 1.7e-4. | 2026-09-30 | 2026-09-30 | 1 / 1 | 96.6 | 1 |
| [`bert_xl_24k_lr8p5e5.py`](molecule_nat_lang/bert_xl_24k_lr8p5e5.py) | mol_nl BERT xl at 24,000 steps, learning rate 8.5e-5. | 2026-09-30 | 2026-09-30 | 1 / 1 | 96.6 | 1 |
| [`gpt2_large_1500_lr3e4_seed1.py`](molecule_nat_lang/gpt2_large_1500_lr3e4_seed1.py) | mol_nl GPT-2 large at 1,500 iterations, learning rate 3e-4, seed 1. | 2026-09-30 | 2026-09-30 | 1 / 1 | 13.5 |  |
| [`gpt2_large_1500_lr3e4_seed17.py`](molecule_nat_lang/gpt2_large_1500_lr3e4_seed17.py) | mol_nl GPT-2 large at 1,500 iterations, learning rate 3e-4, seed 17. | 2026-09-30 | 2026-09-30 | 1 / 1 | 13.6 |  |
| [`gpt2_medium_1500_lr6e4_seed1.py`](molecule_nat_lang/gpt2_medium_1500_lr6e4_seed1.py) | mol_nl GPT-2 medium at 1,500 iterations, learning rate 6e-4, seed 1. | 2026-09-30 | 2026-09-30 | 1 / 1 | 7.8 |  |
| [`gpt2_medium_1500_lr6e4_seed17.py`](molecule_nat_lang/gpt2_medium_1500_lr6e4_seed17.py) | mol_nl GPT-2 medium at 1,500 iterations, learning rate 6e-4, seed 17. | 2026-09-30 | 2026-09-30 | 1 / 1 | 7.8 |  |
| [`gpt2_small_1500_lr1p2e3_seed1.py`](molecule_nat_lang/gpt2_small_1500_lr1p2e3_seed1.py) | mol_nl GPT-2 small at 1,500 iterations, learning rate 1.2e-3, seed 1. | 2026-09-30 | 2026-09-30 | 1 / 1 | 4.4 |  |
| [`gpt2_small_1500_lr1p2e3_seed17.py`](molecule_nat_lang/gpt2_small_1500_lr1p2e3_seed17.py) | mol_nl GPT-2 small at 1,500 iterations, learning rate 1.2e-3, seed 17. | 2026-09-30 | 2026-09-30 | 1 / 1 | 4.5 |  |
| [`gpt2_xl_1500_lr3e4_seed1.py`](molecule_nat_lang/gpt2_xl_1500_lr3e4_seed1.py) | mol_nl GPT-2 xl at 1,500 iterations, learning rate 3e-4, seed 1. | 2026-09-30 | 2026-09-30 | 1 / 1 | 32.2 |  |
| [`gpt2_xl_1500_lr3e4_seed17.py`](molecule_nat_lang/gpt2_xl_1500_lr3e4_seed17.py) | mol_nl GPT-2 xl at 1,500 iterations, learning rate 3e-4, seed 17. | 2026-09-30 | 2026-09-30 | 1 / 1 | 33.6 |  |
| [`bert_xl_24k_lr2p2e5.py`](molecule_nat_lang/bert_xl_24k_lr2p2e5.py) | mol_nl BERT xl at 24,000 steps, learning rate 2.2e-5. | 2026-10-01 | 2026-10-01, 2026-10-22 | 2 / 3 | 572.3 | 1 |
| [`bert_xl_24k_lr3p1e5.py`](molecule_nat_lang/bert_xl_24k_lr3p1e5.py) | mol_nl BERT xl at 24,000 steps, learning rate 3.1e-5. | 2026-10-01 | 2026-10-01, 2026-10-22 | 2 / 3 | 574.0 | 1 |
| [`bert_xl_24k_lr4p3e5.py`](molecule_nat_lang/bert_xl_24k_lr4p3e5.py) | mol_nl BERT xl at 24,000 steps, learning rate 4.3e-5. | 2026-10-01 | 2026-10-01, 2026-10-22 | 2 / 3 | 574.3 | 1 |
| [`bert_xl_24k_lr6e5.py`](molecule_nat_lang/bert_xl_24k_lr6e5.py) | mol_nl BERT xl at 24,000 steps, learning rate 6e-5. | 2026-10-01 | 2026-10-01, 2026-10-22 | 2 / 3 | 572.0 | 1 |
| [`bert_xl_24k_lr8p5e5_both.py`](molecule_nat_lang/bert_xl_24k_lr8p5e5_both.py) | mol_nl BERT xl at 8.5e-5 — longer warmup and tighter clipping | 2026-10-06 | 2026-10-06, 2026-10-22 | 2 / 2 | 160.0 | 2 |
| [`bert_xl_24k_lr8p5e5_clip.py`](molecule_nat_lang/bert_xl_24k_lr8p5e5_clip.py) | mol_nl BERT xl at 8.5e-5 — tighter gradient clipping | 2026-10-06 | 2026-10-06, 2026-10-22 | 2 / 2 | 160.0 | 2 |
| [`bert_xl_24k_lr8p5e5_warmup.py`](molecule_nat_lang/bert_xl_24k_lr8p5e5_warmup.py) | mol_nl BERT xl at 8.5e-5 — longer warmup | 2026-10-06 | 2026-10-06, 2026-10-22 | 2 / 2 | 160.0 | 2 |
| [`gpt2_large_1500_fixedval.py`](molecule_nat_lang/gpt2_large_1500_fixedval.py) | mol_nl GPT-2 large at 3e-4, with the validation set held fixed. | 2026-10-14 | 2026-10-14 | 1 / 1 | 14.1 | 1 |
| [`gpt2_medium_1500_fixedval.py`](molecule_nat_lang/gpt2_medium_1500_fixedval.py) | mol_nl GPT-2 medium at 6e-4, with the validation set held fixed. | 2026-10-14 | 2026-10-14 | 1 / 1 | 8.0 | 1 |
| [`gpt2_small_1500_fixedval.py`](molecule_nat_lang/gpt2_small_1500_fixedval.py) | mol_nl GPT-2 small at 1.2e-3, with the validation set held fixed. | 2026-10-14 | 2026-10-14 | 1 / 1 | 4.4 | 5 |
| [`gpt2_xl_1500_fixedval.py`](molecule_nat_lang/gpt2_xl_1500_fixedval.py) | mol_nl GPT-2 xl at 3e-4, with the validation set held fixed. | 2026-10-14 | 2026-10-14 | 1 / 1 | 32.7 | 1 |
| [`bert_large_24k_rerun.py`](molecule_nat_lang/bert_large_24k_rerun.py) | mol_nl BERT large rerun at 1.7e-4, seed 42, with the evaluation mask held fixed. | 2026-10-14 | 2026-10-14 | 2 / 2 | 322.4 | 1 |
| [`bert_medium_24k_rerun.py`](molecule_nat_lang/bert_medium_24k_rerun.py) | mol_nl BERT medium rerun at 3e-4, seed 42, with the evaluation mask held fixed. | 2026-10-14 | 2026-10-14 | 2 / 2 | 204.4 | 1 |
| [`bert_small_24k_rerun.py`](molecule_nat_lang/bert_small_24k_rerun.py) | mol_nl BERT small rerun at 1e-3, seed 42, with the evaluation mask held fixed. | 2026-10-14 | 2026-10-14 | 2 / 2 | 107.1 | 1 |
| [`gpt2_large_3000.py`](molecule_nat_lang/gpt2_large_3000.py) | mol_nl GPT-2 large at 3e-4, over 3,000 iterations instead of 1,500. | 2026-10-22 | 2026-10-22 | 1 / 1 | 27.4 |  |
| [`gpt2_medium_3000.py`](molecule_nat_lang/gpt2_medium_3000.py) | mol_nl GPT-2 medium at 6e-4, over 3,000 iterations instead of 1,500. | 2026-10-22 | 2026-10-22 | 1 / 1 | 15.3 |  |
| [`gpt2_small_3000.py`](molecule_nat_lang/gpt2_small_3000.py) | mol_nl GPT-2 small at 1.2e-3, over 3,000 iterations instead of 1,500. | 2026-10-22 | 2026-10-22 | 1 / 1 | 8.4 |  |
| [`gpt2_xl_3000.py`](molecule_nat_lang/gpt2_xl_3000.py) | mol_nl GPT-2 xl at 3e-4, over 3,000 iterations instead of 1,500. | 2026-10-22 | 2026-10-22 | 1 / 1 | 52.9 |  |
| [`bert_medium_24k_lr3e4_s42r.py`](molecule_nat_lang/bert_medium_24k_lr3e4_s42r.py) | mol_nl BERT medium at 24,000 steps, learning rate 3e-4, seed 42. | 2026-10-22 | 2026-10-22 | 1 / 1 | 206.6 |  |
| [`bert_medium_24k_lr3e4_seed1.py`](molecule_nat_lang/bert_medium_24k_lr3e4_seed1.py) | mol_nl BERT medium at 24,000 steps, learning rate 3e-4, seed 1. | 2026-10-22 | 2026-10-22 | 1 / 1 | 204.7 |  |
| [`bert_medium_24k_lr3e4_seed17.py`](molecule_nat_lang/bert_medium_24k_lr3e4_seed17.py) | mol_nl BERT medium at 24,000 steps, learning rate 3e-4, seed 17. | 2026-10-22 | 2026-10-22 | 1 / 1 | 200.3 |  |
| [`bert_medium_24k_lr3e4_ext.py`](molecule_nat_lang/bert_medium_24k_lr3e4_ext.py) | mol_nl BERT medium continued past 24,000 steps, to where the validation loss stops | 2026-11-16 | 2026-11-16 | 2 / 2 | 80.3 |  |
| [`bert_large_24k_lr1p7e4_ext.py`](molecule_nat_lang/bert_large_24k_lr1p7e4_ext.py) | mol_nl BERT large continued past 24,000 steps, to where the validation loss stops | 2026-11-16 | 2026-11-16 | 2 / 2 | 125.6 |  |
| [`bert_small_24k_lr1e3_ext.py`](molecule_nat_lang/bert_small_24k_lr1e3_ext.py) | mol_nl BERT small continued past 24,000 steps, to where the validation loss stops | 2026-11-16 | 2026-11-16 | 2 / 2 | 115.6 |  |
| [`gpt2_large_1500_lr3e4_ext.py`](molecule_nat_lang/gpt2_large_1500_lr3e4_ext.py) | mol_nl GPT-2 large continued past 1,500 iterations, to where the validation loss | 2026-11-16 | 2026-11-16 | 1 / 1 | 4.1 |  |
| [`gpt2_medium_1500_lr6e4_ext.py`](molecule_nat_lang/gpt2_medium_1500_lr6e4_ext.py) | mol_nl GPT-2 medium continued past 1,500 iterations, to where the validation loss | 2026-11-16 | 2026-11-16 | 1 / 1 | 6.0 |  |
| [`gpt2_small_1500_lr1p2e3_ext.py`](molecule_nat_lang/gpt2_small_1500_lr1p2e3_ext.py) | mol_nl GPT-2 small continued past 1,500 iterations, to where the validation loss | 2026-11-16 | 2026-11-16 | 1 / 1 | 4.0 |  |
| [`gpt2_xl_1500_lr3e4_ext.py`](molecule_nat_lang/gpt2_xl_1500_lr3e4_ext.py) | mol_nl GPT-2 xl continued past 1,500 iterations, to where the validation loss | 2026-11-16 | 2026-11-16 | 1 / 1 | 23.2 |  |
| [`bert_large_24k_lr1p7e4_extm.py`](molecule_nat_lang/bert_large_24k_lr1p7e4_extm.py) | mol_nl BERT large continued past 24,000 steps, with the optimizer's moments kept. | 2026-11-19 | 2026-11-19 | 1 / 1 | 120.6 |  |
| [`bert_medium_24k_lr3e4_extm.py`](molecule_nat_lang/bert_medium_24k_lr3e4_extm.py) | mol_nl BERT medium continued past 24,000 steps, with the optimizer's moments kept. | 2026-11-19 | 2026-11-19 | 1 / 1 | 78.9 |  |
| [`bert_small_24k_lr1e3_extm.py`](molecule_nat_lang/bert_small_24k_lr1e3_extm.py) | mol_nl BERT small continued past 24,000 steps, with the optimizer's moments kept. | 2026-11-19 | 2026-11-19 | 1 / 1 | 154.0 |  |
| [`bert_small_b1024_lr4p43e4.py`](molecule_nat_lang/bert_small_b1024_lr4p43e4.py) | mol_nl BERT small -- batch 1024, learning rate 4.43e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 34.1 |  |
| [`bert_small_b256_lr2p21e4.py`](molecule_nat_lang/bert_small_b256_lr2p21e4.py) | mol_nl BERT small -- batch 256, learning rate 2.21e-04. | 2026-11-20 | 2026-11-20 | 6 / 6 | 35.1 |  |
| [`bert_small_b256_lr3p16e4.py`](molecule_nat_lang/bert_small_b256_lr3p16e4.py) | mol_nl BERT small -- batch 256, learning rate 3.16e-04. | 2026-11-20 | 2026-11-20 | 6 / 6 | 34.9 |  |
| [`bert_small_b512_lr3p13e4.py`](molecule_nat_lang/bert_small_b512_lr3p13e4.py) | mol_nl BERT small -- batch 512, learning rate 3.13e-04. | 2026-11-20 | 2026-11-20 | 6 / 6 | 34.4 |  |
| [`bert_small_b512_lr4p47e4.py`](molecule_nat_lang/bert_small_b512_lr4p47e4.py) | mol_nl BERT small -- batch 512, learning rate 4.47e-04. | 2026-11-20 | 2026-11-20 | 6 / 6 | 34.4 |  |
| [`bert_medium_b256_lr6p64e5.py`](molecule_nat_lang/bert_medium_b256_lr6p64e5.py) | mol_nl BERT medium -- batch 256, learning rate 6.64e-05. | 2026-11-20 | 2026-11-20 | 6 / 6 | 79.3 |  |
| [`bert_medium_b256_lr9p49e5.py`](molecule_nat_lang/bert_medium_b256_lr9p49e5.py) | mol_nl BERT medium -- batch 256, learning rate 9.49e-05. | 2026-11-20 | 2026-11-20 | 6 / 6 | 79.2 |  |
| [`bert_medium_b512_lr9p39e5.py`](molecule_nat_lang/bert_medium_b512_lr9p39e5.py) | mol_nl BERT medium -- batch 512, learning rate 9.39e-05. | 2026-11-20 | 2026-11-20 | 6 / 6 | 78.4 |  |
| [`bert_small_b1024_lr6p32e4.py`](molecule_nat_lang/bert_small_b1024_lr6p32e4.py) | mol_nl BERT small -- batch 1024, learning rate 6.32e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 34.2 |  |
| [`bert_small_b2048_lr1p25e3.py`](molecule_nat_lang/bert_small_b2048_lr1p25e3.py) | mol_nl BERT small -- batch 2048, learning rate 1.25e-03. | 2026-11-20 | 2026-11-20 | 4 / 4 | 34.1 |  |
| [`bert_small_b2048_lr6p26e4.py`](molecule_nat_lang/bert_small_b2048_lr6p26e4.py) | mol_nl BERT small -- batch 2048, learning rate 6.26e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 34.1 |  |
| [`bert_small_b2048_lr8p94e4.py`](molecule_nat_lang/bert_small_b2048_lr8p94e4.py) | mol_nl BERT small -- batch 2048, learning rate 8.94e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 33.8 | 3 |
| [`bert_small_b4096_lr1p26e3.py`](molecule_nat_lang/bert_small_b4096_lr1p26e3.py) | mol_nl BERT small -- batch 4096, learning rate 1.26e-03. | 2026-11-20 | 2026-11-20 | 4 / 4 | 33.8 |  |
| [`bert_small_b4096_lr1p77e3.py`](molecule_nat_lang/bert_small_b4096_lr1p77e3.py) | mol_nl BERT small -- batch 4096, learning rate 1.77e-03. | 2026-11-20 | 2026-11-20 | 4 / 4 | 33.6 |  |
| [`bert_small_b4096_lr8p85e4.py`](molecule_nat_lang/bert_small_b4096_lr8p85e4.py) | mol_nl BERT small -- batch 4096, learning rate 8.85e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 33.6 |  |
| [`bert_medium_b1024_lr1p33e4.py`](molecule_nat_lang/bert_medium_b1024_lr1p33e4.py) | mol_nl BERT medium -- batch 1024, learning rate 1.33e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 77.6 |  |
| [`bert_medium_b1024_lr1p9e4.py`](molecule_nat_lang/bert_medium_b1024_lr1p9e4.py) | mol_nl BERT medium -- batch 1024, learning rate 1.90e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 77.6 |  |
| [`bert_medium_b2048_lr1p88e4.py`](molecule_nat_lang/bert_medium_b2048_lr1p88e4.py) | mol_nl BERT medium -- batch 2048, learning rate 1.88e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 77.3 |  |
| [`bert_medium_b2048_lr2p68e4.py`](molecule_nat_lang/bert_medium_b2048_lr2p68e4.py) | mol_nl BERT medium -- batch 2048, learning rate 2.68e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 77.3 |  |
| [`bert_medium_b2048_lr3p76e4.py`](molecule_nat_lang/bert_medium_b2048_lr3p76e4.py) | mol_nl BERT medium -- batch 2048, learning rate 3.76e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 77.3 |  |
| [`bert_medium_b4096_lr2p66e4.py`](molecule_nat_lang/bert_medium_b4096_lr2p66e4.py) | mol_nl BERT medium -- batch 4096, learning rate 2.66e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 76.7 |  |
| [`bert_medium_b4096_lr3p79e4.py`](molecule_nat_lang/bert_medium_b4096_lr3p79e4.py) | mol_nl BERT medium -- batch 4096, learning rate 3.79e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 76.8 |  |
| [`bert_medium_b4096_lr5p31e4.py`](molecule_nat_lang/bert_medium_b4096_lr5p31e4.py) | mol_nl BERT medium -- batch 4096, learning rate 5.31e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 76.3 |  |
| [`bert_medium_b512_lr1p34e4.py`](molecule_nat_lang/bert_medium_b512_lr1p34e4.py) | mol_nl BERT medium -- batch 512, learning rate 1.34e-04. | 2026-11-20 | 2026-11-20 | 6 / 6 | 78.2 |  |
| [`bert_large_b1024_lr4p43e5.py`](molecule_nat_lang/bert_large_b1024_lr4p43e5.py) | mol_nl BERT large -- batch 1024, learning rate 4.43e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 130.6 |  |
| [`bert_large_b1024_lr6p32e5.py`](molecule_nat_lang/bert_large_b1024_lr6p32e5.py) | mol_nl BERT large -- batch 1024, learning rate 6.32e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 130.6 |  |
| [`bert_large_b2048_lr6p26e5.py`](molecule_nat_lang/bert_large_b2048_lr6p26e5.py) | mol_nl BERT large -- batch 2048, learning rate 6.26e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 129.9 |  |
| [`bert_large_b2048_lr8p94e5.py`](molecule_nat_lang/bert_large_b2048_lr8p94e5.py) | mol_nl BERT large -- batch 2048, learning rate 8.94e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 129.5 |  |
| [`bert_large_b256_lr2p21e5.py`](molecule_nat_lang/bert_large_b256_lr2p21e5.py) | mol_nl BERT large -- batch 256, learning rate 2.21e-05. | 2026-11-20 | 2026-11-20 | 6 / 6 | 132.6 |  |
| [`bert_large_b256_lr3p16e5.py`](molecule_nat_lang/bert_large_b256_lr3p16e5.py) | mol_nl BERT large -- batch 256, learning rate 3.16e-05. | 2026-11-20 | 2026-11-20 | 6 / 6 | 132.2 |  |
| [`bert_large_b512_lr3p13e5.py`](molecule_nat_lang/bert_large_b512_lr3p13e5.py) | mol_nl BERT large -- batch 512, learning rate 3.13e-05. | 2026-11-20 | 2026-11-20 | 6 / 6 | 132.8 |  |
| [`bert_large_b512_lr4p47e5.py`](molecule_nat_lang/bert_large_b512_lr4p47e5.py) | mol_nl BERT large -- batch 512, learning rate 4.47e-05. | 2026-11-20 | 2026-11-20 | 6 / 6 | 132.6 |  |
| [`bert_large_b2048_lr1p25e4.py`](molecule_nat_lang/bert_large_b2048_lr1p25e4.py) | mol_nl BERT large -- batch 2048, learning rate 1.25e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 129.3 |  |
| [`bert_large_b4096_lr1p26e4.py`](molecule_nat_lang/bert_large_b4096_lr1p26e4.py) | mol_nl BERT large -- batch 4096, learning rate 1.26e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 129.2 |  |
| [`bert_large_b4096_lr1p77e4.py`](molecule_nat_lang/bert_large_b4096_lr1p77e4.py) | mol_nl BERT large -- batch 4096, learning rate 1.77e-04. | 2026-11-20 | 2026-11-20 | 4 / 4 | 128.0 |  |
| [`bert_large_b4096_lr8p85e5.py`](molecule_nat_lang/bert_large_b4096_lr8p85e5.py) | mol_nl BERT large -- batch 4096, learning rate 8.85e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 129.2 |  |
| [`bert_xl_b256_lr6p99e6.py`](molecule_nat_lang/bert_xl_b256_lr6p99e6.py) | mol_nl BERT xl -- batch 256, learning rate 6.99e-06. | 2026-11-20 | 2026-11-20 | 6 / 6 | 261.3 |  |
| [`bert_xl_b256_lr9p99e6.py`](molecule_nat_lang/bert_xl_b256_lr9p99e6.py) | mol_nl BERT xl -- batch 256, learning rate 9.99e-06. | 2026-11-20 | 2026-11-20 | 6 / 6 | 261.2 |  |
| [`bert_xl_b512_lr1p41e5.py`](molecule_nat_lang/bert_xl_b512_lr1p41e5.py) | mol_nl BERT xl -- batch 512, learning rate 1.41e-05. | 2026-11-20 | 2026-11-20 | 6 / 6 | 254.5 |  |
| [`bert_xl_b512_lr9p89e6.py`](molecule_nat_lang/bert_xl_b512_lr9p89e6.py) | mol_nl BERT xl -- batch 512, learning rate 9.89e-06. | 2026-11-20 | 2026-11-20 | 6 / 6 | 254.3 |  |
| [`bert_xl_b1024_lr1p4e5.py`](molecule_nat_lang/bert_xl_b1024_lr1p4e5.py) | mol_nl BERT xl -- batch 1024, learning rate 1.40e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 250.9 |  |
| [`bert_xl_b1024_lr2e5.py`](molecule_nat_lang/bert_xl_b1024_lr2e5.py) | mol_nl BERT xl -- batch 1024, learning rate 2.00e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 250.1 |  |
| [`bert_xl_b2048_lr1p98e5.py`](molecule_nat_lang/bert_xl_b2048_lr1p98e5.py) | mol_nl BERT xl -- batch 2048, learning rate 1.98e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 248.2 |  |
| [`bert_xl_b2048_lr2p83e5.py`](molecule_nat_lang/bert_xl_b2048_lr2p83e5.py) | mol_nl BERT xl -- batch 2048, learning rate 2.83e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 248.3 |  |
| [`bert_xl_b2048_lr3p96e5.py`](molecule_nat_lang/bert_xl_b2048_lr3p96e5.py) | mol_nl BERT xl -- batch 2048, learning rate 3.96e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 248.7 |  |
| [`bert_xl_b4096_lr2p8e5.py`](molecule_nat_lang/bert_xl_b4096_lr2p8e5.py) | mol_nl BERT xl -- batch 4096, learning rate 2.80e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 248.5 |  |
| [`bert_xl_b4096_lr4e5.py`](molecule_nat_lang/bert_xl_b4096_lr4e5.py) | mol_nl BERT xl -- batch 4096, learning rate 4.00e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 247.6 |  |
| [`bert_xl_b4096_lr5p6e5.py`](molecule_nat_lang/bert_xl_b4096_lr5p6e5.py) | mol_nl BERT xl -- batch 4096, learning rate 5.60e-05. | 2026-11-20 | 2026-11-20 | 4 / 4 | 246.8 |  |
| [`gpt2_small_b256_lr1p9e4.py`](molecule_nat_lang/gpt2_small_b256_lr1p9e4.py) | mol_nl GPT-2 small -- batch 256, learning rate 1.90e-04. | 2026-11-20 | 2026-11-20 | 1 / 1 | 12.0 |  |
| [`gpt2_large_b1024_lr1p58e4.py`](molecule_nat_lang/gpt2_large_b1024_lr1p58e4.py) | mol_nl GPT-2 large -- batch 1024, learning rate 1.58e-04. | 2026-11-20 | 2026-11-20 | 2 / 2 | 35.5 |  |
| [`gpt2_large_b2048_lr2p24e4.py`](molecule_nat_lang/gpt2_large_b2048_lr2p24e4.py) | mol_nl GPT-2 large -- batch 2048, learning rate 2.24e-04. | 2026-11-20 | 2026-11-20 | 2 / 2 | 37.9 |  |
| [`gpt2_large_b256_lr7p91e5.py`](molecule_nat_lang/gpt2_large_b256_lr7p91e5.py) | mol_nl GPT-2 large -- batch 256, learning rate 7.91e-05. | 2026-11-20 | 2026-11-20, 2026-11-23 | 2 / 2 | 52.6 |  |
| [`gpt2_large_b4096_lr3p16e4.py`](molecule_nat_lang/gpt2_large_b4096_lr3p16e4.py) | mol_nl GPT-2 large -- batch 4096, learning rate 3.16e-04. | 2026-11-20 | 2026-11-20 | 2 / 2 | 36.8 |  |
| [`gpt2_large_b512_lr1p12e4.py`](molecule_nat_lang/gpt2_large_b512_lr1p12e4.py) | mol_nl GPT-2 large -- batch 512, learning rate 1.12e-04. | 2026-11-20 | 2026-11-20 | 2 / 2 | 38.6 |  |
| [`gpt2_medium_b1024_lr1p9e4.py`](molecule_nat_lang/gpt2_medium_b1024_lr1p9e4.py) | mol_nl GPT-2 medium -- batch 1024, learning rate 1.90e-04. | 2026-11-20 | 2026-11-20 | 1 / 1 | 20.6 |  |
| [`gpt2_medium_b2048_lr2p68e4.py`](molecule_nat_lang/gpt2_medium_b2048_lr2p68e4.py) | mol_nl GPT-2 medium -- batch 2048, learning rate 2.68e-04. | 2026-11-20 | 2026-11-20 | 1 / 1 | 20.6 |  |
| [`gpt2_medium_b256_lr9p49e5.py`](molecule_nat_lang/gpt2_medium_b256_lr9p49e5.py) | mol_nl GPT-2 medium -- batch 256, learning rate 9.49e-05. | 2026-11-20 | 2026-11-20 | 1 / 1 | 20.8 |  |
| [`gpt2_medium_b4096_lr3p79e4.py`](molecule_nat_lang/gpt2_medium_b4096_lr3p79e4.py) | mol_nl GPT-2 medium -- batch 4096, learning rate 3.79e-04. | 2026-11-20 | 2026-11-20 | 1 / 1 | 20.9 |  |
| [`gpt2_medium_b512_lr1p34e4.py`](molecule_nat_lang/gpt2_medium_b512_lr1p34e4.py) | mol_nl GPT-2 medium -- batch 512, learning rate 1.34e-04. | 2026-11-20 | 2026-11-20 | 1 / 1 | 20.7 |  |
| [`gpt2_small_b1024_lr3p79e4.py`](molecule_nat_lang/gpt2_small_b1024_lr3p79e4.py) | mol_nl GPT-2 small -- batch 1024, learning rate 3.79e-04. | 2026-11-20 | 2026-11-20 | 1 / 1 | 11.8 |  |
| [`gpt2_small_b2048_lr5p37e4.py`](molecule_nat_lang/gpt2_small_b2048_lr5p37e4.py) | mol_nl GPT-2 small -- batch 2048, learning rate 5.37e-04. | 2026-11-20 | 2026-11-20 | 1 / 1 | 11.9 |  |
| [`gpt2_small_b4096_lr7p59e4.py`](molecule_nat_lang/gpt2_small_b4096_lr7p59e4.py) | mol_nl GPT-2 small -- batch 4096, learning rate 7.59e-04. | 2026-11-20 | 2026-11-20 | 1 / 1 | 11.9 |  |
| [`gpt2_small_b512_lr2p68e4.py`](molecule_nat_lang/gpt2_small_b512_lr2p68e4.py) | mol_nl GPT-2 small -- batch 512, learning rate 2.68e-04. | 2026-11-20 | 2026-11-20 | 1 / 1 | 11.9 |  |
| [`gpt2_xl_b1024_lr1p26e4.py`](molecule_nat_lang/gpt2_xl_b1024_lr1p26e4.py) | mol_nl GPT-2 xl -- batch 1024, learning rate 1.26e-04. | 2026-11-20 | 2026-11-20, 2026-11-23, 2026-11-24 | 3 / 3 | 84.2 |  |
| [`gpt2_xl_b256_lr6p32e5.py`](molecule_nat_lang/gpt2_xl_b256_lr6p32e5.py) | mol_nl GPT-2 xl -- batch 256, learning rate 6.32e-05. | 2026-11-20 | 2026-11-20, 2026-11-24 | 2 / 2 | 118.1 |  |
| [`gpt2_xl_b512_lr8p94e5.py`](molecule_nat_lang/gpt2_xl_b512_lr8p94e5.py) | mol_nl GPT-2 xl -- batch 512, learning rate 8.94e-05. | 2026-11-20 | 2026-11-20, 2026-11-24 | 2 / 2 | 117.7 |  |
| [`gpt2_xl_b2048_lr1p79e4.py`](molecule_nat_lang/gpt2_xl_b2048_lr1p79e4.py) | mol_nl GPT-2 xl -- batch 2048, learning rate 1.79e-04. | 2026-11-20 | 2026-11-20, 2026-11-24 | 2 / 2 | 118.6 |  |
| [`gpt2_xl_b4096_lr2p53e4.py`](molecule_nat_lang/gpt2_xl_b4096_lr2p53e4.py) | mol_nl GPT-2 xl -- batch 4096, learning rate 2.53e-04. | 2026-11-20 | 2026-11-20, 2026-11-24 | 2 / 2 | 119.0 |  |
| [`bert_small_b2048_lr8p94e4_m16.py`](molecule_nat_lang/bert_small_b2048_lr8p94e4_m16.py) | mol_nl BERT small -- batch 2048, learning rate 8.94e-04. | 2026-11-26 | 2026-11-26 | 1 / 2 | 40.0 |  |
| [`bert_small_b2048_lr8p94e4_m32.py`](molecule_nat_lang/bert_small_b2048_lr8p94e4_m32.py) | mol_nl BERT small -- batch 2048, learning rate 8.94e-04. | 2026-11-26 | 2026-11-26 | 1 / 2 | 36.3 |  |
| [`bert_medium_b256_lr3p79e4.py`](molecule_nat_lang/bert_medium_b256_lr3p79e4.py) | mol_nl BERT medium -- batch 256, learning rate 3.79e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 78.2 |  |
| [`bert_medium_b512_lr5p37e4.py`](molecule_nat_lang/bert_medium_b512_lr5p37e4.py) | mol_nl BERT medium -- batch 512, learning rate 5.37e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 77.7 |  |
| [`bert_large_b1024_lr2p53e4.py`](molecule_nat_lang/bert_large_b1024_lr2p53e4.py) | mol_nl BERT large -- batch 1024, learning rate 2.53e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 130.2 |  |
| [`bert_large_b256_lr1p26e4.py`](molecule_nat_lang/bert_large_b256_lr1p26e4.py) | mol_nl BERT large -- batch 256, learning rate 1.26e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 136.0 |  |
| [`bert_large_b512_lr1p79e4.py`](molecule_nat_lang/bert_large_b512_lr1p79e4.py) | mol_nl BERT large -- batch 512, learning rate 1.79e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 132.0 |  |
| [`bert_medium_b1024_lr7p59e4.py`](molecule_nat_lang/bert_medium_b1024_lr7p59e4.py) | mol_nl BERT medium -- batch 1024, learning rate 7.59e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 77.0 |  |
| [`bert_medium_b2048_lr1p07e3.py`](molecule_nat_lang/bert_medium_b2048_lr1p07e3.py) | mol_nl BERT medium -- batch 2048, learning rate 1.07e-03. | 2026-11-26 | 2026-11-27 | 2 / 2 | 76.5 |  |
| [`bert_large_b2048_lr3p58e4.py`](molecule_nat_lang/bert_large_b2048_lr3p58e4.py) | mol_nl BERT large -- batch 2048, learning rate 3.58e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 128.7 |  |
| [`bert_xl_b256_lr4e5.py`](molecule_nat_lang/bert_xl_b256_lr4e5.py) | mol_nl BERT xl -- batch 256, learning rate 4.00e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 261.1 |  |
| [`bert_xl_b512_lr5p65e5.py`](molecule_nat_lang/bert_xl_b512_lr5p65e5.py) | mol_nl BERT xl -- batch 512, learning rate 5.65e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 254.2 |  |
| [`bert_xl_b1024_lr7p99e5.py`](molecule_nat_lang/bert_xl_b1024_lr7p99e5.py) | mol_nl BERT xl -- batch 1024, learning rate 7.99e-05. | 2026-11-26 | 2026-11-27 | 2 / 2 | 250.3 |  |
| [`bert_xl_b2048_lr1p13e4.py`](molecule_nat_lang/bert_xl_b2048_lr1p13e4.py) | mol_nl BERT xl -- batch 2048, learning rate 1.13e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 247.0 |  |
| [`bert_medium_b256_lr1p33e4.py`](molecule_nat_lang/bert_medium_b256_lr1p33e4.py) | mol_nl BERT medium -- batch 256, learning rate 1.33e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 79.2 |  |
| [`bert_medium_b256_lr1p9e4.py`](molecule_nat_lang/bert_medium_b256_lr1p9e4.py) | mol_nl BERT medium -- batch 256, learning rate 1.90e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 79.3 |  |
| [`bert_medium_b256_lr2p66e4.py`](molecule_nat_lang/bert_medium_b256_lr2p66e4.py) | mol_nl BERT medium -- batch 256, learning rate 2.66e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 79.1 |  |
| [`bert_large_b256_lr4p43e5.py`](molecule_nat_lang/bert_large_b256_lr4p43e5.py) | mol_nl BERT large -- batch 256, learning rate 4.43e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 133.1 |  |
| [`bert_large_b256_lr6p32e5.py`](molecule_nat_lang/bert_large_b256_lr6p32e5.py) | mol_nl BERT large -- batch 256, learning rate 6.32e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 132.8 |  |
| [`bert_large_b256_lr8p85e5.py`](molecule_nat_lang/bert_large_b256_lr8p85e5.py) | mol_nl BERT large -- batch 256, learning rate 8.85e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 132.0 |  |
| [`bert_large_b512_lr6p26e5.py`](molecule_nat_lang/bert_large_b512_lr6p26e5.py) | mol_nl BERT large -- batch 512, learning rate 6.26e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 133.6 |  |
| [`bert_large_b512_lr8p94e5.py`](molecule_nat_lang/bert_large_b512_lr8p94e5.py) | mol_nl BERT large -- batch 512, learning rate 8.94e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 133.4 |  |
| [`bert_medium_b1024_lr2p66e4.py`](molecule_nat_lang/bert_medium_b1024_lr2p66e4.py) | mol_nl BERT medium -- batch 1024, learning rate 2.66e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 77.9 |  |
| [`bert_medium_b1024_lr3p79e4.py`](molecule_nat_lang/bert_medium_b1024_lr3p79e4.py) | mol_nl BERT medium -- batch 1024, learning rate 3.79e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 77.8 |  |
| [`bert_medium_b1024_lr5p31e4.py`](molecule_nat_lang/bert_medium_b1024_lr5p31e4.py) | mol_nl BERT medium -- batch 1024, learning rate 5.31e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 76.9 |  |
| [`bert_medium_b2048_lr5p37e4.py`](molecule_nat_lang/bert_medium_b2048_lr5p37e4.py) | mol_nl BERT medium -- batch 2048, learning rate 5.37e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 76.5 |  |
| [`bert_medium_b2048_lr7p51e4.py`](molecule_nat_lang/bert_medium_b2048_lr7p51e4.py) | mol_nl BERT medium -- batch 2048, learning rate 7.51e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 76.3 |  |
| [`bert_medium_b512_lr1p88e4.py`](molecule_nat_lang/bert_medium_b512_lr1p88e4.py) | mol_nl BERT medium -- batch 512, learning rate 1.88e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 78.4 |  |
| [`bert_medium_b512_lr2p68e4.py`](molecule_nat_lang/bert_medium_b512_lr2p68e4.py) | mol_nl BERT medium -- batch 512, learning rate 2.68e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 78.0 |  |
| [`bert_medium_b512_lr3p76e4.py`](molecule_nat_lang/bert_medium_b512_lr3p76e4.py) | mol_nl BERT medium -- batch 512, learning rate 3.76e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 77.7 |  |
| [`bert_large_b1024_lr1p26e4.py`](molecule_nat_lang/bert_large_b1024_lr1p26e4.py) | mol_nl BERT large -- batch 1024, learning rate 1.26e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 131.0 |  |
| [`bert_large_b1024_lr1p77e4.py`](molecule_nat_lang/bert_large_b1024_lr1p77e4.py) | mol_nl BERT large -- batch 1024, learning rate 1.77e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 131.0 |  |
| [`bert_large_b1024_lr8p85e5.py`](molecule_nat_lang/bert_large_b1024_lr8p85e5.py) | mol_nl BERT large -- batch 1024, learning rate 8.85e-05. | 2026-11-26 | 2026-11-27 | 2 / 2 | 130.6 |  |
| [`bert_large_b2048_lr1p79e4.py`](molecule_nat_lang/bert_large_b2048_lr1p79e4.py) | mol_nl BERT large -- batch 2048, learning rate 1.79e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 130.1 |  |
| [`bert_large_b2048_lr2p5e4.py`](molecule_nat_lang/bert_large_b2048_lr2p5e4.py) | mol_nl BERT large -- batch 2048, learning rate 2.50e-04. | 2026-11-26 | 2026-11-27 | 2 / 2 | 130.1 |  |
| [`bert_large_b512_lr1p25e4.py`](molecule_nat_lang/bert_large_b512_lr1p25e4.py) | mol_nl BERT large -- batch 512, learning rate 1.25e-04. | 2026-11-26 | 2026-11-27 | 3 / 3 | 131.8 |  |
| [`bert_xl_b1024_lr2p8e5.py`](molecule_nat_lang/bert_xl_b1024_lr2p8e5.py) | mol_nl BERT xl -- batch 1024, learning rate 2.80e-05. | 2026-11-26 | 2026-11-27 | 2 / 2 | 250.6 |  |
| [`bert_xl_b1024_lr4e5.py`](molecule_nat_lang/bert_xl_b1024_lr4e5.py) | mol_nl BERT xl -- batch 1024, learning rate 4.00e-05. | 2026-11-26 | 2026-11-27 | 2 / 2 | 250.6 |  |
| [`bert_xl_b256_lr1p4e5.py`](molecule_nat_lang/bert_xl_b256_lr1p4e5.py) | mol_nl BERT xl -- batch 256, learning rate 1.40e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 261.9 |  |
| [`bert_xl_b256_lr2e5.py`](molecule_nat_lang/bert_xl_b256_lr2e5.py) | mol_nl BERT xl -- batch 256, learning rate 2.00e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 261.9 |  |
| [`bert_xl_b256_lr2p8e5.py`](molecule_nat_lang/bert_xl_b256_lr2p8e5.py) | mol_nl BERT xl -- batch 256, learning rate 2.80e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 259.1 |  |
| [`bert_xl_b512_lr1p98e5.py`](molecule_nat_lang/bert_xl_b512_lr1p98e5.py) | mol_nl BERT xl -- batch 512, learning rate 1.98e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 255.0 |  |
| [`bert_xl_b512_lr2p83e5.py`](molecule_nat_lang/bert_xl_b512_lr2p83e5.py) | mol_nl BERT xl -- batch 512, learning rate 2.83e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 255.0 |  |
| [`bert_xl_b512_lr3p96e5.py`](molecule_nat_lang/bert_xl_b512_lr3p96e5.py) | mol_nl BERT xl -- batch 512, learning rate 3.96e-05. | 2026-11-26 | 2026-11-27 | 3 / 3 | 253.8 |  |
| [`bert_xl_b1024_lr5p6e5.py`](molecule_nat_lang/bert_xl_b1024_lr5p6e5.py) | mol_nl BERT xl -- batch 1024, learning rate 5.60e-05. | 2026-11-26 | 2026-11-27 | 2 / 2 | 252.2 |  |
| [`bert_xl_b2048_lr5p65e5.py`](molecule_nat_lang/bert_xl_b2048_lr5p65e5.py) | mol_nl BERT xl -- batch 2048, learning rate 5.65e-05. | 2026-11-26 | 2026-11-27 | 2 / 2 | 248.3 |  |
| [`bert_xl_b2048_lr7p91e5.py`](molecule_nat_lang/bert_xl_b2048_lr7p91e5.py) | mol_nl BERT xl -- batch 2048, learning rate 7.91e-05. | 2026-11-26 | 2026-11-27 | 2 / 2 | 246.6 |  |
| [`bert_small_b1024_lr3p16e4.py`](molecule_nat_lang/bert_small_b1024_lr3p16e4.py) | mol_nl BERT small -- batch 1024, learning rate 3.16e-04. | 2026-11-30 | 2026-12-01 | 2 / 2 | 34.2 |  |
| [`bert_small_b256_lr1p58e4.py`](molecule_nat_lang/bert_small_b256_lr1p58e4.py) | mol_nl BERT small -- batch 256, learning rate 1.58e-04. | 2026-11-30 | 2026-12-01 | 3 / 3 | 35.3 |  |
| [`bert_small_b512_lr2p24e4.py`](molecule_nat_lang/bert_small_b512_lr2p24e4.py) | mol_nl BERT small -- batch 512, learning rate 2.24e-04. | 2026-11-30 | 2026-12-01 | 3 / 3 | 34.8 |  |
| [`bert_xl_b512_lr7p91e5.py`](molecule_nat_lang/bert_xl_b512_lr7p91e5.py) | mol_nl BERT xl -- batch 512, learning rate 7.91e-05. | 2026-12-04 | 2026-12-04 | 3 / 3 | 252.7 |  |
| [`bert_xl_b4096_lr2e5.py`](molecule_nat_lang/bert_xl_b4096_lr2e5.py) | mol_nl BERT xl -- batch 4096, learning rate 2.00e-05. | 2026-12-08 | 2026-12-08 | 1 / 2 | 248.8 |  |
| [`bert_xl_24k_lr6e5_extm36k.py`](molecule_nat_lang/bert_xl_24k_lr6e5_extm36k.py) | mol_nl BERT xl continued from 24,000 to 36,000 steps, with the optimizer's moments kept. | 2026-12-23 | 2026-12-23, 2026-12-25 | 3 / 3 | 285.0 |  |
| [`bert_large_24k.py`](molecule_nat_lang/bert_large_24k.py) | mol_nl BERT large at 24,000 steps -- the schedule the 2026-09-25 order asks for. | 2026-09-25 |  |  |  |  |
| [`bert_medium_24k.py`](molecule_nat_lang/bert_medium_24k.py) | mol_nl BERT medium at 24,000 steps -- the schedule the 2026-09-25 order asks for. | 2026-09-25 |  |  |  |  |
| [`bert_mol_instructions_large.py`](molecule_nat_lang/bert_mol_instructions_large.py) | BERT (large) fine-tuning config for Mol-Instructions | 2026-04-30 |  |  |  |  |
| [`bert_mol_instructions_medium.py`](molecule_nat_lang/bert_mol_instructions_medium.py) | BERT (medium) fine-tuning config for Mol-Instructions | 2026-04-30 |  |  |  |  |
| [`bert_mol_instructions_small.py`](molecule_nat_lang/bert_mol_instructions_small.py) | BERT (small) fine-tuning config for Mol-Instructions | 2026-04-30 |  |  |  |  |
| [`bert_small_24k.py`](molecule_nat_lang/bert_small_24k.py) | mol_nl BERT small at 24,000 steps -- the schedule the 2026-09-25 order asks for. | 2026-09-25 |  |  |  |  |
| [`bert_small_b1024_lr1p58e4.py`](molecule_nat_lang/bert_small_b1024_lr1p58e4.py) | mol_nl BERT small -- batch 1024, learning rate 1.58e-04. | 2026-11-30 |  |  |  |  |
| [`bert_small_b1024_lr2p21e4.py`](molecule_nat_lang/bert_small_b1024_lr2p21e4.py) | mol_nl BERT small -- batch 1024, learning rate 2.21e-04. | 2026-11-30 |  |  |  |  |
| [`bert_small_b256_lr1p11e4.py`](molecule_nat_lang/bert_small_b256_lr1p11e4.py) | mol_nl BERT small -- batch 256, learning rate 1.11e-04. | 2026-11-30 |  |  |  |  |
| [`bert_small_b256_lr7p91e5.py`](molecule_nat_lang/bert_small_b256_lr7p91e5.py) | mol_nl BERT small -- batch 256, learning rate 7.91e-05. | 2026-11-30 |  |  |  |  |
| [`bert_small_b512_lr1p12e4.py`](molecule_nat_lang/bert_small_b512_lr1p12e4.py) | mol_nl BERT small -- batch 512, learning rate 1.12e-04. | 2026-11-30 |  |  |  |  |
| [`bert_small_b512_lr1p57e4.py`](molecule_nat_lang/bert_small_b512_lr1p57e4.py) | mol_nl BERT small -- batch 512, learning rate 1.57e-04. | 2026-11-30 |  |  |  |  |
| [`bert_xl.py`](molecule_nat_lang/bert_xl.py) | mol_nl BERT xl -- the size above large. | 2026-06-25 |  |  |  | 1 |
| [`bert_xl_24k.py`](molecule_nat_lang/bert_xl_24k.py) | mol_nl BERT xl at 24,000 steps, on the schedule the other sizes ran. | 2026-09-30 |  |  |  | 1 |
| [`gpt2_large_1500.py`](molecule_nat_lang/gpt2_large_1500.py) | mol_nl GPT-2 large on the 1,500-iteration grid schedule (2026-09-25 order §4). | 2026-09-25 |  |  |  |  |
| [`gpt2_medium_1500.py`](molecule_nat_lang/gpt2_medium_1500.py) | mol_nl GPT-2 medium on the 1,500-iteration grid schedule (2026-09-25 order §4). | 2026-09-25 |  |  |  |  |
| [`gpt2_mol_instructions_large.py`](molecule_nat_lang/gpt2_mol_instructions_large.py) | GPT-2 (large) fine-tuning config for Mol-Instructions | 2026-04-30 |  |  |  |  |
| [`gpt2_mol_instructions_medium.py`](molecule_nat_lang/gpt2_mol_instructions_medium.py) | GPT-2 (medium) fine-tuning config for Mol-Instructions | 2026-04-30 |  |  |  |  |
| [`gpt2_mol_instructions_small.py`](molecule_nat_lang/gpt2_mol_instructions_small.py) | GPT-2 (small) fine-tuning config for Mol-Instructions | 2026-04-30 |  |  |  |  |
| [`gpt2_mol_instructions_xl.py`](molecule_nat_lang/gpt2_mol_instructions_xl.py) | GPT-2 (xl) fine-tuning config for Mol-Instructions | 2026-04-30 |  |  |  |  |
| [`gpt2_small_1500.py`](molecule_nat_lang/gpt2_small_1500.py) | mol_nl GPT-2 small on the 1,500-iteration grid schedule (2026-09-25 order §4). | 2026-09-25 |  |  |  |  |
| [`gpt2_small_extend.py`](molecule_nat_lang/gpt2_small_extend.py) | Resume molecule_nat_lang × gpt2-small from iter 6000 with a constant LR. | 2026-06-08 |  |  |  |  |
| [`gpt2_xl_1500.py`](molecule_nat_lang/gpt2_xl_1500.py) | mol_nl GPT-2 xl on the 1,500-iteration grid schedule (2026-09-25 order §4). | 2026-09-25 |  |  |  |  |
| [`llama_large.py`](molecule_nat_lang/llama_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_medium.py`](molecule_nat_lang/llama_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_small.py`](molecule_nat_lang/llama_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_small_extend.py`](molecule_nat_lang/llama_small_extend.py) | Resume molecule_nat_lang × llama-small from iter 6000 with a constant LR. | 2026-06-08 |  |  |  |  |
| [`llama_xl.py`](molecule_nat_lang/llama_xl.py) | Llama-style decoder XL config for molecule_nat_lang. | 2026-07-16 |  |  |  |  |
| [`roberta_large.py`](molecule_nat_lang/roberta_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`roberta_medium.py`](molecule_nat_lang/roberta_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`roberta_small.py`](molecule_nat_lang/roberta_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |

## protein_sequence

Ordered by first launch; configs with no training job in the record come last.

| Config | Description | Added | Launched on | Jobs | GPU-h | Other uses |
|---|---|---|---|---:|---:|---:|
| [`gpt2_small.py`](protein_sequence/gpt2_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-08-01 … 2026-09-29 (6 days) | 20 / 20 | 199.6 |  |
| [`bert_small.py`](protein_sequence/bert_small.py) | config for training BERT on protein sequences using ESM tokenizer | 2026-04-30 | 2026-08-01 … 2026-09-17 (12 days) | 19 / 19 | 508.0 | 3 |
| [`gpt2_medium.py`](protein_sequence/gpt2_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-08-04, 2026-09-08 | 10 / 10 | 944.1 |  |
| [`bert_large.py`](protein_sequence/bert_large.py) | config for training BERT on protein sequences using ESM tokenizer | 2026-04-30 | 2026-08-05, 2026-09-17 | 3 / 3 | 288.4 | 3 |
| [`bert_medium.py`](protein_sequence/bert_medium.py) | config for training BERT on protein sequences using ESM tokenizer | 2026-04-30 | 2026-08-05 | 2 / 2 | 176.2 | 3 |
| [`gpt2_large.py`](protein_sequence/gpt2_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-08-05, 2026-09-08 | 4 / 4 | 928.7 |  |
| [`gpt2_xl.py`](protein_sequence/gpt2_xl.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-08-05, 2026-09-08, 2026-09-13 | 13 / 13 | 4,457.3 |  |
| [`bert_small_mlm015_diag.py`](protein_sequence/bert_small_mlm015_diag.py) | config for training BERT on protein sequences using ESM tokenizer | 2026-11-11 | 2026-08-21 | 2 / 2 | 47.9 |  |
| [`bert_small_esmopt_diag.py`](protein_sequence/bert_small_esmopt_diag.py) | DIAGNOSTIC config (untracked): protein bert-small with the ESM-standard MLM optimizer. | 2026-11-11 | 2026-08-25, 2026-08-27 | 2 / 2 | 380.0 |  |
| [`bert_small_esmopt_lr4e4_diag.py`](protein_sequence/bert_small_esmopt_lr4e4_diag.py) | DIAGNOSTIC config (untracked): protein bert-small with the ESM-standard MLM optimizer. | 2026-11-11 | 2026-08-27 | 1 / 1 | 287.4 |  |
| [`bert_small_esmopt_caseA_lr1e4.py`](protein_sequence/bert_small_esmopt_caseA_lr1e4.py) | DIAGNOSTIC config (untracked): protein bert-small with the ESM-standard MLM optimizer. | 2026-11-11 | 2026-09-02, 2026-09-11 | 10 / 10 | 380.0 |  |
| [`bert_small_esmopt_caseC_mask040.py`](protein_sequence/bert_small_esmopt_caseC_mask040.py) | DIAGNOSTIC config (untracked): protein bert-small with the ESM-standard MLM optimizer. | 2026-11-11 | 2026-09-02 | 2 / 2 | 248.2 |  |
| [`bert_small_tput_bf16.py`](protein_sequence/bert_small_tput_bf16.py) | Throughput measurement: the protein_sequence small base config with bf16 on. | 2026-09-17 | 2026-09-17 | 1 / 1 | 5.6 | 4 |
| [`bert_large_tput_bf16.py`](protein_sequence/bert_large_tput_bf16.py) | Throughput measurement: the protein_sequence large base config with bf16 on. | 2026-09-17 | 2026-09-17 | 4 / 4 | 12.2 | 4 |
| [`bert_large_lr1e3.py`](protein_sequence/bert_large_lr1e3.py) | protein BERT learning-rate grid — large, point 3/3 (lr 1e-3). Grid arm; reproduces one run. | 2026-09-16 | 2026-09-17 | 4 / 4 | 443.5 | 1 |
| [`bert_large_lr1e4.py`](protein_sequence/bert_large_lr1e4.py) | protein BERT learning-rate grid — large, point 1/3 (lr 1e-4). Grid arm; reproduces one run. | 2026-09-16 | 2026-09-17 | 4 / 4 | 444.0 | 1 |
| [`bert_large_lr3e4.py`](protein_sequence/bert_large_lr3e4.py) | protein BERT learning-rate grid — large, point 2/3 (lr 3e-4). Grid arm; reproduces one run. | 2026-09-16 | 2026-09-17 | 4 / 4 | 457.7 | 1 |
| [`bert_medium_lr1e4.py`](protein_sequence/bert_medium_lr1e4.py) | protein BERT learning-rate grid — medium, point 1/3 (lr 1e-4). Grid arm; reproduces one run. | 2026-09-16 | 2026-09-17 | 3 / 3 | 315.2 | 2 |
| [`bert_medium_lr1e3.py`](protein_sequence/bert_medium_lr1e3.py) | protein BERT learning-rate grid — medium, point 3/3 (lr 1e-3). Grid arm; reproduces one run. | 2026-09-16 | 2026-09-17 | 3 / 3 | 290.4 | 1 |
| [`bert_medium_lr3e4.py`](protein_sequence/bert_medium_lr3e4.py) | protein BERT learning-rate grid — medium, point 2/3 (lr 3e-4). Grid arm; reproduces one run. | 2026-09-16 | 2026-09-17 | 3 / 3 | 286.3 | 1 |
| [`bert_small_lr1e3.py`](protein_sequence/bert_small_lr1e3.py) | protein BERT learning-rate grid — small, point 3/3 (lr 1e-3). Grid arm; reproduces one run. | 2026-09-16 | 2026-09-17 | 2 / 2 | 150.5 | 3 |
| [`bert_small_lr1e4.py`](protein_sequence/bert_small_lr1e4.py) | protein BERT learning-rate grid — small, point 1/3 (lr 1e-4). Grid arm; reproduces one run. | 2026-09-16 | 2026-09-17 | 2 / 2 | 166.9 | 1 |
| [`bert_small_lr3e4.py`](protein_sequence/bert_small_lr3e4.py) | protein BERT learning-rate grid — small, point 2/3 (lr 3e-4). Grid arm; reproduces one run. | 2026-09-16 | 2026-09-17 | 2 / 2 | 158.5 | 5 |
| [`bert_large_lr5e5.py`](protein_sequence/bert_large_lr5e5.py) | protein BERT LR grid-fill — large, lr 5e-5 (below 1e-4, 2x steps down). | 2026-09-25 | 2026-09-25 | 2 / 2 | 397.7 |  |
| [`bert_large_lr1p2e5.py`](protein_sequence/bert_large_lr1p2e5.py) | protein BERT LR grid-fill — large, lr 1.2e-5 (below 1e-4, 2x steps down). | 2026-09-25 | 2026-09-25 | 4 / 4 | 451.2 |  |
| [`bert_large_lr2p5e5.py`](protein_sequence/bert_large_lr2p5e5.py) | protein BERT LR grid-fill — large, lr 2.5e-5 (below 1e-4, 2x steps down). | 2026-09-25 | 2026-09-25 | 4 / 4 | 450.5 |  |
| [`bert_medium_lr1p3e4.py`](protein_sequence/bert_medium_lr1p3e4.py) | protein BERT LR grid-fill — medium, lr 1.3e-4 (between 1e-4 and 3e-4, log-quartered). | 2026-09-25 | 2026-09-25 | 3 / 3 | 282.2 |  |
| [`bert_medium_lr1p7e4.py`](protein_sequence/bert_medium_lr1p7e4.py) | protein BERT LR grid-fill — medium, lr 1.7e-4 (between 1e-4 and 3e-4, log-quartered). | 2026-09-25 | 2026-09-25 | 3 / 3 | 300.4 |  |
| [`bert_medium_lr2p3e4.py`](protein_sequence/bert_medium_lr2p3e4.py) | protein BERT LR grid-fill — medium, lr 2.3e-4 (between 1e-4 and 3e-4, log-quartered). | 2026-09-25 | 2026-09-25 | 3 / 3 | 299.5 |  |
| [`bert_small_lr4p1e4.py`](protein_sequence/bert_small_lr4p1e4.py) | protein BERT LR grid-fill — small, lr 4.1e-4 (between 3e-4 and 1e-3, log-quartered). | 2026-09-25 | 2026-09-25 | 2 / 2 | 149.1 |  |
| [`bert_small_lr5p5e4.py`](protein_sequence/bert_small_lr5p5e4.py) | protein BERT LR grid-fill — small, lr 5.5e-4 (between 3e-4 and 1e-3, log-quartered). | 2026-09-25 | 2026-09-25 | 2 / 2 | 144.4 |  |
| [`bert_small_lr7p4e4.py`](protein_sequence/bert_small_lr7p4e4.py) | protein BERT LR grid-fill — small, lr 7.4e-4 (between 3e-4 and 1e-3, log-quartered). | 2026-09-25 | 2026-09-25 | 2 / 2 | 153.9 |  |
| [`gpt2_large_lr1p2e3.py`](protein_sequence/gpt2_large_lr1p2e3.py) | protein GPT-2 — large, lr 1.2e-3. protein-order-2026-09-25 §4: probe one grid step | 2026-09-25 | 2026-09-25 | 2 / 2 | 407.0 |  |
| [`gpt2_medium_lr1p2e3.py`](protein_sequence/gpt2_medium_lr1p2e3.py) | protein GPT-2 — medium, lr 1.2e-3. protein-order-2026-09-25 §4: probe one grid step | 2026-09-25 | 2026-09-25 | 2 / 2 | 172.4 |  |
| [`gpt2_small_lr1p2e3.py`](protein_sequence/gpt2_small_lr1p2e3.py) | protein GPT-2 — small, lr 1.2e-3. protein-order-2026-09-25 §4: probe one grid step | 2026-09-25 | 2026-09-25 | 2 / 2 | 167.8 |  |
| [`gpt2_xl_lr1p2e3.py`](protein_sequence/gpt2_xl_lr1p2e3.py) | protein GPT-2 — xl, lr 1.2e-3. protein-order-2026-09-25 §4: probe one grid step | 2026-09-25 | 2026-09-25, 2026-10-13 | 4 / 4 | 882.7 |  |
| [`bert_large_lr3p5e5.py`](protein_sequence/bert_large_lr3p5e5.py) | protein BERT LR grid-fill — large, lr 3.5e-5 (log-midpoint of the 2.5e-5..5e-5 boundary). | 2026-09-30 | 2026-09-30 | 2 / 2 | 448.8 |  |
| [`bert_xl.py`](protein_sequence/bert_xl.py) | config for training BERT on protein sequences using ESM tokenizer | 2026-06-25 | 2026-09-30 | 1 / 1 | 0.3 |  |
| [`bert_xl_lr1p2e5.py`](protein_sequence/bert_xl_lr1p2e5.py) | protein BERT xl LR grid — lr 1.2e-5 (upper: collapses -> boundary bracketed). | 2026-09-30 | 2026-09-30 | 3 / 3 | 808.8 |  |
| [`bert_xl_lr5p5e6.py`](protein_sequence/bert_xl_lr5p5e6.py) | protein BERT xl LR grid — lr 5.5e-6 (lower). | 2026-09-30 | 2026-09-30 | 3 / 3 | 809.1 |  |
| [`bert_xl_lr8e6.py`](protein_sequence/bert_xl_lr8e6.py) | protein BERT xl LR grid — lr 8e-6 (predicted boundary). | 2026-09-30 | 2026-09-30 | 3 / 3 | 809.4 |  |
| [`bert_large_lr5e5_s1.py`](protein_sequence/bert_large_lr5e5_s1.py) | protein BERT seed-variance — large, lr 5e-5, seed 1. | 2026-10-01 | 2026-10-01 | 4 / 4 | 448.6 |  |
| [`bert_large_lr5e5_s17.py`](protein_sequence/bert_large_lr5e5_s17.py) | protein BERT seed-variance — large, lr 5e-5, seed 17. | 2026-10-01 | 2026-10-01 | 4 / 4 | 443.9 |  |
| [`bert_medium_lr1p3e4_s1.py`](protein_sequence/bert_medium_lr1p3e4_s1.py) | protein BERT seed-variance — medium, lr 1.3e-4, seed 1. | 2026-10-01 | 2026-10-01 | 1 / 2 | 276.7 |  |
| [`bert_medium_lr1p3e4_s17.py`](protein_sequence/bert_medium_lr1p3e4_s17.py) | protein BERT seed-variance — medium, lr 1.3e-4, seed 17. | 2026-10-01 | 2026-10-01 | 1 / 2 | 288.5 |  |
| [`bert_small_lr4p1e4_s1.py`](protein_sequence/bert_small_lr4p1e4_s1.py) | protein BERT seed-variance — small, lr 4.1e-4, seed 1. | 2026-10-01 | 2026-10-01 | 2 / 2 | 144.9 |  |
| [`bert_small_lr4p1e4_s17.py`](protein_sequence/bert_small_lr4p1e4_s17.py) | protein BERT seed-variance — small, lr 4.1e-4, seed 17. | 2026-10-01 | 2026-10-01 | 2 / 2 | 134.3 |  |
| [`bert_large_lr7e5.py`](protein_sequence/bert_large_lr7e5.py) | protein BERT LR grid — large, lr 7e-5, seed 42 (bracket the collapse boundary from above). | 2026-10-06 | 2026-10-13 | 1 / 1 | 101.4 |  |
| [`bert_large_lr7e5_s1.py`](protein_sequence/bert_large_lr7e5_s1.py) | protein BERT LR grid — large, lr 7e-5, seed 1 (boundary variance, upper edge). | 2026-10-06 | 2026-10-13 | 1 / 1 | 101.4 |  |
| [`bert_large_lr7e5_s17.py`](protein_sequence/bert_large_lr7e5_s17.py) | protein BERT LR grid — large, lr 7e-5, seed 17 (boundary variance, upper edge). | 2026-10-06 | 2026-10-13 | 1 / 1 | 101.4 |  |
| [`bert_xl_lr1p7e5.py`](protein_sequence/bert_xl_lr1p7e5.py) | protein BERT xl LR grid — lr 1.7e-5 (upper point, 1.4x step above the running 1.2e-5). | 2026-10-06 | 2026-10-13, 2026-10-22, 2026-10-23 | 6 / 6 | 810.0 |  |
| [`bert_xl_lr2p4e5.py`](protein_sequence/bert_xl_lr2p4e5.py) | protein BERT xl LR grid — lr 2.4e-5 (upper point, 1.4x step above 1.7e-5). | 2026-10-06 | 2026-10-13, 2026-10-22, 2026-10-23 | 6 / 6 | 809.9 | 1 |
| [`bert_xl_lr3p4e5.py`](protein_sequence/bert_xl_lr3p4e5.py) | protein BERT xl LR grid — lr 3.4e-5 (upper point, 1.4x step above 2.4e-5). | 2026-10-06 | 2026-10-13, 2026-10-22 | 4 / 4 | 805.2 |  |
| [`gpt2_large_rerun.py`](protein_sequence/gpt2_large_rerun.py) | protein GPT-2 re-run — large, lr 6e-4 (large's current best), seed 42, fixed val. | 2026-10-14 | 2026-10-14 | 2 / 2 | 355.0 |  |
| [`gpt2_medium_rerun.py`](protein_sequence/gpt2_medium_rerun.py) | protein GPT-2 re-run — medium, lr 6e-4 (medium's current best; 6e-4 and 1.2e-3 are within | 2026-10-14 | 2026-10-14 | 2 / 2 | 152.5 |  |
| [`gpt2_small_rerun.py`](protein_sequence/gpt2_small_rerun.py) | protein GPT-2 re-run — small, lr 1.2e-3 (small's current best), seed 42, fixed val. | 2026-10-14 | 2026-10-14 | 2 / 2 | 103.8 | 4 |
| [`gpt2_xl_rerun.py`](protein_sequence/gpt2_xl_rerun.py) | protein GPT-2 re-run — xl, lr 6e-4 (xl's current best), seed 42, fixed val. | 2026-10-14 | 2026-10-14 | 3 / 3 | 740.8 |  |
| [`bert_large_lr3p5e5_rerun.py`](protein_sequence/bert_large_lr3p5e5_rerun.py) | protein BERT re-run — large, lr 3.5e-5 (large's current best at seed 42), seed 42. | 2026-10-14 | 2026-10-14 | 4 / 4 | 443.6 |  |
| [`bert_small_b256_lr9p49e5.py`](protein_sequence/bert_small_b256_lr9p49e5.py) | protein BERT small -- batch 256, lr 9.49e-05  (grid) | 2026-11-20 | 2026-11-23 | 5 / 5 | 91.3 |  |
| [`bert_small_b256_lr6p64e5.py`](protein_sequence/bert_small_b256_lr6p64e5.py) | protein BERT small -- batch 256, lr 6.64e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 89.8 |  |
| [`bert_small_b512_lr9p39e5.py`](protein_sequence/bert_small_b512_lr9p39e5.py) | protein BERT small -- batch 512, lr 9.39e-05  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 87.3 |  |
| [`bert_medium_b256_lr2p21e5.py`](protein_sequence/bert_medium_b256_lr2p21e5.py) | protein BERT medium -- batch 256, lr 2.21e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 219.5 |  |
| [`bert_medium_b256_lr3p16e5.py`](protein_sequence/bert_medium_b256_lr3p16e5.py) | protein BERT medium -- batch 256, lr 3.16e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 219.0 |  |
| [`bert_small_b1024_lr1p33e4.py`](protein_sequence/bert_small_b1024_lr1p33e4.py) | protein BERT small -- batch 1024, lr 1.33e-04  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 86.7 |  |
| [`bert_small_b1024_lr1p9e4.py`](protein_sequence/bert_small_b1024_lr1p9e4.py) | protein BERT small -- batch 1024, lr 1.90e-04  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 86.1 |  |
| [`bert_small_b2048_lr1p34e4.py`](protein_sequence/bert_small_b2048_lr1p34e4.py) | protein BERT small -- batch 2048, lr 1.34e-04  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 85.5 |  |
| [`bert_small_b2048_lr1p88e4.py`](protein_sequence/bert_small_b2048_lr1p88e4.py) | protein BERT small -- batch 2048, lr 1.88e-04  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 85.9 |  |
| [`bert_small_b2048_lr2p68e4.py`](protein_sequence/bert_small_b2048_lr2p68e4.py) | protein BERT small -- batch 2048, lr 2.68e-04  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 85.5 |  |
| [`bert_small_b4096_lr1p9e4.py`](protein_sequence/bert_small_b4096_lr1p9e4.py) | protein BERT small -- batch 4096, lr 1.90e-04  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 85.5 |  |
| [`bert_small_b4096_lr2p66e4.py`](protein_sequence/bert_small_b4096_lr2p66e4.py) | protein BERT small -- batch 4096, lr 2.66e-04  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 85.8 |  |
| [`bert_small_b4096_lr3p79e4.py`](protein_sequence/bert_small_b4096_lr3p79e4.py) | protein BERT small -- batch 4096, lr 3.79e-04  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 85.6 |  |
| [`bert_small_b512_lr1p34e4.py`](protein_sequence/bert_small_b512_lr1p34e4.py) | protein BERT small -- batch 512, lr 1.34e-04  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 87.3 |  |
| [`bert_large_b256_lr1p11e5.py`](protein_sequence/bert_large_b256_lr1p11e5.py) | protein BERT large -- batch 256, lr 1.11e-05  (grid) | 2026-11-20 | 2026-11-23 | 4 / 4 | 377.2 |  |
| [`bert_large_b256_lr7p75e6.py`](protein_sequence/bert_large_b256_lr7p75e6.py) | protein BERT large -- batch 256, lr 7.75e-06  (grid) | 2026-11-20 | 2026-11-23 | 4 / 4 | 375.8 |  |
| [`bert_medium_b1024_lr4p43e5.py`](protein_sequence/bert_medium_b1024_lr4p43e5.py) | protein BERT medium -- batch 1024, lr 4.43e-05  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 215.2 |  |
| [`bert_medium_b1024_lr6p32e5.py`](protein_sequence/bert_medium_b1024_lr6p32e5.py) | protein BERT medium -- batch 1024, lr 6.32e-05  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 214.6 |  |
| [`bert_medium_b2048_lr4p47e5.py`](protein_sequence/bert_medium_b2048_lr4p47e5.py) | protein BERT medium -- batch 2048, lr 4.47e-05  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 213.2 |  |
| [`bert_medium_b2048_lr6p26e5.py`](protein_sequence/bert_medium_b2048_lr6p26e5.py) | protein BERT medium -- batch 2048, lr 6.26e-05  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 213.1 |  |
| [`bert_medium_b2048_lr8p94e5.py`](protein_sequence/bert_medium_b2048_lr8p94e5.py) | protein BERT medium -- batch 2048, lr 8.94e-05  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 214.4 |  |
| [`bert_medium_b4096_lr1p26e4.py`](protein_sequence/bert_medium_b4096_lr1p26e4.py) | protein BERT medium -- batch 4096, lr 1.26e-04  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 212.3 |  |
| [`bert_medium_b4096_lr6p32e5.py`](protein_sequence/bert_medium_b4096_lr6p32e5.py) | protein BERT medium -- batch 4096, lr 6.32e-05  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 213.5 |  |
| [`bert_medium_b4096_lr8p85e5.py`](protein_sequence/bert_medium_b4096_lr8p85e5.py) | protein BERT medium -- batch 4096, lr 8.85e-05  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 212.3 |  |
| [`bert_medium_b512_lr3p13e5.py`](protein_sequence/bert_medium_b512_lr3p13e5.py) | protein BERT medium -- batch 512, lr 3.13e-05  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 216.8 |  |
| [`bert_medium_b512_lr4p47e5.py`](protein_sequence/bert_medium_b512_lr4p47e5.py) | protein BERT medium -- batch 512, lr 4.47e-05  (grid) | 2026-11-20 | 2026-11-23 | 2 / 2 | 215.6 |  |
| [`bert_large_b1024_lr1p55e5.py`](protein_sequence/bert_large_b1024_lr1p55e5.py) | protein BERT large -- batch 1024, lr 1.55e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 364.6 |  |
| [`bert_large_b1024_lr2p21e5.py`](protein_sequence/bert_large_b1024_lr2p21e5.py) | protein BERT large -- batch 1024, lr 2.21e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 364.2 |  |
| [`bert_large_b2048_lr1p57e5.py`](protein_sequence/bert_large_b2048_lr1p57e5.py) | protein BERT large -- batch 2048, lr 1.57e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 363.8 |  |
| [`bert_large_b2048_lr2p19e5.py`](protein_sequence/bert_large_b2048_lr2p19e5.py) | protein BERT large -- batch 2048, lr 2.19e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 362.5 |  |
| [`bert_large_b2048_lr3p13e5.py`](protein_sequence/bert_large_b2048_lr3p13e5.py) | protein BERT large -- batch 2048, lr 3.13e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 362.6 |  |
| [`bert_large_b512_lr1p1e5.py`](protein_sequence/bert_large_b512_lr1p1e5.py) | protein BERT large -- batch 512, lr 1.10e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 368.7 |  |
| [`bert_large_b512_lr1p57e5.py`](protein_sequence/bert_large_b512_lr1p57e5.py) | protein BERT large -- batch 512, lr 1.57e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 368.7 |  |
| [`bert_large_b4096_lr2p21e5.py`](protein_sequence/bert_large_b4096_lr2p21e5.py) | protein BERT large -- batch 4096, lr 2.21e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 362.7 |  |
| [`bert_large_b4096_lr3p1e5.py`](protein_sequence/bert_large_b4096_lr3p1e5.py) | protein BERT large -- batch 4096, lr 3.10e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 361.6 |  |
| [`bert_large_b4096_lr4p43e5.py`](protein_sequence/bert_large_b4096_lr4p43e5.py) | protein BERT large -- batch 4096, lr 4.43e-05  (grid) | 2026-11-20 | 2026-11-23 | 3 / 3 | 361.5 |  |
| [`bert_xl_b256_lr1p2e5.py`](protein_sequence/bert_xl_b256_lr1p2e5.py) | protein BERT xl -- batch 256, lr 1.20e-05  (xl-diagnostic) | 2026-11-20 | 2026-11-23 | 5 / 5 | 722.2 |  |
| [`bert_xl_b256_lr3p79e6.py`](protein_sequence/bert_xl_b256_lr3p79e6.py) | protein BERT xl -- batch 256, lr 3.79e-06  (xl-diagnostic) | 2026-11-20 | 2026-11-23 | 5 / 5 | 722.3 |  |
| [`bert_xl_b256_lr7p59e6.py`](protein_sequence/bert_xl_b256_lr7p59e6.py) | protein BERT xl -- batch 256, lr 7.59e-06  (xl-diagnostic) | 2026-11-20 | 2026-11-23 | 5 / 5 | 722.8 |  |
| [`gpt2_small_b256_lr3p79e4.py`](protein_sequence/gpt2_small_b256_lr3p79e4.py) | protein GPT-2 small -- batch 256, lr 3.79e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_large_b256_lr1p9e4.py`](protein_sequence/gpt2_large_b256_lr1p9e4.py) | protein GPT-2 large -- batch 256, lr 1.90e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_medium_b1024_lr3p79e4.py`](protein_sequence/gpt2_medium_b1024_lr3p79e4.py) | protein GPT-2 medium -- batch 1024, lr 3.79e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_medium_b2048_lr5p37e4.py`](protein_sequence/gpt2_medium_b2048_lr5p37e4.py) | protein GPT-2 medium -- batch 2048, lr 5.37e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_medium_b256_lr1p9e4.py`](protein_sequence/gpt2_medium_b256_lr1p9e4.py) | protein GPT-2 medium -- batch 256, lr 1.90e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_medium_b4096_lr7p59e4.py`](protein_sequence/gpt2_medium_b4096_lr7p59e4.py) | protein GPT-2 medium -- batch 4096, lr 7.59e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_medium_b512_lr2p68e4.py`](protein_sequence/gpt2_medium_b512_lr2p68e4.py) | protein GPT-2 medium -- batch 512, lr 2.68e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_small_b1024_lr7p59e4.py`](protein_sequence/gpt2_small_b1024_lr7p59e4.py) | protein GPT-2 small -- batch 1024, lr 7.59e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_small_b2048_lr1p07e3.py`](protein_sequence/gpt2_small_b2048_lr1p07e3.py) | protein GPT-2 small -- batch 2048, lr 1.07e-03  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_small_b4096_lr1p52e3.py`](protein_sequence/gpt2_small_b4096_lr1p52e3.py) | protein GPT-2 small -- batch 4096, lr 1.52e-03  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_small_b512_lr5p37e4.py`](protein_sequence/gpt2_small_b512_lr5p37e4.py) | protein GPT-2 small -- batch 512, lr 5.37e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_large_b1024_lr3p79e4.py`](protein_sequence/gpt2_large_b1024_lr3p79e4.py) | protein GPT-2 large -- batch 1024, lr 3.79e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_large_b2048_lr5p37e4.py`](protein_sequence/gpt2_large_b2048_lr5p37e4.py) | protein GPT-2 large -- batch 2048, lr 5.37e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.3 |  |
| [`gpt2_large_b4096_lr7p59e4.py`](protein_sequence/gpt2_large_b4096_lr7p59e4.py) | protein GPT-2 large -- batch 4096, lr 7.59e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.3 |  |
| [`gpt2_large_b512_lr2p68e4.py`](protein_sequence/gpt2_large_b512_lr2p68e4.py) | protein GPT-2 large -- batch 512, lr 2.68e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.4 |  |
| [`gpt2_xl_b1024_lr3p79e4.py`](protein_sequence/gpt2_xl_b1024_lr3p79e4.py) | protein GPT-2 xl -- batch 1024, lr 3.79e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.3 |  |
| [`gpt2_xl_b2048_lr5p37e4.py`](protein_sequence/gpt2_xl_b2048_lr5p37e4.py) | protein GPT-2 xl -- batch 2048, lr 5.37e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.1 |  |
| [`gpt2_xl_b256_lr1p9e4.py`](protein_sequence/gpt2_xl_b256_lr1p9e4.py) | protein GPT-2 xl -- batch 256, lr 1.90e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.3 |  |
| [`gpt2_xl_b4096_lr7p59e4.py`](protein_sequence/gpt2_xl_b4096_lr7p59e4.py) | protein GPT-2 xl -- batch 4096, lr 7.59e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.1 |  |
| [`gpt2_xl_b512_lr2p68e4.py`](protein_sequence/gpt2_xl_b512_lr2p68e4.py) | protein GPT-2 xl -- batch 512, lr 2.68e-04  (grid) | 2026-11-23 | 2026-11-23 | 2 / 2 | 104.3 |  |
| [`bert_small_b256_lr1p33e4.py`](protein_sequence/bert_small_b256_lr1p33e4.py) | protein BERT small -- batch 256, lr 1.33e-04  (grid) | 2026-12-08 | 2026-12-08 | 3 / 3 | 89.6 |  |
| [`bert_small_b512_lr1p88e4.py`](protein_sequence/bert_small_b512_lr1p88e4.py) | protein BERT small -- batch 512, lr 1.88e-04  (grid) | 2026-12-08 | 2026-12-08 | 2 / 2 | 87.8 |  |
| [`bert_large_b1024_lr3p1e5.py`](protein_sequence/bert_large_b1024_lr3p1e5.py) | protein BERT large -- batch 1024, lr 3.10e-05  (grid) | 2026-12-08 | 2026-12-08 | 2 / 3 | 361.8 |  |
| [`bert_large_b2048_lr4p38e5.py`](protein_sequence/bert_large_b2048_lr4p38e5.py) | protein BERT large -- batch 2048, lr 4.38e-05  (grid) | 2026-12-08 | 2026-12-08 | 2 / 3 | 359.2 |  |
| [`bert_large_b256_lr1p55e5.py`](protein_sequence/bert_large_b256_lr1p55e5.py) | protein BERT large -- batch 256, lr 1.55e-05  (grid) | 2026-12-08 | 2026-12-08 | 3 / 4 | 368.2 |  |
| [`bert_large_b4096_lr6p2e5.py`](protein_sequence/bert_large_b4096_lr6p2e5.py) | protein BERT large -- batch 4096, lr 6.20e-05  (grid) | 2026-12-08 | 2026-12-08 | 2 / 3 | 359.0 |  |
| [`bert_large_b512_lr2p19e5.py`](protein_sequence/bert_large_b512_lr2p19e5.py) | protein BERT large -- batch 512, lr 2.19e-05  (grid) | 2026-12-08 | 2026-12-08 | 2 / 3 | 366.1 |  |
| [`bert_medium_b1024_lr8p85e5.py`](protein_sequence/bert_medium_b1024_lr8p85e5.py) | protein BERT medium -- batch 1024, lr 8.85e-05  (grid) | 2026-12-08 | 2026-12-08 | 1 / 2 | 210.8 |  |
| [`bert_medium_b2048_lr1p25e4.py`](protein_sequence/bert_medium_b2048_lr1p25e4.py) | protein BERT medium -- batch 2048, lr 1.25e-04  (grid) | 2026-12-08 | 2026-12-08 | 1 / 2 | 210.5 |  |
| [`bert_medium_b256_lr4p43e5.py`](protein_sequence/bert_medium_b256_lr4p43e5.py) | protein BERT medium -- batch 256, lr 4.43e-05  (grid) | 2026-12-08 | 2026-12-08 | 2 / 3 | 216.0 |  |
| [`bert_medium_b4096_lr1p77e4.py`](protein_sequence/bert_medium_b4096_lr1p77e4.py) | protein BERT medium -- batch 4096, lr 1.77e-04  (grid) | 2026-12-08 | 2026-12-08 | 1 / 2 | 208.6 |  |
| [`bert_medium_b512_lr6p26e5.py`](protein_sequence/bert_medium_b512_lr6p26e5.py) | protein BERT medium -- batch 512, lr 6.26e-05  (grid) | 2026-12-08 | 2026-12-08 | 1 / 2 | 213.6 |  |
| [`bert_small_b1024_lr2p66e4.py`](protein_sequence/bert_small_b1024_lr2p66e4.py) | protein BERT small -- batch 1024, lr 2.66e-04  (grid) | 2026-12-08 | 2026-12-08 | 2 / 2 | 86.0 |  |
| [`bert_small_b2048_lr3p76e4.py`](protein_sequence/bert_small_b2048_lr3p76e4.py) | protein BERT small -- batch 2048, lr 3.76e-04  (grid) | 2026-12-08 | 2026-12-08 | 2 / 2 | 86.0 |  |
| [`bert_small_b4096_lr5p31e4.py`](protein_sequence/bert_small_b4096_lr5p31e4.py) | protein BERT small -- batch 4096, lr 5.31e-04  (grid) | 2026-12-08 | 2026-12-08 | 2 / 2 | 85.4 |  |
| [`bert_xl_b256_lr1p68e5.py`](protein_sequence/bert_xl_b256_lr1p68e5.py) | protein BERT xl -- batch 256, lr 1.68e-05  (xl-diagnostic) | 2026-12-08 | 2026-12-08 | 1 / 2 | 384.0 |  |
| [`bert_small_b256_lr1p9e4.py`](protein_sequence/bert_small_b256_lr1p9e4.py) | protein BERT small -- batch 256, lr 1.90e-04  (grid) | 2026-12-10 | 2026-12-10 | 2 / 3 | 109.4 |  |
| [`bert_small_b512_lr2p68e4.py`](protein_sequence/bert_small_b512_lr2p68e4.py) | protein BERT small -- batch 512, lr 2.68e-04  (grid) | 2026-12-10 | 2026-12-10 | 2 / 2 | 88.8 |  |
| [`bert_medium_b1024_lr1p26e4.py`](protein_sequence/bert_medium_b1024_lr1p26e4.py) | protein BERT medium -- batch 1024, lr 1.26e-04  (grid) | 2026-12-11 | 2026-12-11 | 2 / 2 | 211.8 |  |
| [`bert_medium_b2048_lr1p79e4.py`](protein_sequence/bert_medium_b2048_lr1p79e4.py) | protein BERT medium -- batch 2048, lr 1.79e-04  (grid) | 2026-12-11 | 2026-12-11 | 2 / 2 | 209.8 |  |
| [`bert_medium_b256_lr6p32e5.py`](protein_sequence/bert_medium_b256_lr6p32e5.py) | protein BERT medium -- batch 256, lr 6.32e-05  (grid) | 2026-12-11 | 2026-12-11 | 3 / 3 | 216.7 |  |
| [`bert_medium_b512_lr8p94e5.py`](protein_sequence/bert_medium_b512_lr8p94e5.py) | protein BERT medium -- batch 512, lr 8.94e-05  (grid) | 2026-12-11 | 2026-12-11 | 2 / 2 | 214.0 |  |
| [`bert_large_b1024_lr4p43e5.py`](protein_sequence/bert_large_b1024_lr4p43e5.py) | protein BERT large -- batch 1024, lr 4.43e-05  (grid) | 2026-12-16 | 2026-12-16 | 3 / 3 | 362.5 |  |
| [`bert_large_b2048_lr6p26e5.py`](protein_sequence/bert_large_b2048_lr6p26e5.py) | protein BERT large -- batch 2048, lr 6.26e-05  (grid) | 2026-12-16 | 2026-12-16 | 3 / 3 | 360.0 |  |
| [`bert_large_b256_lr2p21e5.py`](protein_sequence/bert_large_b256_lr2p21e5.py) | protein BERT large -- batch 256, lr 2.21e-05  (grid) | 2026-12-16 | 2026-12-16 | 4 / 4 | 374.6 |  |
| [`bert_large_b4096_lr8p85e5.py`](protein_sequence/bert_large_b4096_lr8p85e5.py) | protein BERT large -- batch 4096, lr 8.85e-05  (grid) | 2026-12-16 | 2026-12-16 | 3 / 3 | 358.1 |  |
| [`bert_large_b512_lr3p13e5.py`](protein_sequence/bert_large_b512_lr3p13e5.py) | protein BERT large -- batch 512, lr 3.13e-05  (grid) | 2026-12-16 | 2026-12-16 | 3 / 3 | 366.6 |  |
| [`bert_small_b256_lr2p66e4.py`](protein_sequence/bert_small_b256_lr2p66e4.py) | protein BERT small -- batch 256, lr 2.66e-04  (grid) | 2026-12-16 | 2026-12-16 | 3 / 3 | 90.5 |  |
| [`bert_medium_b256_lr8p85e5.py`](protein_sequence/bert_medium_b256_lr8p85e5.py) | protein BERT medium -- batch 256, lr 8.85e-05  (grid) | 2026-12-21 | 2026-12-21 | 3 / 3 | 217.5 |  |
| [`bert_medium_b512_lr1p25e4.py`](protein_sequence/bert_medium_b512_lr1p25e4.py) | protein BERT medium -- batch 512, lr 1.25e-04  (grid) | 2026-12-21 | 2026-12-21 | 2 / 2 | 212.2 |  |
| [`bert_large_b1024_lr6p2e5.py`](protein_sequence/bert_large_b1024_lr6p2e5.py) | protein BERT large -- batch 1024, lr 6.20e-05  (grid) | 2026-12-22 | 2026-12-22 | 3 / 3 | 361.6 |  |
| [`bert_large_b2048_lr8p77e5.py`](protein_sequence/bert_large_b2048_lr8p77e5.py) | protein BERT large -- batch 2048, lr 8.77e-05  (grid) | 2026-12-22 | 2026-12-22 | 3 / 3 | 361.5 |  |
| [`bert_large_b256_lr3p1e5.py`](protein_sequence/bert_large_b256_lr3p1e5.py) | protein BERT large -- batch 256, lr 3.10e-05  (grid) | 2026-12-22 | 2026-12-22, 2026-12-25 | 5 / 5 | 373.4 |  |
| [`bert_large_b512_lr4p38e5.py`](protein_sequence/bert_large_b512_lr4p38e5.py) | protein BERT large -- batch 512, lr 4.38e-05  (grid) | 2026-12-22 | 2026-12-22 | 3 / 3 | 365.9 |  |
| [`bert_medium_b256_lr1p26e4.py`](protein_sequence/bert_medium_b256_lr1p26e4.py) | protein BERT medium -- batch 256, lr 1.26e-04  (grid) | 2026-12-24 | 2026-12-24 | 3 / 3 | 215.7 |  |
| [`bert_large_b1024_lr8p85e5.py`](protein_sequence/bert_large_b1024_lr8p85e5.py) | protein BERT large -- batch 1024, lr 8.85e-05  (grid) | 2026-12-28 | 2026-12-28 | 0 / 1 | 0.0 |  |
| [`bert_large_b2048_lr1p25e4.py`](protein_sequence/bert_large_b2048_lr1p25e4.py) | protein BERT large -- batch 2048, lr 1.25e-04  (grid) | 2026-12-28 | 2026-12-28 | 0 / 1 | 0.0 |  |
| [`bert_large_b256_lr4p43e5.py`](protein_sequence/bert_large_b256_lr4p43e5.py) | protein BERT large -- batch 256, lr 4.43e-05  (grid) | 2026-12-28 | 2026-12-28 | 0 / 1 | 0.0 |  |
| [`bert_large_b512_lr6p26e5.py`](protein_sequence/bert_large_b512_lr6p26e5.py) | protein BERT large -- batch 512, lr 6.26e-05  (grid) | 2026-12-28 | 2026-12-28 | 0 / 1 | 0.0 |  |
| [`bert_proteingym_large.py`](protein_sequence/bert_proteingym_large.py) | BERT (large) fine-tuning config for ProteinGym DMS sequences | 2026-04-30 |  |  |  |  |
| [`bert_proteingym_medium.py`](protein_sequence/bert_proteingym_medium.py) | BERT (medium) fine-tuning config for ProteinGym DMS sequences | 2026-04-30 |  |  |  |  |
| [`bert_proteingym_small.py`](protein_sequence/bert_proteingym_small.py) | BERT (small) fine-tuning config for ProteinGym DMS sequences | 2026-04-30 |  |  |  |  |
| [`bert_xl_lr1e4_diag.py`](protein_sequence/bert_xl_lr1e4_diag.py) | protein BERT xl diagnostic — learning rate. lr 1e-4, stopped at step 2,000. | 2026-10-30 |  |  |  | 1 |
| [`bert_xl_lr2p4e5_diag_fp32.py`](protein_sequence/bert_xl_lr2p4e5_diag_fp32.py) | protein BERT xl diagnostic — precision. lr 2.4e-5, bf16 off, stopped at step 2,000. | 2026-10-30 |  |  |  | 1 |
| [`esm2.py`](protein_sequence/esm2.py) |  | 2026-04-30 |  |  |  |  |
| [`gpt2_proteingym_large.py`](protein_sequence/gpt2_proteingym_large.py) | GPT-2 (large) fine-tuning config for ProteinGym DMS sequences | 2026-04-30 |  |  |  |  |
| [`gpt2_proteingym_medium.py`](protein_sequence/gpt2_proteingym_medium.py) | GPT-2 (medium) fine-tuning config for ProteinGym DMS sequences | 2026-04-30 |  |  |  |  |
| [`gpt2_proteingym_small.py`](protein_sequence/gpt2_proteingym_small.py) | GPT-2 (small) fine-tuning config for ProteinGym DMS sequences | 2026-04-30 |  |  |  |  |
| [`gpt2_proteingym_xl.py`](protein_sequence/gpt2_proteingym_xl.py) | GPT-2 (xl) fine-tuning config for ProteinGym DMS sequences | 2026-04-30 |  |  |  |  |
| [`gpt2_small_extend.py`](protein_sequence/gpt2_small_extend.py) | Resume protein_sequence × gpt2-small from iter 41000 with a constant LR. | 2026-06-08 |  |  |  |  |
| [`llama_large.py`](protein_sequence/llama_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_medium.py`](protein_sequence/llama_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_small.py`](protein_sequence/llama_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`llama_small_extend.py`](protein_sequence/llama_small_extend.py) | Resume protein_sequence × llama-small from iter 33000 with a constant LR. | 2026-06-08 |  |  |  |  |
| [`llama_xl.py`](protein_sequence/llama_xl.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`roberta_large.py`](protein_sequence/roberta_large.py) | config for training BERT on protein sequences using ESM tokenizer | 2026-05-19 |  |  |  |  |
| [`roberta_medium.py`](protein_sequence/roberta_medium.py) | config for training BERT on protein sequences using ESM tokenizer | 2026-05-19 |  |  |  |  |
| [`roberta_small.py`](protein_sequence/roberta_small.py) | config for training BERT on protein sequences using ESM tokenizer | 2026-05-19 |  |  |  |  |

## rna

Ordered by first launch; configs with no training job in the record come last.

| Config | Description | Added | Launched on | Jobs | GPU-h | Other uses |
|---|---|---|---|---:|---:|---:|
| [`gpt2_small.py`](rna/gpt2_small.py) |  | 2026-04-30 | 2026-08-07 … 2026-09-29 (4 days) | 12 / 12 | 104.4 | 2 |
| [`gpt2_medium.py`](rna/gpt2_medium.py) |  | 2026-04-30 | 2026-08-12 | 1 / 1 | 167.7 |  |
| [`gpt2_large.py`](rna/gpt2_large.py) |  | 2026-04-30 | 2026-08-12, 2026-09-18 | 2 / 2 | 328.1 |  |
| [`gpt2_xl.py`](rna/gpt2_xl.py) |  | 2026-04-30 | 2026-08-12 … 2026-09-18 (4 days) | 4 / 4 | 672.5 |  |
| [`bert_small_tput1_asis.py`](rna/bert_small_tput1_asis.py) | Throughput arm 1 of 4: as shipped -- fp32, no dataloader workers, no pinning, Arrow. | 2026-09-16 | 2026-09-16 | 3 / 3 | 10.1 |  |
| [`bert_small_tput2_bf16.py`](rna/bert_small_tput2_bf16.py) | Throughput arm 2 of 4: bf16 mixed precision. | 2026-09-16 | 2026-09-16 | 3 / 3 | 8.2 |  |
| [`bert_small_tput3_bf16_workers.py`](rna/bert_small_tput3_bf16_workers.py) | Throughput arm 3 of 4: bf16 plus four dataloader workers and pinned buffers. | 2026-09-16 | 2026-09-16 | 1 / 1 | 1.3 |  |
| [`bert_small_tput4_fp32_workers.py`](rna/bert_small_tput4_fp32_workers.py) | Throughput arm 4: fp32 with four dataloader workers and pinned buffers. | 2026-09-16 | 2026-09-16 | 1 / 1 | 3.9 | 4 |
| [`bert_medium_lr1e3.py`](rna/bert_medium_lr1e3.py) | rna BERT medium -- learning-rate grid, point 3 of 3 (lr 1e-3). | 2026-09-17 | 2026-09-17, 2026-09-25 | 2 / 2 | 446.8 |  |
| [`bert_medium_lr1e4.py`](rna/bert_medium_lr1e4.py) | rna BERT medium -- learning-rate grid, point 1 of 3 (lr 1e-4). | 2026-09-17 | 2026-09-17 | 6 / 6 | 1,022.5 |  |
| [`bert_medium_lr3e4.py`](rna/bert_medium_lr3e4.py) | rna BERT medium -- learning-rate grid, point 2 of 3 (lr 3e-4). | 2026-09-17 | 2026-09-17, 2026-09-25 | 6 / 6 | 708.8 | 6 |
| [`bert_small_lr1e3.py`](rna/bert_small_lr1e3.py) | rna BERT small -- learning-rate grid, point 3 of 3 (lr 1e-3). | 2026-09-17 | 2026-09-17 | 3 / 3 | 516.8 |  |
| [`bert_small_lr1e4.py`](rna/bert_small_lr1e4.py) | rna BERT small -- learning-rate grid, point 1 of 3 (lr 1e-4). | 2026-09-17 | 2026-09-17 | 3 / 3 | 562.3 |  |
| [`bert_small_lr3e4.py`](rna/bert_small_lr3e4.py) | rna BERT small -- learning-rate grid, point 2 of 3 (lr 3e-4). | 2026-09-17 | 2026-09-17 | 3 / 3 | 519.8 | 5 |
| [`bert_large_lr1e3.py`](rna/bert_large_lr1e3.py) | rna BERT large -- learning-rate grid, point 3 of 3 (lr 1e-3). | 2026-09-17 | 2026-09-17 | 3 / 3 | 769.1 |  |
| [`bert_large_lr1e4.py`](rna/bert_large_lr1e4.py) | rna BERT large -- learning-rate grid, point 1 of 3 (lr 1e-4). | 2026-09-17 | 2026-09-17 | 10 / 10 | 1,631.2 |  |
| [`bert_large_lr3e4.py`](rna/bert_large_lr3e4.py) | rna BERT large -- learning-rate grid, point 2 of 3 (lr 3e-4). | 2026-09-17 | 2026-09-17 | 3 / 3 | 769.1 |  |
| [`gpt2_large_lr1p5e4.py`](rna/gpt2_large_lr1p5e4.py) | rna GPT-2 grid: large at learning rate 1.5e-4. | 2026-09-18 | 2026-09-18 | 3 / 3 | 305.8 |  |
| [`gpt2_large_lr3e4.py`](rna/gpt2_large_lr3e4.py) | rna GPT-2 grid: large at learning rate 3e-4. | 2026-09-18 | 2026-09-18 | 3 / 3 | 305.8 |  |
| [`gpt2_large_lr6e4.py`](rna/gpt2_large_lr6e4.py) | rna GPT-2 grid: large at learning rate 6e-4. | 2026-09-18 | 2026-09-18 | 3 / 3 | 305.8 |  |
| [`gpt2_medium_lr1p5e4.py`](rna/gpt2_medium_lr1p5e4.py) | rna GPT-2 grid: medium at learning rate 1.5e-4. | 2026-09-18 | 2026-09-18 | 2 / 2 | 190.3 |  |
| [`gpt2_medium_lr3e4.py`](rna/gpt2_medium_lr3e4.py) | rna GPT-2 grid: medium at learning rate 3e-4. | 2026-09-18 | 2026-09-18 | 2 / 2 | 190.3 |  |
| [`gpt2_medium_lr6e4.py`](rna/gpt2_medium_lr6e4.py) | rna GPT-2 grid: medium at learning rate 6e-4. | 2026-09-18 | 2026-09-18 | 2 / 2 | 190.3 |  |
| [`gpt2_small_lr1p5e4.py`](rna/gpt2_small_lr1p5e4.py) | rna GPT-2 grid: small at learning rate 1.5e-4. | 2026-09-18 | 2026-09-18 | 2 / 2 | 190.3 |  |
| [`gpt2_small_lr3e4.py`](rna/gpt2_small_lr3e4.py) | rna GPT-2 grid: small at learning rate 3e-4. | 2026-09-18 | 2026-09-18 | 2 / 2 | 190.3 |  |
| [`gpt2_small_lr6e4.py`](rna/gpt2_small_lr6e4.py) | rna GPT-2 grid: small at learning rate 6e-4. | 2026-09-18 | 2026-09-18 | 2 / 2 | 190.3 | 40 |
| [`gpt2_xl_lr1p5e4.py`](rna/gpt2_xl_lr1p5e4.py) | rna GPT-2 grid: xl at learning rate 1.5e-4. | 2026-09-18 | 2026-09-18, 2026-09-21 | 7 / 7 | 485.0 |  |
| [`gpt2_xl_lr3e4.py`](rna/gpt2_xl_lr3e4.py) | rna GPT-2 grid: xl at learning rate 3e-4. | 2026-09-18 | 2026-09-18, 2026-09-21 | 7 / 7 | 485.0 |  |
| [`gpt2_xl_lr6e4.py`](rna/gpt2_xl_lr6e4.py) | rna GPT-2 grid: xl at learning rate 6e-4. | 2026-09-18 | 2026-09-18, 2026-09-21 | 7 / 7 | 485.0 |  |
| [`gpt2_xl_lr7p5e5.py`](rna/gpt2_xl_lr7p5e5.py) | rna GPT-2 grid: xl at learning rate 7.5e-5. | 2026-09-18 | 2026-09-18, 2026-09-21 | 7 / 7 | 485.0 |  |
| [`bert_small.py`](rna/bert_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 | 2026-09-18, 2026-09-29 | 2 / 2 | 0.9 | 8 |
| [`gpt2_xl_lr1p2e3.py`](rna/gpt2_xl_lr1p2e3.py) | rna GPT-2: xl at learning rate 1.2e-3. | 2026-09-25 | 2026-09-25 | 5 / 5 | 561.5 |  |
| [`gpt2_large_lr1p2e3.py`](rna/gpt2_large_lr1p2e3.py) | rna GPT-2: large at learning rate 1.2e-3. | 2026-09-25 | 2026-09-25 | 4 / 4 | 358.7 |  |
| [`gpt2_medium_lr1p2e3.py`](rna/gpt2_medium_lr1p2e3.py) | rna GPT-2: medium at learning rate 1.2e-3. | 2026-09-25 | 2026-09-25 | 3 / 3 | 238.4 |  |
| [`gpt2_small_lr1p2e3.py`](rna/gpt2_small_lr1p2e3.py) | rna GPT-2: small at learning rate 1.2e-3. | 2026-09-25 | 2026-09-25 | 3 / 3 | 217.6 |  |
| [`bert_large_lr1p3e4.py`](rna/bert_large_lr1p3e4.py) | rna BERT large -- filling in the grid, learning rate 1.3e-4. | 2026-09-25 | 2026-09-25, 2026-10-16 | 10 / 10 | 1,575.3 |  |
| [`bert_medium_lr4p1e4.py`](rna/bert_medium_lr4p1e4.py) | rna BERT medium -- filling in the grid, learning rate 4.1e-4. | 2026-09-25 | 2026-09-25 | 7 / 7 | 1,033.0 |  |
| [`bert_medium_lr5p5e4.py`](rna/bert_medium_lr5p5e4.py) | rna BERT medium -- filling in the grid, learning rate 5.5e-4. | 2026-09-25 | 2026-09-25 | 1 / 1 | 376.7 |  |
| [`bert_medium_lr7p4e4.py`](rna/bert_medium_lr7p4e4.py) | rna BERT medium -- filling in the grid, learning rate 7.4e-4. | 2026-09-25 | 2026-09-25 | 1 / 1 | 376.7 |  |
| [`bert_small_lr4p1e4.py`](rna/bert_small_lr4p1e4.py) | rna BERT small -- filling in the grid, learning rate 4.1e-4. | 2026-09-25 | 2026-09-25 | 2 / 2 | 439.6 |  |
| [`bert_small_lr5p5e4.py`](rna/bert_small_lr5p5e4.py) | rna BERT small -- filling in the grid, learning rate 5.5e-4. | 2026-09-25 | 2026-09-25 | 1 / 1 | 376.7 |  |
| [`bert_small_lr7p4e4.py`](rna/bert_small_lr7p4e4.py) | rna BERT small -- filling in the grid, learning rate 7.4e-4. | 2026-09-25 | 2026-09-25 | 1 / 1 | 376.7 |  |
| [`bert_large_lr1p7e4.py`](rna/bert_large_lr1p7e4.py) | rna BERT large -- filling in the grid, learning rate 1.7e-4. | 2026-09-25 | 2026-09-25, 2026-10-16, 2026-10-22 | 7 / 7 | 1,631.5 |  |
| [`bert_large_lr2p3e4.py`](rna/bert_large_lr2p3e4.py) | rna BERT large -- filling in the grid, learning rate 2.3e-4. | 2026-09-25 | 2026-09-25, 2026-10-16, 2026-10-22 | 7 / 7 | 1,644.9 |  |
| [`bert_xl.py`](rna/bert_xl.py) | rna BERT xl -- the base the three learning-rate points import. | 2026-06-25 | 2026-09-30 | 1 / 1 | 1.1 |  |
| [`bert_xl_lr1e4.py`](rna/bert_xl_lr1e4.py) | rna BERT xl -- learning rate 1e-4. rna-followup-order-2026-09-30 §5. | 2026-09-30 | 2026-09-30 | 1 / 2 | 384.0 |  |
| [`bert_xl_lr1p4e4.py`](rna/bert_xl_lr1p4e4.py) | rna BERT xl -- learning rate 1.4e-4. rna-followup-order-2026-09-30 §5. | 2026-09-30 | 2026-09-30 | 1 / 2 | 384.0 |  |
| [`bert_xl_lr2e4.py`](rna/bert_xl_lr2e4.py) | rna BERT xl -- learning rate 2e-4. rna-followup-order-2026-09-30 §5. | 2026-09-30 | 2026-09-30 | 1 / 2 | 384.0 |  |
| [`gpt2_small_lr1p2e3_seed1.py`](rna/gpt2_small_lr1p2e3_seed1.py) | rna GPT-2 small at learning rate 1.2e-3, seed 1. | 2026-10-02 | 2026-10-02 | 3 / 3 | 295.0 |  |
| [`gpt2_small_lr1p2e3_seed17.py`](rna/gpt2_small_lr1p2e3_seed17.py) | rna GPT-2 small at learning rate 1.2e-3, seed 17. | 2026-10-02 | 2026-10-02 | 3 / 3 | 292.5 |  |
| [`gpt2_small_lr6e4_seed1.py`](rna/gpt2_small_lr6e4_seed1.py) | rna GPT-2 small at learning rate 6e-4, seed 1. | 2026-10-02 | 2026-10-02 | 3 / 3 | 291.8 |  |
| [`gpt2_small_lr6e4_seed17.py`](rna/gpt2_small_lr6e4_seed17.py) | rna GPT-2 small at learning rate 6e-4, seed 17. | 2026-10-02 | 2026-10-02 | 3 / 3 | 277.4 |  |
| [`bert_xl_lr5e5.py`](rna/bert_xl_lr5e5.py) | rna BERT xl -- learning rate 5e-5. Separating two explanations of the same result. | 2026-10-05 | 2026-10-05, 2026-10-16, 2026-10-22 | 5 / 5 | 1,282.8 |  |
| [`gpt2_large_lr1p5e4_9ep.py`](rna/gpt2_large_lr1p5e4_9ep.py) | rna GPT-2 large at learning rate 1.5e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16, 2026-10-22 | 6 / 6 | 875.5 |  |
| [`gpt2_large_lr3e4_9ep.py`](rna/gpt2_large_lr3e4_9ep.py) | rna GPT-2 large at learning rate 3e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16, 2026-10-22 | 6 / 6 | 875.5 |  |
| [`gpt2_xl_lr1p2e3_9ep.py`](rna/gpt2_xl_lr1p2e3_9ep.py) | rna GPT-2 xl at learning rate 1.2e-3, run to 9 epochs. | 2026-10-16 | 2026-10-16, 2026-10-22, 2026-10-27 | 12 / 12 | 1,440.4 |  |
| [`gpt2_xl_lr1p5e4_9ep.py`](rna/gpt2_xl_lr1p5e4_9ep.py) | rna GPT-2 xl at learning rate 1.5e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16, 2026-10-22, 2026-10-27 | 12 / 12 | 1,462.6 |  |
| [`gpt2_xl_lr3e4_9ep.py`](rna/gpt2_xl_lr3e4_9ep.py) | rna GPT-2 xl at learning rate 3e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16, 2026-10-22, 2026-10-27 | 11 / 12 | 1,439.3 |  |
| [`gpt2_xl_lr6e4_9ep.py`](rna/gpt2_xl_lr6e4_9ep.py) | rna GPT-2 xl at learning rate 6e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16, 2026-10-22, 2026-10-27 | 12 / 12 | 1,439.3 |  |
| [`gpt2_xl_lr7p5e5_9ep.py`](rna/gpt2_xl_lr7p5e5_9ep.py) | rna GPT-2 xl at learning rate 7.5e-5, run to 9 epochs. | 2026-10-16 | 2026-10-16, 2026-10-22, 2026-10-27 | 12 / 12 | 1,462.5 |  |
| [`gpt2_large_lr1p2e3_9ep.py`](rna/gpt2_large_lr1p2e3_9ep.py) | rna GPT-2 large at learning rate 1.2e-3, run to 9 epochs. | 2026-10-16 | 2026-10-16, 2026-10-22 | 6 / 6 | 875.5 |  |
| [`gpt2_large_lr6e4_9ep.py`](rna/gpt2_large_lr6e4_9ep.py) | rna GPT-2 large at learning rate 6e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16, 2026-10-22 | 6 / 6 | 875.5 |  |
| [`gpt2_medium_lr1p2e3_9ep.py`](rna/gpt2_medium_lr1p2e3_9ep.py) | rna GPT-2 medium at learning rate 1.2e-3, run to 9 epochs. | 2026-10-16 | 2026-10-16 | 3 / 3 | 487.7 |  |
| [`gpt2_medium_lr1p5e4_9ep.py`](rna/gpt2_medium_lr1p5e4_9ep.py) | rna GPT-2 medium at learning rate 1.5e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16, 2026-10-22 | 5 / 5 | 512.1 |  |
| [`gpt2_medium_lr3e4_9ep.py`](rna/gpt2_medium_lr3e4_9ep.py) | rna GPT-2 medium at learning rate 3e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16 | 3 / 3 | 487.7 |  |
| [`gpt2_medium_lr6e4_9ep.py`](rna/gpt2_medium_lr6e4_9ep.py) | rna GPT-2 medium at learning rate 6e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16 | 3 / 3 | 487.7 |  |
| [`gpt2_small_lr1p2e3_9ep.py`](rna/gpt2_small_lr1p2e3_9ep.py) | rna GPT-2 small at learning rate 1.2e-3, run to 9 epochs. | 2026-10-16 | 2026-10-16 | 3 / 3 | 252.7 | 4 |
| [`gpt2_small_lr1p5e4_9ep.py`](rna/gpt2_small_lr1p5e4_9ep.py) | rna GPT-2 small at learning rate 1.5e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16 | 3 / 3 | 252.7 |  |
| [`gpt2_small_lr3e4_9ep.py`](rna/gpt2_small_lr3e4_9ep.py) | rna GPT-2 small at learning rate 3e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16 | 3 / 3 | 252.7 |  |
| [`gpt2_small_lr6e4_9ep.py`](rna/gpt2_small_lr6e4_9ep.py) | rna GPT-2 small at learning rate 6e-4, run to 9 epochs. | 2026-10-16 | 2026-10-16 | 3 / 3 | 252.7 |  |
| [`bert_xl_lr1p2e5.py`](rna/bert_xl_lr1p2e5.py) | rna BERT xl -- learning rate 1.2e-5. rna-order-2026-10-14k §6. | 2026-10-16 | 2026-10-16, 2026-10-22 | 10 / 10 | 2,929.4 |  |
| [`bert_xl_lr2p5e5.py`](rna/bert_xl_lr2p5e5.py) | rna BERT xl -- learning rate 2.5e-5. rna-order-2026-10-14k §6. | 2026-10-16 | 2026-10-16, 2026-10-22 | 10 / 10 | 2,908.6 |  |
| [`bert_xl_lr6e6.py`](rna/bert_xl_lr6e6.py) | rna BERT xl -- learning rate 6e-6. rna-order-2026-10-14k §6. | 2026-10-16 | 2026-10-16, 2026-10-22 | 10 / 10 | 2,900.2 |  |
| [`bert_small_lr3e4_ext242k.py`](rna/bert_small_lr3e4_ext242k.py) | rna BERT small -- the 3e-4 arm continued from 120,960 steps to 241,920. | 2026-11-18 | 2026-11-18 | 5 / 5 | 559.4 |  |
| [`bert_medium_lr3e4_ext242k.py`](rna/bert_medium_lr3e4_ext242k.py) | rna BERT medium -- the 3e-4 arm continued from 120,960 steps to 241,920. | 2026-11-18 | 2026-11-18 | 6 / 6 | 1,047.0 |  |
| [`bert_large_lr1p7e4_ext242k.py`](rna/bert_large_lr1p7e4_ext242k.py) | rna BERT large -- the 1.7e-4 arm continued from 120,960 steps to 241,920. | 2026-11-18 | 2026-11-18 | 10 / 10 | 1,646.5 |  |
| [`bert_xl_lr2p5e5_ext242k.py`](rna/bert_xl_lr2p5e5_ext242k.py) | rna BERT xl -- the 2.5e-5 arm continued from 120,960 steps to 241,920. | 2026-11-18 | 2026-11-18 | 11 / 11 | 2,914.7 |  |
| [`gpt2_small_lr1p2e3_9ep_ext242k.py`](rna/gpt2_small_lr1p2e3_9ep_ext242k.py) | rna GPT-2 small at 1.2e-3, continued from the nine-epoch run to 241,920 iters. | 2026-11-18 | 2026-11-18 | 7 / 7 | 822.0 |  |
| [`gpt2_large_lr6e4_9ep_ext242k.py`](rna/gpt2_large_lr6e4_9ep_ext242k.py) | rna GPT-2 large at 6e-4, continued from the nine-epoch run to 241,920 iters. | 2026-11-18 | 2026-11-18 | 8 / 8 | 1,166.4 |  |
| [`gpt2_medium_lr1p2e3_9ep_ext242k.py`](rna/gpt2_medium_lr1p2e3_9ep_ext242k.py) | rna GPT-2 medium at 1.2e-3, continued from the nine-epoch run to 241,920 iters. | 2026-11-18 | 2026-11-18 | 7 / 7 | 1,012.2 |  |
| [`gpt2_xl_lr6e4_9ep_ext242k.py`](rna/gpt2_xl_lr6e4_9ep_ext242k.py) | rna GPT-2 xl at 6e-4, continued from the nine-epoch run to 241,920 iters. | 2026-11-18 | 2026-11-18 | 8 / 8 | 1,629.9 |  |
| [`bert_small_b256_lr6p64e5.py`](rna/bert_small_b256_lr6p64e5.py) | rna BERT small -- batch 256, lr 6.64e-05 | 2026-11-23 | 2026-11-23 | 2 / 2 | 349.0 | 1 |
| [`bert_small_b256_lr9p49e5.py`](rna/bert_small_b256_lr9p49e5.py) | rna BERT small -- batch 256, lr 9.49e-05 | 2026-11-23 | 2026-11-23 | 2 / 2 | 170.6 |  |
| [`bert_small_b512_lr1p34e4.py`](rna/bert_small_b512_lr1p34e4.py) | rna BERT small -- batch 512, lr 0.000134 | 2026-11-23 | 2026-11-23 | 2 / 2 | 279.5 |  |
| [`bert_small_b512_lr9p39e5.py`](rna/bert_small_b512_lr9p39e5.py) | rna BERT small -- batch 512, lr 9.39e-05 | 2026-11-23 | 2026-11-23 | 2 / 2 | 343.1 |  |
| [`bert_medium_b1024_lr1p33e4.py`](rna/bert_medium_b1024_lr1p33e4.py) | rna BERT medium -- batch 1024, lr 0.000133 | 2026-11-23 | 2026-11-23 | 4 / 4 | 763.5 |  |
| [`bert_medium_b1024_lr1p9e4.py`](rna/bert_medium_b1024_lr1p9e4.py) | rna BERT medium -- batch 1024, lr 0.00019 | 2026-11-23 | 2026-11-23 | 4 / 4 | 760.5 |  |
| [`bert_medium_b2048_lr1p88e4.py`](rna/bert_medium_b2048_lr1p88e4.py) | rna BERT medium -- batch 2048, lr 0.000188 | 2026-11-23 | 2026-11-23 | 4 / 4 | 757.3 |  |
| [`bert_medium_b256_lr6p64e5.py`](rna/bert_medium_b256_lr6p64e5.py) | rna BERT medium -- batch 256, lr 6.64e-05 | 2026-11-23 | 2026-11-23 | 4 / 4 | 792.8 |  |
| [`bert_medium_b256_lr9p49e5.py`](rna/bert_medium_b256_lr9p49e5.py) | rna BERT medium -- batch 256, lr 9.49e-05 | 2026-11-23 | 2026-11-23 | 8 / 8 | 810.4 |  |
| [`bert_medium_b512_lr1p34e4.py`](rna/bert_medium_b512_lr1p34e4.py) | rna BERT medium -- batch 512, lr 0.000134 | 2026-11-23 | 2026-11-23 | 4 / 4 | 771.8 |  |
| [`bert_medium_b512_lr9p39e5.py`](rna/bert_medium_b512_lr9p39e5.py) | rna BERT medium -- batch 512, lr 9.39e-05 | 2026-11-23 | 2026-11-23 | 4 / 4 | 778.6 |  |
| [`bert_small_b1024_lr1p33e4.py`](rna/bert_small_b1024_lr1p33e4.py) | rna BERT small -- batch 1024, lr 0.000133 | 2026-11-23 | 2026-11-23 | 2 / 2 | 335.7 |  |
| [`bert_small_b1024_lr1p9e4.py`](rna/bert_small_b1024_lr1p9e4.py) | rna BERT small -- batch 1024, lr 0.00019 | 2026-11-23 | 2026-11-23 | 2 / 2 | 339.8 |  |
| [`bert_small_b2048_lr1p88e4.py`](rna/bert_small_b2048_lr1p88e4.py) | rna BERT small -- batch 2048, lr 0.000188 | 2026-11-23 | 2026-11-23 | 2 / 2 | 335.7 |  |
| [`bert_small_b2048_lr2p68e4.py`](rna/bert_small_b2048_lr2p68e4.py) | rna BERT small -- batch 2048, lr 0.000268 | 2026-11-23 | 2026-11-23 | 2 / 2 | 333.0 |  |
| [`bert_small_b2048_lr3p76e4.py`](rna/bert_small_b2048_lr3p76e4.py) | rna BERT small -- batch 2048, lr 0.000376 | 2026-11-23 | 2026-11-23 | 2 / 2 | 171.7 |  |
| [`bert_small_b4096_lr2p66e4.py`](rna/bert_small_b4096_lr2p66e4.py) | rna BERT small -- batch 4096, lr 0.000266 | 2026-11-23 | 2026-11-23 | 2 / 2 | 333.0 |  |
| [`bert_small_b4096_lr3p79e4.py`](rna/bert_small_b4096_lr3p79e4.py) | rna BERT small -- batch 4096, lr 0.000379 | 2026-11-23 | 2026-11-23 | 2 / 2 | 333.0 |  |
| [`bert_small_b4096_lr5p31e4.py`](rna/bert_small_b4096_lr5p31e4.py) | rna BERT small -- batch 4096, lr 0.000531 | 2026-11-23 | 2026-11-23 | 2 / 2 | 333.0 |  |
| [`bert_large_b256_lr3p76e5.py`](rna/bert_large_b256_lr3p76e5.py) | rna BERT large -- batch 256, lr 3.76e-05 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,346.0 |  |
| [`bert_large_b256_lr5p38e5.py`](rna/bert_large_b256_lr5p38e5.py) | rna BERT large -- batch 256, lr 5.38e-05 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,334.8 |  |
| [`bert_large_b512_lr5p32e5.py`](rna/bert_large_b512_lr5p32e5.py) | rna BERT large -- batch 512, lr 5.32e-05 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,321.1 |  |
| [`bert_large_b512_lr7p6e5.py`](rna/bert_large_b512_lr7p6e5.py) | rna BERT large -- batch 512, lr 7.6e-05 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,321.1 |  |
| [`bert_medium_b2048_lr2p68e4.py`](rna/bert_medium_b2048_lr2p68e4.py) | rna BERT medium -- batch 2048, lr 0.000268 | 2026-11-23 | 2026-11-23 | 4 / 4 | 754.3 |  |
| [`bert_medium_b2048_lr3p76e4.py`](rna/bert_medium_b2048_lr3p76e4.py) | rna BERT medium -- batch 2048, lr 0.000376 | 2026-11-23 | 2026-11-23 | 4 / 4 | 422.1 |  |
| [`bert_medium_b4096_lr2p66e4.py`](rna/bert_medium_b4096_lr2p66e4.py) | rna BERT medium -- batch 4096, lr 0.000266 | 2026-11-23 | 2026-11-23 | 4 / 4 | 750.7 |  |
| [`bert_medium_b4096_lr3p79e4.py`](rna/bert_medium_b4096_lr3p79e4.py) | rna BERT medium -- batch 4096, lr 0.000379 | 2026-11-23 | 2026-11-23 | 4 / 4 | 749.0 |  |
| [`bert_medium_b4096_lr5p31e4.py`](rna/bert_medium_b4096_lr5p31e4.py) | rna BERT medium -- batch 4096, lr 0.000531 | 2026-11-23 | 2026-11-23 | 4 / 4 | 190.9 |  |
| [`bert_large_b1024_lr1p08e4.py`](rna/bert_large_b1024_lr1p08e4.py) | rna BERT large -- batch 1024, lr 0.000108 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,289.8 |  |
| [`bert_large_b1024_lr7p53e5.py`](rna/bert_large_b1024_lr7p53e5.py) | rna BERT large -- batch 1024, lr 7.53e-05 | 2026-11-23 | 2026-11-23 | 10 / 10 | 1,289.4 |  |
| [`bert_large_b2048_lr1p06e4.py`](rna/bert_large_b2048_lr1p06e4.py) | rna BERT large -- batch 2048, lr 0.000106 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,288.1 |  |
| [`bert_large_b2048_lr1p52e4.py`](rna/bert_large_b2048_lr1p52e4.py) | rna BERT large -- batch 2048, lr 0.000152 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,287.6 |  |
| [`bert_large_b2048_lr2p13e4.py`](rna/bert_large_b2048_lr2p13e4.py) | rna BERT large -- batch 2048, lr 0.000213 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,281.9 |  |
| [`bert_large_b4096_lr1p51e4.py`](rna/bert_large_b4096_lr1p51e4.py) | rna BERT large -- batch 4096, lr 0.000151 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,270.1 |  |
| [`bert_large_b4096_lr2p15e4.py`](rna/bert_large_b4096_lr2p15e4.py) | rna BERT large -- batch 4096, lr 0.000215 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,276.1 |  |
| [`bert_large_b4096_lr3p01e4.py`](rna/bert_large_b4096_lr3p01e4.py) | rna BERT large -- batch 4096, lr 0.000301 | 2026-11-23 | 2026-11-23 | 5 / 5 | 1,270.4 |  |
| [`bert_xl_b256_lr5p53e6.py`](rna/bert_xl_b256_lr5p53e6.py) | rna BERT xl -- batch 256, lr 5.53e-06 | 2026-11-23 | 2026-11-23 | 7 / 7 | 2,547.5 |  |
| [`bert_xl_b1024_lr1p11e5.py`](rna/bert_xl_b1024_lr1p11e5.py) | rna BERT xl -- batch 1024, lr 1.11e-05 | 2026-11-23 | 2026-11-23 | 7 / 8 | 2,525.0 |  |
| [`bert_xl_b1024_lr1p58e5.py`](rna/bert_xl_b1024_lr1p58e5.py) | rna BERT xl -- batch 1024, lr 1.58e-05 | 2026-11-23 | 2026-11-23 | 7 / 8 | 2,536.2 |  |
| [`bert_xl_b256_lr7p91e6.py`](rna/bert_xl_b256_lr7p91e6.py) | rna BERT xl -- batch 256, lr 7.91e-06 | 2026-11-23 | 2026-11-23 | 7 / 7 | 2,547.5 |  |
| [`bert_xl_b512_lr1p12e5.py`](rna/bert_xl_b512_lr1p12e5.py) | rna BERT xl -- batch 512, lr 1.12e-05 | 2026-11-23 | 2026-11-23 | 7 / 8 | 2,539.3 |  |
| [`bert_xl_b512_lr7p83e6.py`](rna/bert_xl_b512_lr7p83e6.py) | rna BERT xl -- batch 512, lr 7.83e-06 | 2026-11-23 | 2026-11-23 | 7 / 7 | 2,547.5 |  |
| [`bert_xl_b2048_lr1p57e5.py`](rna/bert_xl_b2048_lr1p57e5.py) | rna BERT xl -- batch 2048, lr 1.57e-05 | 2026-11-23 | 2026-11-23 | 8 / 8 | 2,468.1 |  |
| [`bert_xl_b2048_lr2p24e5.py`](rna/bert_xl_b2048_lr2p24e5.py) | rna BERT xl -- batch 2048, lr 2.24e-05 | 2026-11-23 | 2026-11-23 | 7 / 8 | 2,512.0 |  |
| [`bert_xl_b2048_lr3p13e5.py`](rna/bert_xl_b2048_lr3p13e5.py) | rna BERT xl -- batch 2048, lr 3.13e-05 | 2026-11-23 | 2026-11-23 | 8 / 8 | 2,467.9 |  |
| [`bert_xl_b4096_lr2p21e5.py`](rna/bert_xl_b4096_lr2p21e5.py) | rna BERT xl -- batch 4096, lr 2.21e-05 | 2026-11-23 | 2026-11-23 | 8 / 8 | 2,467.3 |  |
| [`bert_xl_b4096_lr3p16e5.py`](rna/bert_xl_b4096_lr3p16e5.py) | rna BERT xl -- batch 4096, lr 3.16e-05 | 2026-11-23 | 2026-11-23 | 8 / 8 | 2,467.3 |  |
| [`bert_xl_b4096_lr4p43e5.py`](rna/bert_xl_b4096_lr4p43e5.py) | rna BERT xl -- batch 4096, lr 4.43e-05 | 2026-11-23 | 2026-11-23 | 8 / 8 | 2,467.5 |  |
| [`gpt2_large_b256_lr1p9e4.py`](rna/gpt2_large_b256_lr1p9e4.py) | rna GPT-2 large -- batch 256, lr 0.00019 | 2026-11-23 | 2026-11-25 | 3 / 3 | 1,152.0 |  |
| [`gpt2_large_b512_lr2p68e4.py`](rna/gpt2_large_b512_lr2p68e4.py) | rna GPT-2 large -- batch 512, lr 0.000268 | 2026-11-23 | 2026-11-25 | 3 / 3 | 822.5 |  |
| [`gpt2_medium_b1024_lr7p59e4.py`](rna/gpt2_medium_b1024_lr7p59e4.py) | rna GPT-2 medium -- batch 1024, lr 0.000759 | 2026-11-23 | 2026-11-25 | 2 / 2 | 537.4 |  |
| [`gpt2_medium_b2048_lr1p07e3.py`](rna/gpt2_medium_b2048_lr1p07e3.py) | rna GPT-2 medium -- batch 2048, lr 0.00107 | 2026-11-23 | 2026-11-25 | 2 / 2 | 550.8 |  |
| [`gpt2_medium_b256_lr3p79e4.py`](rna/gpt2_medium_b256_lr3p79e4.py) | rna GPT-2 medium -- batch 256, lr 0.000379 | 2026-11-23 | 2026-11-25 | 2 / 2 | 550.9 |  |
| [`gpt2_medium_b4096_lr1p52e3.py`](rna/gpt2_medium_b4096_lr1p52e3.py) | rna GPT-2 medium -- batch 4096, lr 0.00152 | 2026-11-23 | 2026-11-25 | 2 / 2 | 550.8 |  |
| [`gpt2_medium_b512_lr5p37e4.py`](rna/gpt2_medium_b512_lr5p37e4.py) | rna GPT-2 medium -- batch 512, lr 0.000537 | 2026-11-23 | 2026-11-25 | 2 / 2 | 537.4 |  |
| [`gpt2_small_b1024_lr7p59e4.py`](rna/gpt2_small_b1024_lr7p59e4.py) | rna GPT-2 small -- batch 1024, lr 0.000759 | 2026-11-23 | 2026-11-25 | 2 / 2 | 349.4 |  |
| [`gpt2_small_b2048_lr1p07e3.py`](rna/gpt2_small_b2048_lr1p07e3.py) | rna GPT-2 small -- batch 2048, lr 0.00107 | 2026-11-23 | 2026-11-25 | 2 / 2 | 349.4 |  |
| [`gpt2_small_b256_lr3p79e4.py`](rna/gpt2_small_b256_lr3p79e4.py) | rna GPT-2 small -- batch 256, lr 0.000379 | 2026-11-23 | 2026-11-25 | 2 / 2 | 349.7 | 1 |
| [`gpt2_small_b4096_lr1p52e3.py`](rna/gpt2_small_b4096_lr1p52e3.py) | rna GPT-2 small -- batch 4096, lr 0.00152 | 2026-11-23 | 2026-11-25 | 2 / 2 | 349.3 |  |
| [`gpt2_small_b512_lr5p37e4.py`](rna/gpt2_small_b512_lr5p37e4.py) | rna GPT-2 small -- batch 512, lr 0.000537 | 2026-11-23 | 2026-11-25 | 2 / 2 | 349.7 |  |
| [`gpt2_large_b1024_lr3p79e4.py`](rna/gpt2_large_b1024_lr3p79e4.py) | rna GPT-2 large -- batch 1024, lr 0.000379 | 2026-11-23 | 2026-11-25 | 3 / 3 | 822.4 |  |
| [`gpt2_large_b2048_lr5p37e4.py`](rna/gpt2_large_b2048_lr5p37e4.py) | rna GPT-2 large -- batch 2048, lr 0.000537 | 2026-11-23 | 2026-11-25 | 3 / 3 | 822.4 |  |
| [`gpt2_large_b4096_lr7p59e4.py`](rna/gpt2_large_b4096_lr7p59e4.py) | rna GPT-2 large -- batch 4096, lr 0.000759 | 2026-11-23 | 2026-11-25 | 3 / 3 | 891.3 |  |
| [`gpt2_xl_b1024_lr3p79e4.py`](rna/gpt2_xl_b1024_lr3p79e4.py) | rna GPT-2 xl -- batch 1024, lr 0.000379 | 2026-11-23 | 2026-11-25, 2026-12-22 | 7 / 7 | 2,149.0 |  |
| [`gpt2_xl_b2048_lr5p37e4.py`](rna/gpt2_xl_b2048_lr5p37e4.py) | rna GPT-2 xl -- batch 2048, lr 0.000537 | 2026-11-23 | 2026-11-25, 2026-12-22 | 7 / 7 | 2,156.4 |  |
| [`gpt2_xl_b256_lr1p9e4.py`](rna/gpt2_xl_b256_lr1p9e4.py) | rna GPT-2 xl -- batch 256, lr 0.00019 | 2026-11-23 | 2026-11-25, 2026-12-22 | 8 / 8 | 2,251.4 |  |
| [`gpt2_xl_b4096_lr7p59e4.py`](rna/gpt2_xl_b4096_lr7p59e4.py) | rna GPT-2 xl -- batch 4096, lr 0.000759 | 2026-11-23 | 2026-11-25, 2026-12-22 | 7 / 7 | 2,297.2 |  |
| [`gpt2_xl_b512_lr2p68e4.py`](rna/gpt2_xl_b512_lr2p68e4.py) | rna GPT-2 xl -- batch 512, lr 0.000268 | 2026-11-23 | 2026-11-25, 2026-12-06, 2026-12-22 | 7 / 7 | 1,907.5 |  |
| [`bert_small_b256_lr4p74e5.py`](rna/bert_small_b256_lr4p74e5.py) | rna BERT small -- batch 256, lr 4.74e-05 | 2026-11-27 | 2026-11-27 | 2 / 2 | 351.7 |  |
| [`bert_small_b512_lr6p71e5.py`](rna/bert_small_b512_lr6p71e5.py) | rna BERT small -- batch 512, lr 6.71e-05 | 2026-11-27 | 2026-11-27 | 2 / 2 | 349.9 |  |
| [`bert_medium_b256_lr1p33e4.py`](rna/bert_medium_b256_lr1p33e4.py) | rna BERT medium -- batch 256, lr 0.000133 | 2026-12-16 | 2026-12-16 | 4 / 4 | 401.8 |  |
| [`bert_small_b1024_lr2p66e4.py`](rna/bert_small_b1024_lr2p66e4.py) | rna BERT small -- batch 1024, lr 0.000266 | 2026-12-16 | 2026-12-16 | 2 / 2 | 291.8 |  |
| [`bert_large_b256_lr7p53e5.py`](rna/bert_large_b256_lr7p53e5.py) | rna BERT large -- batch 256, lr 7.53e-05 | 2026-12-16 | 2026-12-16, 2026-12-25 | 4 / 4 | 1,011.0 |  |
| [`bert_large_b512_lr1p06e4.py`](rna/bert_large_b512_lr1p06e4.py) | rna BERT large -- batch 512, lr 0.000106 | 2026-12-16 | 2026-12-16 | 3 / 3 | 1,011.0 |  |
| [`bert_medium_b1024_lr2p66e4.py`](rna/bert_medium_b1024_lr2p66e4.py) | rna BERT medium -- batch 1024, lr 0.000266 | 2026-12-16 | 2026-12-16 | 4 / 4 | 255.3 |  |
| [`bert_medium_b512_lr1p88e4.py`](rna/bert_medium_b512_lr1p88e4.py) | rna BERT medium -- batch 512, lr 0.000188 | 2026-12-16 | 2026-12-16 | 4 / 4 | 217.5 |  |
| [`bert_large_b1024_lr1p51e4.py`](rna/bert_large_b1024_lr1p51e4.py) | rna BERT large -- batch 1024, lr 0.000151 | 2026-12-16 | 2026-12-16 | 3 / 3 | 1,011.0 |  |
| [`bert_large_b2048_lr3p04e4.py`](rna/bert_large_b2048_lr3p04e4.py) | rna BERT large -- batch 2048, lr 0.000304 | 2026-12-16 | 2026-12-16 | 5 / 5 | 266.1 |  |
| [`bert_large_b4096_lr4p3e4.py`](rna/bert_large_b4096_lr4p3e4.py) | rna BERT large -- batch 4096, lr 0.00043 | 2026-12-16 | 2026-12-16 | 5 / 5 | 78.4 |  |
| [`bert_celltype_large.py`](rna/bert_celltype_large.py) | BERT (large) fine-tuning config for RNA cell type annotation | 2026-04-30 |  |  |  |  |
| [`bert_celltype_medium.py`](rna/bert_celltype_medium.py) | BERT (medium) fine-tuning config for RNA cell type annotation | 2026-04-30 |  |  |  |  |
| [`bert_celltype_small.py`](rna/bert_celltype_small.py) | BERT (small) fine-tuning config for RNA cell type annotation | 2026-04-30 |  |  |  |  |
| [`bert_large.py`](rna/bert_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 |  |  |  | 3 |
| [`bert_medium.py`](rna/bert_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-04-30 |  |  |  | 3 |
| [`bert_medium_lr3e4_ck116100.py`](rna/bert_medium_lr3e4_ck116100.py) | rna BERT medium lr 3e-4 — re-run of steps 115,301..116,100 to produce the checkpoint | 2026-10-30 |  |  |  | 1 |
| [`bert_small_lr3e4_ck119200.py`](rna/bert_small_lr3e4_ck119200.py) | rna BERT small lr 3e-4 — re-run of steps 115,301..119,200 to produce the checkpoint | 2026-10-30 |  |  |  | 1 |
| [`bert_small_tput3b_tf32.py`](rna/bert_small_tput3b_tf32.py) | Throughput arm 3b of 4: tf32 alone, without bf16. | 2026-09-16 |  |  |  |  |
| [`gpt2_celltype_large.py`](rna/gpt2_celltype_large.py) | GPT-2 (large) fine-tuning config for RNA cell type annotation | 2026-04-30 |  |  |  |  |
| [`gpt2_celltype_medium.py`](rna/gpt2_celltype_medium.py) | GPT-2 (medium) fine-tuning config for RNA cell type annotation | 2026-04-30 |  |  |  |  |
| [`gpt2_celltype_small.py`](rna/gpt2_celltype_small.py) | GPT-2 (small) fine-tuning config for RNA cell type annotation | 2026-04-30 |  |  |  |  |
| [`gpt2_celltype_xl.py`](rna/gpt2_celltype_xl.py) | GPT-2 (xl) fine-tuning config for RNA cell type annotation | 2026-04-30 |  |  |  |  |
| [`roberta_large.py`](rna/roberta_large.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`roberta_medium.py`](rna/roberta_medium.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |
| [`roberta_small.py`](rna/roberta_small.py) | config for training GPT-2 (124M) down to very nice loss of ~2.85 on 1 node of 8X A100 40GB | 2026-05-19 |  |  |  |  |

## Launched configs no longer in the tree

Loaded by a job in the record but since renamed or removed.

| Config | Launched on | Jobs | GPU-h |
|---|---|---:|---:|
| `compounds/bert_small_lr1e3_dgtrace.py` | 2026-11-05 | 1 / 1 | 10.4 |
| `compounds/bert_small_lr2e3_dgtest.py` | 2026-11-09 | 1 / 1 | 3.2 |
| `compounds/bert_small_lr2e3_dgtest2.py` | 2026-11-09 | 1 / 1 | 11.3 |
| `compounds/bert_small_lr2e3_dgtest3.py` | 2026-11-13 | 1 / 1 | 12.2 |
| `compounds/bert_small_lr2e3_dgtrace.py` | 2026-11-05 | 1 / 1 | 10.3 |
| `molecule_nat_lang/bert_small_24k_lr1e3_dgtrace.py` | 2026-11-05 | 1 / 1 | 19.2 |
| `molecule_nat_lang/bert_small_24k_lr2e3_dgtrace.py` | 2026-11-05 | 1 / 1 | 18.0 |
| `protein_sequence/bert_small_lr1e3_dgtest.py` | 2026-11-13 | 1 / 1 | 12.7 |
| `protein_sequence/bert_small_lr1e3_dgtrace.py` | 2026-11-05 | 1 / 1 | 18.4 |
| `protein_sequence/bert_small_lr3e4_dgtrace.py` | 2026-11-05 | 1 / 1 | 18.1 |
