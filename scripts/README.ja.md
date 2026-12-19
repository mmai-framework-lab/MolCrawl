# スクリプト目録

[English](README.md)

`scripts/`・`workflows/`・`misc/` にある各スクリプトの担当の一覧。827 ファイルを 458 行に収録。

**自動生成。** [`script_catalogue.tsv`](script_catalogue.tsv) から `python scripts/script_catalogue.py` で作成する。
このファイルではなく TSV を編集すること。`--check` で、載っていないスクリプトを検出できる。

- `scripts/` はプログラム本体。条件の導出、検査、測定、集計、作図を行う。
- `workflows/` は投入またはシェルから実行するもの。`.sbatch` は Slurm ジョブ、`submit-*.sh` は多数のジョブの一括投入、
  番号つきの `0x-*.sh` は初期からの手順別スクリプト。
- プログラムと、それを実行するジョブは同じ行に記載。学習の本体は `molcrawl/models/<モデル>/` にあり
  （GPT-2 と Llama は `train.py`、ほかは `main.py`）、学習用のジョブがこれを呼び出す。
- 事前学習の config には[専用の索引](../molcrawl/tasks/pretrain/configs/README.ja.md)がある。

## 目的から探す

| やりたいこと | 使うもの |
|---|---|
| BERT を 1 本学習 | [`workflows/bert-grid.sbatch`](../workflows/bert-grid.sbatch) |
| GPT-2 を 1 本学習: compounds・rna・protein | [`workflows/compounds-gpt2-grid.sbatch`](../workflows/compounds-gpt2-grid.sbatch)<br>[`workflows/rna-gpt2-grid.sbatch`](../workflows/rna-gpt2-grid.sbatch)<br>[`workflows/protein-gpt2-grid.sbatch`](../workflows/protein-gpt2-grid.sbatch) |
| GPT-2 を 1 本学習: molnl（学習率の Grid・バッチサイズ Grid） | [`workflows/molnl-gpt2-grid.sbatch`](../workflows/molnl-gpt2-grid.sbatch)<br>[`workflows/molnl-batch-sweep-gpt2.sbatch`](../workflows/molnl-batch-sweep-gpt2.sbatch) |
| genome を 1 本学習（BERT・GPT-2） | [`workflows/genome-bert-train.sbatch`](../workflows/genome-bert-train.sbatch)<br>[`workflows/genome-gpt2-train.sbatch`](../workflows/genome-gpt2-train.sbatch) |
| バッチサイズ Grid を投入 | [`workflows/submit-compounds-batch-sweep.sh`](../workflows/submit-compounds-batch-sweep.sh)<br>[`workflows/submit-molnl-batch-sweep.sh`](../workflows/submit-molnl-batch-sweep.sh)<br>[`workflows/submit-protein-batch-sweep.sh`](../workflows/submit-protein-batch-sweep.sh)<br>[`workflows/submit-rna-batch-sweep.sh`](../workflows/submit-rna-batch-sweep.sh) |
| 任意のジョブを投入し、失敗を記録 | [`workflows/sbatch-watched.sh`](../workflows/sbatch-watched.sh) |
| 投入したジョブの結果を確認 | [`check_job_outcomes.py`](check_job_outcomes.py) |
| 学習 run を一覧化 | [`run_inventory_scan.py`](run_inventory_scan.py) |
| どの config をいつ投入したかを確認 | [`pretrain_config_index.py`](pretrain_config_index.py) |
| 投入前に seed を検査 | [`check_seed_declarations.py`](check_seed_declarations.py) |
| 単体テストを実行 | [`workflows/unit-tests.sbatch`](../workflows/unit-tests.sbatch) |

## 用語

| 用語 | 意味 |
|---|---|
| molnl | `molecule_nat_lang` モダリティ |
| Grid | モデルサイズ・学習率・バッチサイズを決まった組み合わせで変えた run の集まり |
| arm | Grid の中の 1 本の run。上の値の組み合わせ 1 つに対応 |
| cell | モデルサイズとバッチサイズが同じで、学習率だけが違う arm の組 |
| 区間（segment） | 1 ジョブに収まらない run を分けた 1 ジョブ分。次の区間は checkpoint から再開 |
| 床・基準線 | 学習したモデルを使わない予測の値 |
| プローブ | 凍結したモデルの出力で学習する簡単な分類器。行によっては短い試験実行のこと |
| 採用 checkpoint | run の中から評価用に選んだ checkpoint |
| 指示・判断 | スクリプトを作るもとになった、日付つきの文書 |

† 以前の計算機のパス（`/lustre/home/`）を含むもの。実行前にパスの確認が必要。複数のファイルをまとめた表記では、
少なくとも 1 つが該当。

**追加日**は、ファイルが git に初めて現れた日。1 行に複数のファイルがある場合は最も早い日。

## 分類

- [共通の仕組み: 投入・見張り・環境・テスト](#common) (13 ファイル)
- [データ準備（取得・トークン化・詰め込み）](#prep) (38 ファイル)
- [ZINC-22 の取得](#zinc) (14 ファイル)
- [モデルサイズごとの学習スクリプト（初期からの起動用）](#persize) (126 ファイル)
- [複数モダリティ共通の BERT 学習スクリプト](#bert) (19 ファイル)
- [compounds](#compounds) (68 ファイル)
- [genome_sequence](#genome) (48 ファイル)
- [genome: ClinVar 評価](#clinvar) (53 ファイル)
- [molecule_nat_lang（molnl）](#molnl) (63 ファイル)
- [molnl: 検索評価](#molnlret) (28 ファイル)
- [protein_sequence](#protein) (24 ファイル)
- [protein: ProteinGym 評価](#pgym) (14 ファイル)
- [rna](#rna) (57 ファイル)
- [rna: 細胞種の評価](#rnaeval) (38 ファイル)
- [config・seed・データの検査](#config) (48 ファイル)
- [checkpoint: 採用の確認と採点し直し](#ckpt) (21 ファイル)
- [一覧・図・報告用の表](#report) (37 ファイル)
- [下流評価: データの取得](#evald) (22 ファイル)
- [下流評価: 実行](#evalr) (31 ファイル)
- [以前の作業（2026 年 5〜7 月）の記録](#old) (55 ファイル)
- [Web 画面・実験管理・モデル公開](#web) (10 ファイル)

## 投入スクリプトと空撃ちの指定

実行するとすぐにジョブを投入するものと、計画を表示するだけのものがある。切り替え方が揃っていないため、
実行する前にこの表で確認すること。

| 動作 | スクリプト |
|---|---|
| **表示のみ。** `SUBMIT=1` で投入 | [`workflows/submit-bert-grids.sh`](../workflows/submit-bert-grids.sh)<br>[`workflows/submit-compounds-bert-grid.sh`](../workflows/submit-compounds-bert-grid.sh)<br>[`workflows/submit-protein-proteingym-official-fullassay.sh`](../workflows/submit-protein-proteingym-official-fullassay.sh)<br>[`workflows/submit-protein-proteingym-official-indels.sh`](../workflows/submit-protein-proteingym-official-indels.sh)<br>[`workflows/submit-protein-proteingym-rescore-bert-smed.sh`](../workflows/submit-protein-proteingym-rescore-bert-smed.sh)<br>[`workflows/submit-protein-proteingym-rescore.sh`](../workflows/submit-protein-proteingym-rescore.sh) |
| **表示のみ。** `DRY_RUN=no` で投入 | [`workflows/submit-rna-ck-sensitivity.sh`](../workflows/submit-rna-ck-sensitivity.sh) |
| **投入する。** `DRY=1` で表示のみ。誤って `DRY_RUN` を指定すると停止 | [`workflows/submit-compounds-batch-sweep.sh`](../workflows/submit-compounds-batch-sweep.sh)<br>[`workflows/submit-molnl-batch-sweep.sh`](../workflows/submit-molnl-batch-sweep.sh) |
| **投入する。** `DRY=1` で表示のみ。`DRY_RUN=1` は無視され、投入される | [`workflows/submit-compounds-gpt2-seedvar.sh`](../workflows/submit-compounds-gpt2-seedvar.sh)<br>[`workflows/submit-compounds-reval.sh`](../workflows/submit-compounds-reval.sh)<br>[`workflows/submit-genome-bert-production.sh`](../workflows/submit-genome-bert-production.sh)<br>[`workflows/submit-protein-batch-sweep.sh`](../workflows/submit-protein-batch-sweep.sh) |
| **投入する。** `DRY_RUN=1` で表示のみ。`DRY=1` は無視され、投入される | [`workflows/submit-genome-chain.sh`](../workflows/submit-genome-chain.sh)<br>[`workflows/submit-genome-production.sh`](../workflows/submit-genome-production.sh)<br>[`workflows/submit-rna-batch-sweep.sh`](../workflows/submit-rna-batch-sweep.sh)<br>[`workflows/submit-rna-bert-continue.sh`](../workflows/submit-rna-bert-continue.sh)<br>[`workflows/submit-rna-bert-grid-fill.sh`](../workflows/submit-rna-bert-grid-fill.sh)<br>[`workflows/submit-rna-bert-xl-lower.sh`](../workflows/submit-rna-bert-xl-lower.sh)<br>[`workflows/submit-rna-bert-xl.sh`](../workflows/submit-rna-bert-xl.sh)<br>[`workflows/submit-rna-extend-1118.sh`](../workflows/submit-rna-extend-1118.sh)<br>[`workflows/submit-rna-gpt2-9epoch-continue.sh`](../workflows/submit-rna-gpt2-9epoch-continue.sh)<br>[`workflows/submit-rna-gpt2-9epoch.sh`](../workflows/submit-rna-gpt2-9epoch.sh)<br>[`workflows/submit-rna-gpt2-grid.sh`](../workflows/submit-rna-gpt2-grid.sh)<br>[`workflows/submit-rna-gpt2-lr1p2e3.sh`](../workflows/submit-rna-gpt2-lr1p2e3.sh)<br>[`workflows/submit-rna-gpt2-remeasure.sh`](../workflows/submit-rna-gpt2-remeasure.sh)<br>[`workflows/submit-rna-gpt2-reval.sh`](../workflows/submit-rna-gpt2-reval.sh)<br>[`workflows/submit-rna-gpt2-seedvar.sh`](../workflows/submit-rna-gpt2-seedvar.sh)<br>[`workflows/submit-rna-microbatch-probe.sh`](../workflows/submit-rna-microbatch-probe.sh) |
| **投入する。** 引数 `--dry-run` で表示のみ | [`workflows/eval-subset-pretrain-9runs.sh`](../workflows/eval-subset-pretrain-9runs.sh) |
| **投入する。** 表示のみにする方法なし | [`autopilot/kick_lr_sweep.sh`](autopilot/kick_lr_sweep.sh) †<br>[`autopilot/sbatch/kick_lost17_rerun.sh`](autopilot/sbatch/kick_lost17_rerun.sh) †<br>[`submit_all_mlm_acc.sh`](submit_all_mlm_acc.sh) †<br>[`workflows/molnl-chebi20-submit.sh`](../workflows/molnl-chebi20-submit.sh) |

<a id="common"></a>

## 共通の仕組み: 投入・見張り・環境・テスト

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/common_functions.sh`](../workflows/common_functions.sh) | 旧来の `0x-*.sh` と `eval-*.sh` が読み込む共通関数。入力ルートの確認、GPU の選択、バックグラウンド起動 | 2026-01-23 |
| [`workflows/sbatch-watched.sh`](../workflows/sbatch-watched.sh) | 素の `sbatch` の代わりに使う投入口。ジョブ ID を記録し、失敗を記録するジョブを後ろにつなぐ | 2026-10-19 |
| [`workflows/on-job-failure.sbatch`](../workflows/on-job-failure.sbatch) | `sbatch-watched.sh` がつなぐ失敗記録用ジョブ。見張り対象が異常終了したことを書き残す | 2026-10-19 |
| [`check_job_outcomes.py`](check_job_outcomes.py) | 投入記録にあるジョブがどう終わったかを Slurm から読み戻す | 2026-10-19 |
| [`workflows/slurm_submit.sh`](../workflows/slurm_submit.sh) | 任意のワークフロー用シェルスクリプトを 1 本の Slurm ジョブとして投入 | 2026-04-21 |
| [`run_progress.py`](run_progress.py) | 走行中の HF Trainer ジョブの進捗を、step 数・時刻・Slurm から表示 | 2026-09-11 |
| [`workflows/netrun/netrun.sh`](../workflows/netrun/netrun.sh) | 名前解決が効く状態で 1 コマンドを実行。ダウンロードを伴うジョブ用 | 2026-10-06 |
| [`workflows/unit-tests.sbatch`](../workflows/unit-tests.sbatch) | 単体テストを計算ノードで実行。`TESTS` で対象を絞れる | 2026-08-20 |
| [`workflows/run-unit-tests.sbatch`](../workflows/run-unit-tests.sbatch) | `unit-tests.sbatch` と同じ用途で別に書かれたもの。GPU を要求しない | 2026-09-12 |
| [`workflows/ci-unit-tests.sbatch`](../workflows/ci-unit-tests.sbatch) | CI が固定している版のパッケージ（`MOLCRAWL_PYTHON` で渡す）で `tests/unit` を実行 | 2026-10-21 |
| [`workflows/signal-delivery-probe.sbatch`](../workflows/signal-delivery-probe.sbatch) | `srun` を使わず `torchrun` を起動したとき、Slurm の `--signal` がどのプロセスに届くかの確認 | 2026-09-12 |
| [`workflows/00-first.sh`](../workflows/00-first.sh) | 初回の環境構築。conda チャンネル、環境作成、パッケージの導入 | 2026-01-23 |
| [`workflows/reboot-cause-check.sh`](../workflows/reboot-cause-check.sh) | 意図しない再起動の原因を探るための証跡収集 | 2026-01-23 |

<a id="prep"></a>

## データ準備（取得・トークン化・詰め込み）

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/01-compounds_prepare.sh`](../workflows/01-compounds_prepare.sh) | compounds: OrganiX13 コーパスの準備 | 2026-01-23 |
| [`workflows/01-compounds_chembl-prepare.sh`](../workflows/01-compounds_chembl-prepare.sh) | compounds: ChEMBL 36 を取得し、ファインチューニング用に準備 | 2026-03-13 |
| [`workflows/01-compounds_guacamol-prepare.sh`](../workflows/01-compounds_guacamol-prepare.sh) | compounds: GuacaMol ベンチマークの SMILES を取得 | 2026-01-23 |
| [`workflows/01-genome_sequence-prepare.sh`](../workflows/01-genome_sequence-prepare.sh) | genome: RefSeq を取得して準備 | 2026-01-23 |
| [`workflows/01-genome_sequence-prepare-local.sh`](../workflows/01-genome_sequence-prepare-local.sh) | genome: 手元にある FASTA から同じ準備を実施 | 2026-05-20 |
| [`workflows/01-genome_sequence-prepare-local-slurm.sh`](../workflows/01-genome_sequence-prepare-local-slurm.sh) † | genome: トークン化の段を生物種の範囲で分割し、複数ジョブで分担 | 2026-06-08 |
| [`workflows/01-genome_sequence_clinvar-prepare.sh`](../workflows/01-genome_sequence_clinvar-prepare.sh) | genome: ClinVar のファインチューニング用データの準備 | 2026-03-13 |
| [`workflows/01-molecule_nat_lang-prepare.sh`](../workflows/01-molecule_nat_lang-prepare.sh) | molnl: SMolInstruct の準備 | 2026-03-02 |
| [`workflows/01-molecule_nat_lang_mol_instructions-prepare.sh`](../workflows/01-molecule_nat_lang_mol_instructions-prepare.sh) | molnl: Mol-Instructions を取得して準備 | 2026-03-11 |
| [`workflows/01-protein_sequence-prepare.sh`](../workflows/01-protein_sequence-prepare.sh) | protein: UniRef50 の準備 | 2026-01-23 |
| [`workflows/01-protein_sequence_proteingym-prepare.sh`](../workflows/01-protein_sequence_proteingym-prepare.sh) | protein: ProteinGym v1.3 の DMS 置換データをファインチューニング用に取得 | 2026-03-12 |
| [`workflows/01-rna-prepare.sh`](../workflows/01-rna-prepare.sh) | rna: CELLxGENE の準備 | 2026-01-23 |
| [`workflows/01-rna_celltype-prepare.sh`](../workflows/01-rna_celltype-prepare.sh) | rna: Geneformer の細胞種注釈データをファインチューニング用に取得 | 2026-03-13 |
| `workflows/02-{genome_sequence,molecule_nat_lang,protein_sequence,rna}-prepare-gpt2.sh` (4 ファイル) | 各モダリティの準備済みデータを GPT-2 用の学習データに変換（モダリティごとの `prepare_gpt2` を実行） | 2026-01-23 |
| `workflows/02-{genome_sequence,molecule_nat_lang,protein_sequence}-prepare-gpt2-slurm.sh` (3 ファイル) | 同じ処理の Slurm 版。5 万行の上限を外した作り直しのために作成 | 2026-06-08 |
| [`workflows/02-compounds-prepare-gpt2.sh`](../workflows/02-compounds-prepare-gpt2.sh) | compounds: GuacaMol の SMILES から GPT-2 用データを作成 | 2026-01-23 |
| [`workflows/02-compounds_organix13-prepare-gpt2.sh`](../workflows/02-compounds_organix13-prepare-gpt2.sh) | compounds: OrganiX13 コーパスから GPT-2 用データを作成 | 2026-01-23 |
| [`run_phase1_2_training_ready_v4_packed.py`](run_phase1_2_training_ready_v4_packed.py)<br>[`workflows/compounds-v4-packed.sbatch`](../workflows/compounds-v4-packed.sbatch) | compounds: 現行の学習データ。SMILES を 1,024 トークンのブロックに詰めて作成 | 2026-08-05 |
| [`run_phase1_1_combine_all_v3.py`](run_phase1_1_combine_all_v3.py) † | compounds: 元データを 1 つの OrganiX13 parquet に統合（重複除去あり） | 2026-07-16 |
| [`workflows/molnl-prepare-shuffled-corpus.sbatch`](../workflows/molnl-prepare-shuffled-corpus.sbatch) | molnl: 詰め込みの前にレコードを並べ替えてコーパスを作り直し | 2026-09-07 |
| [`rna_pack_to_bin.py`](rna_pack_to_bin.py) | rna: 学習用の分割を uint16 の memmap ファイル 1 本に変換 | 2026-08-25 |
| [`workflows/genome-bert-1024-prep.sbatch`](../workflows/genome-bert-1024-prep.sbatch) | genome: 1,024 トークンの窓で BERT 用データを作り直し | 2026-09-01 |
| [`build_genome_bert_from_gpt2.py`](build_genome_bert_from_gpt2.py)<br>[`workflows/genome-bert-from-gpt2.sbatch`](../workflows/genome-bert-from-gpt2.sbatch) | genome: 窓を切り直さず、GPT-2 用データから BERT 用データを導出 | 2026-09-02 |
| [`rerun_phase4_subset_arrow.py`](rerun_phase4_subset_arrow.py) | genome: 21 サブセットについて parquet→Arrow の段だけを、並べ替えた分割でやり直し | 2026-06-16 |
| [`train_shared_tokenizer_r3.py`](train_shared_tokenizer_r3.py) † | genome: 共通トークナイザの学習を単独で実行（メモリ監視つき） | 2026-06-08 |
| [`make_packed_slices_128.py`](make_packed_slices_128.py) | compounds の比較用データ: 1,024 のブロックを 128 トークンの行に切り分け | 2026-08-10 |
| [`make_single_molecule_1024.py`](make_single_molecule_1024.py) | compounds の比較用データ: 1 行 1 分子、1,024 まで pad | 2026-08-10 |
| [`make_single_protein_1024.py`](make_single_protein_1024.py) | protein の比較用データ: 1,024 のブロックに 1 タンパク質 | 2026-08-20 |
| [`workflows/bert-prepare-tokenizer.sbatch`](../workflows/bert-prepare-tokenizer.sbatch) | 多数の run を同時に始める前に、独自トークナイザを 1 度だけ書き出し | 2026-09-16 |
| [`workflows/convert_molecule_nat_lang_to_arrow.sh`](../workflows/convert_molecule_nat_lang_to_arrow.sh) | molnl: トークン化済み parquet を分割済みの Arrow に変換 | 2026-03-02 |
| [`workflows/create_sample_vocab.sh`](../workflows/create_sample_vocab.sh) | 見本用の小さな SMILES 語彙ファイルを作成 | 2026-01-23 |

<a id="zinc"></a>

## ZINC-22 の取得

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`zinc22_tranche_inventory.py`](zinc22_tranche_inventory.py)<br>[`workflows/zinc22-inventory.sbatch`](../workflows/zinc22-inventory.sbatch) | 1. 2D の tranche ファイルを大きさつきで一覧化。取得はしない | 2026-10-05 |
| [`zinc22_fetch.py`](zinc22_fetch.py)<br>[`workflows/zinc22-fetch.sbatch`](../workflows/zinc22-fetch.sbatch) | 2. 一覧にあるファイルを取得。途中から再開可能 | 2026-10-05 |
| [`zinc22_reconcile.py`](zinc22_reconcile.py) | 3. 取得結果を一覧と照合 | 2026-10-05 |
| [`zinc22_verify_gzip.py`](zinc22_verify_gzip.py)<br>[`workflows/zinc22-verify-gzip.sbatch`](../workflows/zinc22-verify-gzip.sbatch) | 4. 全ファイルを末尾まで読み、壊れた転送を検出 | 2026-10-05 |
| [`zinc22_prepare.py`](zinc22_prepare.py)<br>[`workflows/zinc22-prepare.sbatch`](../workflows/zinc22-prepare.sbatch) | 5. ファイルごとにトークン化し、詰め込んでシャードを作成 | 2026-10-05 |
| [`zinc22_assemble.py`](zinc22_assemble.py)<br>[`workflows/zinc22-assemble.sbatch`](../workflows/zinc22-assemble.sbatch) | 6. 詰めたブロックを train・valid・test に割り当て | 2026-10-05 |
| [`zinc22_manifest.py`](zinc22_manifest.py) | 7. できあがったコーパスの内容を 1 つの manifest に記録 | 2026-10-05 |
| [`profile_smiles_corpus.py`](profile_smiles_corpus.py)<br>[`workflows/profile-smiles-corpus.sbatch`](../workflows/profile-smiles-corpus.sbatch) | ZINC-22 の指示にある各フィルタで SMILES コーパスから何件落ちるかの集計 | 2026-10-05 |

<a id="persize"></a>

## モデルサイズごとの学習スクリプト（初期からの起動用）

| スクリプト | 担当 | 追加日 |
|---|---|---|
| `workflows/03a-compounds-train-gpt2-{small,medium,large,xl}.sh` (4 ファイル) | compounds GPT-2 の事前学習 | 2026-03-19 |
| `workflows/03a-{genome_sequence,molecule_nat_lang,protein_sequence,rna}-train-{small,medium,large,xl}.sh` (16 ファイル) | 名前にあるモダリティの GPT-2 の事前学習 | 2026-01-23 |
| `workflows/03a-{genome_sequence,molecule_nat_lang,protein_sequence}-train-small-extend.sh` (3 ファイル) | `gpt2_small_extend` の config による GPT-2 small の事前学習 | 2026-06-08 |
| [`workflows/03a-genome_sequence-train-gpt2-small-subset.sh`](../workflows/03a-genome_sequence-train-gpt2-small-subset.sh) | 生物種サブセット 1 つでの genome GPT-2 small の事前学習 | 2026-06-08 |
| [`workflows/03b-genome_sequence-train-wandb-small.sh`](../workflows/03b-genome_sequence-train-wandb-small.sh) | Weights & Biases の記録を有効にした genome GPT-2 small の事前学習 | 2026-01-23 |
| `workflows/03c-{compounds,molecule_nat_lang,protein_sequence,rna}-train-bert-{small,medium,large}.sh` (12 ファイル) | 名前にあるモダリティの BERT の事前学習 | 2026-01-23 |
| `workflows/03c-genome_sequence-train-bert-{small,medium,large,xl}.sh` (4 ファイル) | genome BERT の事前学習 | 2026-01-23 |
| [`workflows/03c-genome_sequence-train-bert-small-subset.sh`](../workflows/03c-genome_sequence-train-bert-small-subset.sh) | 生物種サブセット 1 つでの genome BERT small の事前学習 | 2026-06-08 |
| `workflows/03d-genome_sequence-train-dnabert2-{small,medium,large}.sh` (3 ファイル) | ゲノム配列での DNABERT-2 の事前学習 | 2026-01-23 |
| `workflows/03e-protein_sequence-train-esm2-{small,medium,large}.sh` (3 ファイル) | タンパク質配列での ESM-2 の事前学習 | 2026-01-23 |
| `workflows/03g-compounds-train-chemberta2-{small,medium,large}.sh` (3 ファイル) | SMILES での ChemBERTa-2 の事前学習 | 2026-01-23 |
| `workflows/03h-{compounds,genome_sequence,molecule_nat_lang,protein_sequence}-train-llama-{small,medium,large}.sh` (12 ファイル) | 名前にあるモダリティの Llama の事前学習 | 2026-05-19 |
| `workflows/03h-{genome_sequence,molecule_nat_lang,protein_sequence}-train-llama-xl.sh` (3 ファイル) † | 名前にあるモダリティの Llama xl の事前学習 | 2026-05-19 |
| `workflows/03h-{molecule_nat_lang,protein_sequence}-train-llama-small-extend.sh` (2 ファイル) | 延長版の config による Llama small の事前学習 | 2026-06-08 |
| `workflows/03i-{compounds,genome_sequence,molecule_nat_lang,protein_sequence,rna}-train-roberta-{small,medium,large}.sh` (15 ファイル) | 名前にあるモダリティの RoBERTa の事前学習 | 2026-05-19 |
| `workflows/03a-compounds_chembl-train-gpt2-{small,medium,large,xl}.sh` (4 ファイル)<br>`workflows/03c-compounds_chembl-train-bert-{small,medium,large}.sh` (3 ファイル) | compounds GPT-2・BERT の ChEMBL でのファインチューニング | 2026-03-13 |
| `workflows/03a-compounds_guacamol-train-{small,medium,large,xl}.sh` (4 ファイル)<br>`workflows/03c-compounds_guacamol-train-bert-{small,medium,large}.sh` (3 ファイル) | compounds GPT-2・BERT の GuacaMol でのファインチューニング | 2026-01-23 |
| `workflows/03a-genome_sequence_clinvar-train-gpt2-{small,medium,large,xl}.sh` (4 ファイル)<br>`workflows/03c-genome_sequence_clinvar-train-bert-{small,medium,large}.sh` (3 ファイル) | genome GPT-2・BERT の ClinVar でのファインチューニング | 2026-03-13 |
| `workflows/03a-molecule_nat_lang_mol_instructions-train-{small,medium,large,xl}.sh` (4 ファイル)<br>`workflows/03c-molecule_nat_lang_mol_instructions-train-bert-{small,medium,large}.sh` (3 ファイル) | molnl GPT-2・BERT の Mol-Instructions でのファインチューニング | 2026-03-11 |
| `workflows/03a-protein_sequence_proteingym-train-gpt2-{small,medium,large,xl}.sh` (4 ファイル)<br>`workflows/03c-protein_sequence_proteingym-train-bert-{small,medium,large}.sh` (3 ファイル) | protein GPT-2・BERT の ProteinGym DMS でのファインチューニング | 2026-03-12 |
| `workflows/03a-rna_celltype-train-gpt2-{small,medium,large,xl}.sh` (4 ファイル)<br>`workflows/03c-rna_celltype-train-bert-{small,medium,large}.sh` (3 ファイル) | rna GPT-2・BERT の Geneformer 細胞種データでのファインチューニング | 2026-03-13 |
| [`workflows/debug_protein_bert.sh`](../workflows/debug_protein_bert.sh) | protein BERT の学習がうまくいかないときの確認 | 2026-01-23 |

<a id="bert"></a>

## 複数モダリティ共通の BERT 学習スクリプト

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/bert-grid.sbatch`](../workflows/bert-grid.sbatch) | **BERT 学習の主力。** rna・protein・compounds・molnl の 1 arm の 1 区間を実行。再開の前に checkpoint が同じ日程のものかを確認 | 2026-09-17 |
| [`workflows/submit-bert-grids.sh`](../workflows/submit-bert-grids.sh) | 2026-09-17 の BERT Grid 30 arm と精度確認 2 本を投入 | 2026-09-17 |
| [`verify_bert_grid_launch.py`](verify_bert_grid_launch.py) | 上の 32 本を投入前に指示と照合 | 2026-09-17 |
| [`workflows/bert-eval-only.sbatch`](../workflows/bert-eval-only.sbatch) | 既存の checkpoint 1 つを Grid と同じ方法で評価。学習はしない | 2026-11-19 |
| [`workflows/bert-precision-check.sbatch`](../workflows/bert-precision-check.sbatch) | rna BERT small での fp32 と bf16 の loss の比較 | 2026-09-17 |
| [`workflows/bert-tput-arm.sbatch`](../workflows/bert-tput-arm.sbatch) | BERT の実行設定 1 つについて 1 step の所要時間を測定 | 2026-09-17 |
| [`workflows/bert-crossdoc-probe.sbatch`](../workflows/bert-crossdoc-probe.sbatch) | 詰めたブロックの中で文書の境目をまたぐ attention が影響するかの試験（compounds BERT small） | 2026-08-10 |
| [`bert_grid_summary.py`](bert_grid_summary.py)<br>[`plot_grid_analysis.py`](plot_grid_analysis.py)<br>[`workflows/bert-grid-analysis.sbatch`](../workflows/bert-grid-analysis.sbatch) | BERT Grid を 1 run 1 行にまとめ、最良値や最良の学習率とサイズの関係を作図 | 2026-09-28 |
| [`plot_grid_lr_boundary_fits.py`](plot_grid_lr_boundary_fits.py)<br>[`workflows/grid-lr-boundary-fits.sbatch`](../workflows/grid-lr-boundary-fits.sbatch) | 学習が崩壊する学習率とモデルサイズの関係を作図（xl を含む場合と除く場合） | 2026-11-29 |
| [`early_stopping_probe.py`](early_stopping_probe.py)<br>[`workflows/early-stopping-probe.sbatch`](../workflows/early-stopping-probe.sbatch) | 早期停止が規則どおりの位置で発火するかを GPT-2 と BERT で確認 | 2026-11-16 |
| [`extension_scheduler_rewrite.py`](extension_scheduler_rewrite.py) | checkpoint の `scheduler.pt` を、延長後の日程に書き換え | 2026-11-19 |
| [`probe_extend_resume_scheduler.py`](probe_extend_resume_scheduler.py)<br>[`workflows/probe-extend-resume-scheduler.sbatch`](../workflows/probe-extend-resume-scheduler.sbatch) | BERT の延長を再開したとき、実際に何が復元されるかの実測 | 2026-11-18 |
| [`verify_resume_optimizer_state.py`](verify_resume_optimizer_state.py)<br>[`workflows/molnl-verify-resume-moments.sbatch`](../workflows/molnl-verify-resume-moments.sbatch) | 再開した run が optimizer のモーメントを復元したか、0 から始めたかの確認 | 2026-11-19 |

<a id="compounds"></a>

## compounds

| スクリプト | 担当 | 追加日 |
|---|---|---|
| `workflows/compounds-ladder-{bert,gpt2}.sbatch` (2 ファイル) | compounds のサイズ系列の 1 サイズを、グローバルバッチ 2,560 で学習 | 2026-10-30 |
| [`workflows/compounds-gpt2-grid.sbatch`](../workflows/compounds-gpt2-grid.sbatch) | **現行の GPT-2 用。** 1 arm を実行し、値はすべて config から取得 | 2026-10-01 |
| [`workflows/compounds-lr-sweep.sbatch`](../workflows/compounds-lr-sweep.sbatch) | 以前の GPT-2 学習率走査。学習率をコマンドラインで渡すため、config に値が残らない | 2026-09-06 |
| [`workflows/compounds-seed-variance.sbatch`](../workflows/compounds-seed-variance.sbatch) | GPT-2 の 1 サイズを seed だけ変えて反復 | 2026-09-04 |
| [`workflows/submit-compounds-bert-grid.sh`](../workflows/submit-compounds-bert-grid.sh) | 2026-09-30 の BERT 13 本（サイズ別の Grid と seed 違いの反復）を投入 | 2026-09-30 |
| [`workflows/submit-compounds-gpt2-seedvar.sh`](../workflows/submit-compounds-gpt2-seedvar.sh) | seed だけが違う GPT-2 large 3 本を投入 | 2026-11-20 |
| [`compounds_seedvar_spread.py`](compounds_seedvar_spread.py)<br>[`workflows/compounds-seedvar-spread.sbatch`](../workflows/compounds-seedvar-spread.sbatch) | 上の 3 本での、終盤の上昇幅のばらつき | 2026-11-20 |
| [`workflows/compounds-seed-ext45k.sbatch`](../workflows/compounds-seed-ext45k.sbatch) | 30,000 step の出力から 45,000 step 用の出力先を用意（名前の seed は乱数の種ではない） | 2026-10-28 |
| [`compounds_trainval_curve_tsv.py`](compounds_trainval_curve_tsv.py)<br>[`workflows/compounds-trainval-curve.sbatch`](../workflows/compounds-trainval-curve.sbatch) | BERT の 3 段をつないだ 1〜45,000 step の train・valid 曲線の表 | 2026-11-02 |
| [`compounds_batch_sweep_arms.py`](compounds_batch_sweep_arms.py)<br>[`workflows/compounds-batch-sweep-arms.sbatch`](../workflows/compounds-batch-sweep-arms.sbatch) | バッチサイズ Grid: arm を導出し、指示書の表と照合 | 2026-11-19 |
| [`compounds_batch_sweep_added_arms.py`](compounds_batch_sweep_added_arms.py)<br>[`workflows/compounds-batch-sweep-added-arms.sbatch`](../workflows/compounds-batch-sweep-added-arms.sbatch) | バッチサイズ Grid: 2026-11-27b の指示で追加された arm を導出 | 2026-11-27 |
| [`compounds_batch_sweep_configs.py`](compounds_batch_sweep_configs.py) | バッチサイズ Grid: 導出した arm から config を作成 | 2026-11-19 |
| [`workflows/compounds-stage2-preflight.sbatch`](../workflows/compounds-stage2-preflight.sbatch) | バッチサイズ Grid: 段の投入前に行うテスト・linter・空撃ち | 2026-12-01 |
| [`workflows/submit-compounds-batch-sweep.sh`](../workflows/submit-compounds-batch-sweep.sh) | バッチサイズ Grid: 一覧から arm を投入 | 2026-11-19 |
| [`compounds_daily_snapshot.py`](compounds_daily_snapshot.py)<br>[`workflows/compounds-bsweep-daily-check.sbatch`](../workflows/compounds-bsweep-daily-check.sbatch) | バッチサイズ Grid: 無人の日次チェック。報告のみで、投入や停止はしない | 2026-12-08 |
| [`compounds_batch_sweep_progress.py`](compounds_batch_sweep_progress.py)<br>[`workflows/compounds-batch-sweep-progress.sbatch`](../workflows/compounds-batch-sweep-progress.sbatch) | バッチサイズ Grid: 各 arm の到達 step | 2026-11-20 |
| [`compounds_batch_sweep_manifests.py`](compounds_batch_sweep_manifests.py)<br>[`workflows/compounds-batch-sweep-manifests.sbatch`](../workflows/compounds-batch-sweep-manifests.sbatch) | バッチサイズ Grid: 各 run の `run_manifest.json` を計画と照合 | 2026-11-20 |
| [`compounds_batch_sweep_curves.py`](compounds_batch_sweep_curves.py)<br>[`workflows/compounds-batch-sweep-curves.sbatch`](../workflows/compounds-batch-sweep-curves.sbatch) | バッチサイズ Grid: loss 曲線の表と arm ごとの集計 | 2026-11-20 |
| [`compounds_batch_sweep_cells.py`](compounds_batch_sweep_cells.py)<br>[`workflows/compounds-batch-sweep-cells.sbatch`](../workflows/compounds-batch-sweep-cells.sbatch) | バッチサイズ Grid: cell ごとの表。最良の学習率が試した範囲のどこにあったかを含む | 2026-11-27 |
| [`compounds_batch_sweep_spread.py`](compounds_batch_sweep_spread.py) | バッチサイズ Grid: 予算の同じ割合の時点で、バッチサイズ間にどれだけ差があるか | 2026-11-24 |
| [`compounds_reval_points.py`](compounds_reval_points.py)<br>[`workflows/compounds-reval-points.sbatch`](../workflows/compounds-reval-points.sbatch) | バッチ 2,560 の arm を測り直す checkpoint を選び、結果を回収 | 2026-11-19 |
| [`workflows/submit-compounds-reval.sh`](../workflows/submit-compounds-reval.sh) | 上の測り直しを 1 点 1 ジョブで投入 | 2026-11-19 |
| [`compounds_ladder_table.py`](compounds_ladder_table.py)<br>[`workflows/compounds-ladder-table.sbatch`](../workflows/compounds-ladder-table.sbatch) | サイズ系列の表を run の出力から作成 | 2026-10-28 |
| [`build_loss_curve_tsv.py`](build_loss_curve_tsv.py)<br>[`workflows/compounds-loss-curves.sbatch`](../workflows/compounds-loss-curves.sbatch) | train・valid の loss を 1 評価点 1 行で集計 | 2026-10-16 |
| [`build_compounds_curve_tsv.py`](build_compounds_curve_tsv.py)<br>[`workflows/compounds-curve-tsv.sbatch`](../workflows/compounds-curve-tsv.sbatch) | compounds の loss 曲線を BERT・GPT-2 とも 1 つの表に集約 | 2026-09-25 |
| [`collect_compounds_gpt2_runs.py`](collect_compounds_gpt2_runs.py)<br>[`workflows/collect-compounds-gpt2-runs.sbatch`](../workflows/collect-compounds-gpt2-runs.sbatch) | GPT-2 の全 run と評価点を log から一覧化 | 2026-09-24 |
| [`compounds_downstream_eval.py`](compounds_downstream_eval.py)<br>[`workflows/compounds-downstream-eval.sbatch`](../workflows/compounds-downstream-eval.sbatch) | 下流評価。凍結した表現に対するプローブ | 2026-10-16 |
| [`compounds_downstream_table.py`](compounds_downstream_table.py)<br>[`workflows/compounds-downstream-table.sbatch`](../workflows/compounds-downstream-table.sbatch) | 上の結果を 1 つの表に集約 | 2026-10-28 |
| [`fetch_tdc_eval_sets.py`](fetch_tdc_eval_sets.py)<br>[`workflows/fetch-tdc-eval-sets.sbatch`](../workflows/fetch-tdc-eval-sets.sbatch) | 下流評価で使う TDC のデータを取得 | 2026-10-06 |
| [`workflows/tdc-env.sbatch`](../workflows/tdc-env.sbatch) | TDC 用の別環境を構築 | 2026-10-06 |
| [`measure_eval_train_overlap.py`](measure_eval_train_overlap.py)<br>[`measure_pack_adjacency_similarity.py`](measure_pack_adjacency_similarity.py)<br>[`workflows/compounds-corpus-audit.sbatch`](../workflows/compounds-corpus-audit.sbatch) | コーパスの監査 2 件。評価データとの重なりと、同じブロックに入る分子どうしの類似度 | 2026-08-31 |
| [`map_corpus_source_ranges.py`](map_corpus_source_ranges.py)<br>[`workflows/compounds-corpus-structure.sbatch`](../workflows/compounds-corpus-structure.sbatch) | コーパスの各区間がどの元データ由来かの特定。ジョブは n-gram 基準線の計算も実施 | 2026-09-04 |
| [`measure_clm_ngram_baselines.py`](measure_clm_ngram_baselines.py)<br>[`workflows/compounds-clm-baselines.sbatch`](../workflows/compounds-clm-baselines.sbatch) | 一様・unigram・bigram の loss。モデルを使わない予測の水準 | 2026-09-04 |
| [`workflows/bert-endpoint-rescore.sbatch`](../workflows/bert-endpoint-rescore.sbatch) | 完走した BERT を、先頭の行ではなく無作為に選んだ評価行で採点し直し（`eval_mlm_checkpoint.py` を使用） | 2026-08-21 |
| [`workflows/compounds-bert-microbatch-trial.sbatch`](../workflows/compounds-bert-microbatch-trial.sbatch) | 1 GPU に載る最大のバッチと 1 step の所要時間を測定 | 2026-09-15 |
| [`workflows/compounds-bert-pilot.sbatch`](../workflows/compounds-bert-pilot.sbatch) | 初期の試走。loss 2.16 の停滞が step 数と学習率のどちらによるかの切り分け | 2026-10-30 |
| [`workflows/compounds-probe-gpt2-small.sbatch`](../workflows/compounds-probe-gpt2-small.sbatch) | 詰めたデータでの GPT-2 small の初期確認（60 回のみ） | 2026-08-20 |
| [`count_packed_molecules.py`](count_packed_molecules.py)<br>[`workflows/count-packed-molecules.sbatch`](../workflows/count-packed-molecules.sbatch) | 詰めたコーパスに入っている分子数を分割ごとに計数 | 2026-10-06 |
| [`count_scaffolds.py`](count_scaffolds.py)<br>[`workflows/count-scaffolds.sbatch`](../workflows/count-scaffolds.sbatch) | Bemis-Murcko 骨格の種類数を計数 | 2026-10-05 |
| [`compare_shards.py`](compare_shards.py) | 詰めたシャード 2 つがトークン単位で同一かの確認 | 2026-10-06 |
| [`compounds_length_dist.py`](compounds_length_dist.py) † | pad を除いた分子長の分布 | 2026-07-30 |
| [`organix13_length_survey.py`](organix13_length_survey.py) † | OrganiX13 の打ち切り前のトークン長と、128・256 を超える分子の性状 | 2026-07-30 |
| `verify_compounds_report_2026_12_{08,09}.py` (2 ファイル) | その日付の進捗報告書に引用した数値をすべて再計算 | 2026-12-08 |

<a id="genome"></a>

## genome_sequence

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/genome-gpt2-train.sbatch`](../workflows/genome-gpt2-train.sbatch) | **現行の GPT-2 用**（9 エポック）。1 ジョブ 1 サブセットで、`RUN_TAG` により系列を分離 | 2026-10-01 |
| [`workflows/genome-bert-train.sbatch`](../workflows/genome-bert-train.sbatch) | **現行の BERT 用。** 1 ジョブ 1 サブセット | 2026-08-24 |
| [`workflows/submit-genome-bert-production.sh`](../workflows/submit-genome-bert-production.sh) | BERT の本番 run をサブセットごとに 1 ジョブで投入 | 2026-08-24 |
| [`workflows/genome-train.sbatch`](../workflows/genome-train.sbatch) | 以前の学習用（3 エポックの系列）。タグが無く、別系列を流すと同じ出力先に書き込む | 2026-08-12 |
| [`workflows/submit-genome-production.sh`](../workflows/submit-genome-production.sh) | `genome-train.sbatch` を全サブセット分、独立したジョブで投入 | 2026-08-12 |
| [`workflows/submit-genome-chain.sh`](../workflows/submit-genome-chain.sh) | `genome-train.sbatch` を 1 サブセットについて連鎖ジョブで投入 | 2026-08-12 |
| [`verify_genome_training_source.py`](verify_genome_training_source.py)<br>[`workflows/genome-1024-verify.sbatch`](../workflows/genome-1024-verify.sbatch) | run が意図した作り直し後のデータを読むかの確認。ジョブは 1,024 トークン版に適用 | 2026-08-05 |
| [`workflows/genome-schedule-check.sbatch`](../workflows/genome-schedule-check.sbatch) | 学習せずに、config が決める日程を表示 | 2026-10-15 |
| [`workflows/genome-lr-sweep.sbatch`](../workflows/genome-lr-sweep.sbatch) | GPT-2 の学習率の事前確認（8,000 step） | 2026-08-12 |
| [`workflows/genome-stability-sweep.sbatch`](../workflows/genome-stability-sweep.sbatch) | 21 本すべてが後半で発散した後の、GPT-2 の学習率と減衰長の全長走査 | 2026-08-13 |
| [`workflows/genome-stability-round2.sbatch`](../workflows/genome-stability-round2.sbatch) | 上の走査の 2 回目 | 2026-10-30 |
| [`workflows/genome-bert-lr-probe.sbatch`](../workflows/genome-bert-lr-probe.sbatch) | BERT の学習率の試験 | 2026-10-30 |
| [`workflows/genome-e2e-resume.sbatch`](../workflows/genome-e2e-resume.sbatch) | 再開した run が最初からでなく続きから進むかの確認 | 2026-10-30 |
| [`workflows/genome-bert-compile-isolate.sbatch`](../workflows/genome-bert-compile-isolate.sbatch) | BERT のコンパイル失敗の原因の切り分け | 2026-10-30 |
| [`workflows/genome-io-diagnose.sbatch`](../workflows/genome-io-diagnose.sbatch) | GPT-2 の 1 step の所要時間が、ファイル読み出しの遅延で決まっているかの診断 | 2026-10-30 |
| [`workflows/genome-staged-probe.sbatch`](../workflows/genome-staged-probe.sbatch) | データをノード内の NVMe に置いた場合の所要時間の測定 | 2026-08-12 |
| [`workflows/genome-bert-throughput.sbatch`](../workflows/genome-bert-throughput.sbatch) | BERT のマイクロバッチの形の比較 | 2026-10-30 |
| [`workflows/genome-reprobe-2560.sbatch`](../workflows/genome-reprobe-2560.sbatch) | グローバルバッチ 2,560 での所要時間の再測定 | 2026-10-30 |
| [`workflows/genome-reprobe-single.sbatch`](../workflows/genome-reprobe-single.sbatch) | 同上、GPT-2 を 1 ジョブ 1 点で測定 | 2026-10-30 |
| [`workflows/genome-reprobe-bert-single.sbatch`](../workflows/genome-reprobe-bert-single.sbatch) | 同上、BERT を 1 ジョブ 1 点で測定 | 2026-10-30 |
| [`verify_bert_from_gpt2.py`](verify_bert_from_gpt2.py)<br>[`workflows/genome-verify-derived.sbatch`](../workflows/genome-verify-derived.sbatch) | 導出した BERT 用データを元の GPT-2 用データと照合 | 2026-09-04 |
| [`audit_genome_heldout.py`](audit_genome_heldout.py)<br>[`workflows/genome-heldout-audit.sbatch`](../workflows/genome-heldout-audit.sbatch) | 除外したヒト染色体が学習データに入っていないことの確認 | 2026-09-04 |
| [`analyze_genome_window_loss.py`](analyze_genome_window_loss.py)<br>[`workflows/genome-window-loss-scan.sbatch`](../workflows/genome-window-loss-scan.sbatch) | 窓の長さごとに捨てられる塩基の内訳 | 2026-09-01 |
| [`genome_window_loss.py`](genome_window_loss.py)<br>[`genome_degenerate_baselines.py`](genome_degenerate_baselines.py)<br>[`workflows/genome-parallel-analyses.sbatch`](../workflows/genome-parallel-analyses.sbatch) | サブセットごとの、窓切りで失われる塩基と、入力を見ない予測の loss | 2026-09-08 |
| [`workflows/genome-baseline-tally.sbatch`](../workflows/genome-baseline-tally.sbatch) | 同じ基準線を 1 つのビルドについて計算（`genome_degenerate_baselines.py` を使用） | 2026-09-25 |
| [`score_genome_bert_final.py`](score_genome_bert_final.py)<br>[`workflows/genome-final-scoring.sbatch`](../workflows/genome-final-scoring.sbatch) | 完走した BERT run の事前学習の最終採点 | 2026-09-08 |
| [`score_genome_gpt2_final.py`](score_genome_gpt2_final.py)<br>[`workflows/genome-gpt2-final-scoring.sbatch`](../workflows/genome-gpt2-final-scoring.sbatch) | 完走した GPT-2 run の事前学習の最終採点 | 2026-09-16 |
| [`aggregate_genome_bert_runs.py`](aggregate_genome_bert_runs.py) | BERT の本番 run を CSV に集計 | 2026-08-26 |
| [`genome_results_table.py`](genome_results_table.py) | 21 run の結果の表（併せて読む共変量つき） | 2026-09-08 |
| [`genome_parameter_counts.py`](genome_parameter_counts.py)<br>[`workflows/genome-parameter-counts.sbatch`](../workflows/genome-parameter-counts.sbatch) | 埋め込みを分けたパラメータ数 | 2026-10-22 |
| [`genome_loss_curves.py`](genome_loss_curves.py)<br>[`plot_genome_loss_curves.py`](plot_genome_loss_curves.py)<br>[`workflows/genome-loss-curves.sbatch`](../workflows/genome-loss-curves.sbatch) | loss 曲線の表を作り、系列ごとに作図 | 2026-09-25 |
| [`plot_genome_schedule_measurement.py`](plot_genome_schedule_measurement.py)<br>[`workflows/genome-schedule-figures.sbatch`](../workflows/genome-schedule-figures.sbatch) | 日程の測定の図 | 2026-10-19 |
| [`figs/plot_genome_b21_curves.py`](figs/plot_genome_b21_curves.py)<br>[`figs/plot_genome_schedule_comparison.py`](figs/plot_genome_schedule_comparison.py)<br>[`workflows/genome-regen-figs.sbatch`](../workflows/genome-regen-figs.sbatch) | 以前の GPT-2 の図を Slurm の log から描き直し | 2026-08-21 |
| [`analyze_subset_composition.py`](analyze_subset_composition.py) | 21 サブセットの生物種構成 | 2026-06-16 |

<a id="clinvar"></a>

## genome: ClinVar 評価

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/genome-clinvar-prep.sbatch`](../workflows/genome-clinvar-prep.sbatch) | 評価器が読む ClinVar の表を作成 | 2026-10-30 |
| [`rebuild_clinvar_windows.py`](rebuild_clinvar_windows.py) | モデルの学習時と同じ長さで ClinVar の窓を切り直し | 2026-09-09 |
| [`filter_clinvar_by_review_status.py`](filter_clinvar_by_review_status.py) | ClinVar の表を review status で絞り込み | 2026-07-30 |
| [`clinvar_label_check.py`](clinvar_label_check.py) | ラベルを各変異の影響注釈と照合 | 2026-09-09 |
| [`clinvar_heldout_counts.py`](clinvar_heldout_counts.py)<br>[`workflows/genome-clinvar-heldout-counts.sbatch`](../workflows/genome-clinvar-heldout-counts.sbatch) | 除外した染色体にある変異の件数 | 2026-09-08 |
| [`workflows/genome-clinvar-zeroshot.sbatch`](../workflows/genome-clinvar-zeroshot.sbatch) | 系列全体のゼロショット採点。サブセットごとに採用 checkpoint 1 つ | 2026-09-08 |
| [`clinvar_zeroshot_bert_rescore.py`](clinvar_zeroshot_bert_rescore.py)<br>[`workflows/genome-zeroshot-bert-rescore.sbatch`](../workflows/genome-zeroshot-bert-rescore.sbatch) | 入力の形と採点位置を明示した BERT のゼロショット採点 | 2026-10-23 |
| [`workflows/genome-zeroshot-bert-rescore-all.sbatch`](../workflows/genome-zeroshot-bert-rescore-all.sbatch) | 同じ採点を系列の全 run について 1 ジョブで実行 | 2026-10-23 |
| [`workflows/genome-zeroshot-window-array.sbatch`](../workflows/genome-zeroshot-window-array.sbatch) | 同じ採点を窓全体について、サブセットごとの配列ジョブで実行 | 2026-10-28 |
| [`check_clinvar_scored_position.py`](check_clinvar_scored_position.py)<br>[`workflows/genome-check-scored-position.sbatch`](../workflows/genome-check-scored-position.sbatch) | 1 か所の採点がどの塩基を読んでいるかの確認 | 2026-10-23 |
| [`clinvar_zeroshot_wrapper_check.py`](clinvar_zeroshot_wrapper_check.py)<br>[`workflows/genome-zeroshot-wrapper-check.sbatch`](../workflows/genome-zeroshot-wrapper-check.sbatch) | 窓を学習時と同じ形で包むと BERT の値が変わるかの確認 | 2026-10-23 |
| [`clinvar_zeroshot_by_chromosome.py`](clinvar_zeroshot_by_chromosome.py)<br>[`workflows/genome-zeroshot-by-chromosome.sbatch`](../workflows/genome-zeroshot-by-chromosome.sbatch) | 染色体ごとのゼロショット AUROC | 2026-10-23 |
| [`clinvar_zeroshot_window_table.py`](clinvar_zeroshot_window_table.py)<br>[`workflows/genome-zeroshot-window-table.sbatch`](../workflows/genome-zeroshot-window-table.sbatch) | 報告に使うゼロショットの表。染色体別と件数加重平均 | 2026-10-28 |
| [`clinvar_zeroshot_range_table.py`](clinvar_zeroshot_range_table.py)<br>[`clinvar_range_interval_table.py`](clinvar_range_interval_table.py)<br>[`compare_zeroshot_passes.py`](compare_zeroshot_passes.py)<br>[`check_per_variant_outputs.py`](check_per_variant_outputs.py)<br>[`workflows/genome-zeroshot-ranges-analysis.sbatch`](../workflows/genome-zeroshot-ranges-analysis.sbatch) | 足し込む範囲ごとの解析。範囲別 AUROC、対照との区間比較、採点どうしの一致、変異ごとの値の有無 | 2026-11-02 |
| [`clinvar_zeroshot_baselines.py`](clinvar_zeroshot_baselines.py) | ゼロショットの値に対する、モデルを使わない基準線 | 2026-09-09 |
| [`clinvar_linear_probe.py`](clinvar_linear_probe.py)<br>[`workflows/genome-clinvar-linear-probe.sbatch`](../workflows/genome-clinvar-linear-probe.sbatch) | 凍結した表現に対する線形プローブと、モデルを使わない対照 | 2026-09-09 |
| [`check_probe_split.py`](check_probe_split.py)<br>[`workflows/genome-check-probe-split.sbatch`](../workflows/genome-check-probe-split.sbatch) | プローブの分割を出力から読み戻して確認 | 2026-10-27 |
| [`clinvar_probe_fold_table.py`](clinvar_probe_fold_table.py)<br>[`workflows/genome-probe-fold-table.sbatch`](../workflows/genome-probe-fold-table.sbatch) | プローブの染色体別 AUROC の表 | 2026-10-30 |
| [`clinvar_final_analysis.py`](clinvar_final_analysis.py)<br>[`workflows/genome-clinvar-fold-analysis.sbatch`](../workflows/genome-clinvar-fold-analysis.sbatch) | 分割ごとの AUROC と、基準線との対応づけた差 | 2026-09-09 |
| [`workflows/genome-clinvar-ep9-analysis.sbatch`](../workflows/genome-clinvar-ep9-analysis.sbatch) | 9 エポックの系列についての同じ解析と比較 | 2026-10-15 |
| [`clinvar_arch_pairs.py`](clinvar_arch_pairs.py)<br>[`clinvar_results_table.py`](clinvar_results_table.py)<br>[`workflows/genome-clinvar-results.sbatch`](../workflows/genome-clinvar-results.sbatch) | 結果の表と、採点方法どうしの対応づけた差 | 2026-09-30 |
| [`workflows/genome-clinvar-results-v2.sbatch`](../workflows/genome-clinvar-results-v2.sbatch) | 結果の表のみ。GPT-2 の両エポック系列を収録 | 2026-10-22 |
| [`clinvar_arch_pair_values.py`](clinvar_arch_pair_values.py)<br>[`workflows/genome-arch-pair-values.sbatch`](../workflows/genome-arch-pair-values.sbatch) | 対応づけた差のもとになった AUROC をサブセットごとに 1 行で出力 | 2026-10-23 |
| [`clinvar_window_arch_compare.py`](clinvar_window_arch_compare.py)<br>[`workflows/genome-window-arch-compare.sbatch`](../workflows/genome-window-arch-compare.sbatch) | 採点位置を揃えた GPT-2 と BERT の比較 | 2026-10-28 |
| [`clinvar_group_correlations.py`](clinvar_group_correlations.py)<br>[`workflows/genome-group-correlations.sbatch`](../workflows/genome-group-correlations.sbatch) | サブセットの性状と AUROC の、群の中での相関 | 2026-10-01 |
| [`run_clinvar_eval_subsets.py`](run_clinvar_eval_subsets.py)<br>[`workflows/eval-clinvar-subset-ckpts.sh`](../workflows/eval-clinvar-subset-ckpts.sh) | 以前の、サブセット全体に対するゼロショット評価 | 2026-06-16 |
| `finetune_clinvar_{bert,gpt2}.py` (2 ファイル) | checkpoint 1 つを ClinVar の分類器としてファインチューニング | 2026-06-25 |
| `run_clinvar_finetune_{bert,gpt2}_subsets.py` (2 ファイル)<br>`workflows/eval-clinvar-finetune-{bert,gpt2}.sh` (2 ファイル) | 上のファインチューニングを全サブセットの checkpoint に実行 | 2026-06-25 |
| [`clinvar_aggregate.py`](clinvar_aggregate.py) | 変異ごとの予測を系列全体で集計 | 2026-09-09 |

<a id="molnl"></a>

## molecule_nat_lang（molnl）

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/molnl-bert-ladder.sbatch`](../workflows/molnl-bert-ladder.sbatch) | サイズ系列・学習率の Grid・延長に使う BERT 用。バッチサイズ Grid は `bert-grid.sbatch` を使用 | 2026-09-07 |
| [`workflows/molnl-gpt2-grid.sbatch`](../workflows/molnl-gpt2-grid.sbatch) | GPT-2 の学習率の Grid。日程は config に記載 | 2026-09-25 |
| [`workflows/molnl-gpt2-ladder.sbatch`](../workflows/molnl-gpt2-ladder.sbatch) | GPT-2 のサイズ系列。日程をコマンドラインで渡すため、config に値が残らない | 2026-09-07 |
| [`workflows/molnl-gpt2-extend.sbatch`](../workflows/molnl-gpt2-extend.sbatch) | 完走した GPT-2 run を日程の先まで延長 | 2026-11-16 |
| [`workflows/molnl-extend-prepare.sbatch`](../workflows/molnl-extend-prepare.sbatch) | 2026-11-16 の延長 7 本の準備。最終 checkpoint を run ごとの出力先に複製 | 2026-11-16 |
| [`molnl_extend_status.py`](molnl_extend_status.py)<br>[`molnl_extended_curves_tsv.py`](molnl_extended_curves_tsv.py)<br>[`workflows/molnl-extend-report.sbatch`](../workflows/molnl-extend-report.sbatch) | 延長が止まった位置と理由、7 本をまとめた曲線の表 | 2026-11-17 |
| [`molnl_batch_sweep_arms.py`](molnl_batch_sweep_arms.py)<br>[`workflows/molnl-batch-sweep-arms.sbatch`](../workflows/molnl-batch-sweep-arms.sbatch) | バッチサイズ Grid: arm を導出し、指示書の表と照合 | 2026-11-20 |
| [`molnl_batch_sweep_configs.py`](molnl_batch_sweep_configs.py) | バッチサイズ Grid: config を作成 | 2026-11-20 |
| [`molnl_batch_shape_timing.py`](molnl_batch_shape_timing.py)<br>[`workflows/molnl-batch-sweep-shape.sbatch`](../workflows/molnl-batch-sweep-shape.sbatch) | バッチサイズ Grid: 1 GPU に載せるブロック数の候補ごとに所要時間を測定 | 2026-11-20 |
| [`molnl_batch_shape_choice.py`](molnl_batch_shape_choice.py) | バッチサイズ Grid: 上の測定から 1 GPU のブロック数を決定 | 2026-11-20 |
| [`workflows/submit-molnl-batch-sweep.sh`](../workflows/submit-molnl-batch-sweep.sh) | バッチサイズ Grid: 一覧から arm を投入 | 2026-11-20 |
| [`workflows/molnl-batch-sweep-gpt2.sbatch`](../workflows/molnl-batch-sweep-gpt2.sbatch) | バッチサイズ Grid: GPT-2 の 1 arm を実行 | 2026-11-20 |
| [`workflows/molnl-bsweep-daily-check.sbatch`](../workflows/molnl-bsweep-daily-check.sbatch) | バッチサイズ Grid: 無人の日次チェック | 2026-11-20 |
| [`molnl_batch_sweep_curves.py`](molnl_batch_sweep_curves.py)<br>[`molnl_batch_sweep_manifests.py`](molnl_batch_sweep_manifests.py)<br>[`workflows/molnl-bsweep-report.sbatch`](../workflows/molnl-bsweep-report.sbatch) | バッチサイズ Grid: 曲線、arm ごとの集計、manifest と計画の照合 | 2026-11-20 |
| [`molnl_batch_sweep_shapes_table.py`](molnl_batch_sweep_shapes_table.py) | バッチサイズ Grid: 指示書が求めるバッチの形の表 | 2026-11-20 |
| [`molnl_grid_winners.py`](molnl_grid_winners.py) | バッチサイズ Grid: cell ごとに最良だった学習率の倍率 | 2026-11-26 |
| [`molnl_grid_reading.py`](molnl_grid_reading.py) | バッチサイズ Grid: 発散した arm と最良のバッチ（本文に書くための読み取り） | 2026-11-27 |
| [`molnl_grid_data_order.py`](molnl_grid_data_order.py)<br>[`workflows/molnl-grid-data-order.sbatch`](../workflows/molnl-grid-data-order.sbatch) | バッチサイズ Grid: 2026-11-26 のデータ提出指示の 3 表 | 2026-11-26 |
| [`workflows/molnl-bert-batch-shape.sbatch`](../workflows/molnl-bert-batch-shape.sbatch) | 以前の、BERT でのバッチの形による速度の比較 | 2026-09-07 |
| [`molnl_bert_grid_summary.py`](molnl_bert_grid_summary.py) | BERT Grid の各 run の到達点 | 2026-09-28 |
| [`molnl_bert_grid_curves.py`](molnl_bert_grid_curves.py)<br>[`molnl_gpt2_ladder_curves.py`](molnl_gpt2_ladder_curves.py)<br>[`workflows/molnl-grid-curves.sbatch`](../workflows/molnl-grid-curves.sbatch) | BERT の学習率の Grid と GPT-2 のサイズ系列の曲線 | 2026-09-24 |
| [`molnl_gpt2_grid_window.py`](molnl_gpt2_grid_window.py) | GPT-2 の学習率の Grid を step の区間で比較 | 2026-09-25 |
| [`molnl_bert_size_figure.py`](molnl_bert_size_figure.py)<br>[`molnl_scaling.py`](molnl_scaling.py)<br>[`workflows/molnl-figures.sbatch`](../workflows/molnl-figures.sbatch) | molnl の図と、そのもとになる表をまとめて作成 | 2026-09-28 |
| [`molnl_curves_by_rate.py`](molnl_curves_by_rate.py) | 学習率ごとのパネルにサイズを重ねた曲線 | 2026-09-28 |
| [`molnl_seed_spread.py`](molnl_seed_spread.py) | 全 seed を描いた loss とサイズの関係 | 2026-10-01 |
| [`molnl_schedule_figure.py`](molnl_schedule_figure.py) | valid loss が底を打つ位置と日程の長さの関係 | 2026-10-23 |
| [`molnl_order1014_figures.py`](molnl_order1014_figures.py) | 2026-10-14 の指示への回答に使う 2 図 | 2026-10-19 |
| [`molnl_loss_figures.py`](molnl_loss_figures.py) | loss の図の共通描画コード（読み込み用で、単体では実行しない） | 2026-09-24 |
| [`molnl_all_curves_tsv.py`](molnl_all_curves_tsv.py)<br>[`workflows/molnl-all-curves.sbatch`](../workflows/molnl-all-curves.sbatch) | 全 run の全評価点を 1 つの表に集約 | 2026-10-06 |
| [`molnl_loss_curves_tsv.py`](molnl_loss_curves_tsv.py)<br>[`molnl_downstream_tsv.py`](molnl_downstream_tsv.py)<br>[`molnl_model_sizes.py`](molnl_model_sizes.py)<br>[`workflows/molnl-order1112-tables.sbatch`](../workflows/molnl-order1112-tables.sbatch) | 2026-11-12 の表。採用 run の曲線と下流の結果、およびパラメータ数 | 2026-10-19 |
| [`molnl_summary_tsv.py`](molnl_summary_tsv.py) | 1 run 1 行の提出用の表 | 2026-10-19 |
| [`molnl_run_inventory.py`](molnl_run_inventory.py) | 各 run の内容と、再開できるかの一覧 | 2026-10-06 |
| [`molnl_rerun_comparison.py`](molnl_rerun_comparison.py) | run の反復による差が seed による差より大きいかの確認 | 2026-10-19 |
| [`molnl_check_quoted_numbers.py`](molnl_check_quoted_numbers.py) | 引用された数値を元の run と照合 | 2026-09-30 |
| [`molnl_bert_adopted_checkpoint.py`](molnl_bert_adopted_checkpoint.py)<br>[`workflows/molnl-adopted-checkpoint.sbatch`](../workflows/molnl-adopted-checkpoint.sbatch) | 採点した checkpoint が最良のものか、最終のものかの確認 | 2026-11-10 |
| [`molnl_gpt2_checkpoint_state.py`](molnl_gpt2_checkpoint_state.py)<br>[`workflows/molnl-gpt2-ckpt-state.sbatch`](../workflows/molnl-gpt2-ckpt-state.sbatch) | GPT-2 の checkpoint から停止判定の計数を読み取り | 2026-11-17 |
| [`molnl_unigram_floor.py`](molnl_unigram_floor.py) | 入力を何も見ない予測の loss | 2026-09-25 |
| [`molnl_floor_provenance.py`](molnl_floor_provenance.py)<br>[`workflows/molnl-floor-provenance.sbatch`](../workflows/molnl-floor-provenance.sbatch) | 引用している床の値それぞれの中身と、対応する指標 | 2026-11-26 |
| [`workflows/molnl-floor-swap-check.sbatch`](../workflows/molnl-floor-swap-check.sbatch) | 床を train の値から valid の値に替えたとき、Grid の判定がどう変わるか（`bert_grid_summary.py` を使用） | 2026-11-10 |
| [`workflows/molnl-rescore-perplexity.sbatch`](../workflows/molnl-rescore-perplexity.sbatch) | 採用した GPT-2 checkpoint の、分割全体での perplexity（`eval_gpt2_perplexity.py` を使用） | 2026-09-07 |
| [`molnl_compare_builds.py`](molnl_compare_builds.py) | コーパスのビルド 2 つの中身が同じかの確認 | 2026-09-25 |
| [`molnl_corpus_record_types.py`](molnl_corpus_record_types.py) | コーパスをレコードの型ごとに計数 | 2026-10-23 |
| [`molnl_split_inventory.py`](molnl_split_inventory.py)<br>[`workflows/molnl-split-inventory.sbatch`](../workflows/molnl-split-inventory.sbatch) | 各分割の中身と、それを読んだ run | 2026-11-04 |
| [`molnl_train_valid_overlap.py`](molnl_train_valid_overlap.py) | 評価用の分割のうち train にも現れる割合 | 2026-09-25 |

<a id="molnlret"></a>

## molnl: 検索評価

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`molnl_retrieval_eval.py`](molnl_retrieval_eval.py)<br>[`workflows/molnl-retrieval.sbatch`](../workflows/molnl-retrieval.sbatch) | 1 モデルについて、分子と説明文の間の双方向の検索 | 2026-10-14 |
| [`molnl_retrieval_format_figure.py`](molnl_retrieval_format_figure.py) | 入力の形が検索の値に与える影響の図 | 2026-10-27 |
| [`molnl_scoring_provenance.py`](molnl_scoring_provenance.py)<br>[`workflows/molnl-scoring-provenance.sbatch`](../workflows/molnl-scoring-provenance.sbatch) | 採点に使ったトークナイザ・checkpoint・対の出所 | 2026-11-09 |
| [`molnl_smolinstruct_test_pairs.py`](molnl_smolinstruct_test_pairs.py)<br>[`workflows/molnl-test-pairs.sbatch`](../workflows/molnl-test-pairs.sbatch) | SMolInstruct の test 分割の分子・説明文の対を固定 | 2026-11-05 |
| [`molnl_smoltest_summary_tsv.py`](molnl_smoltest_summary_tsv.py)<br>[`workflows/molnl-smoltest-summary.sbatch`](../workflows/molnl-smoltest-summary.sbatch) | test 分割での 14 測定の一覧 | 2026-11-09 |
| [`molnl_smoltest_train_overlap_split.py`](molnl_smoltest_train_overlap_split.py)<br>[`workflows/molnl-smoltest-train-overlap.sbatch`](../workflows/molnl-smoltest-train-overlap.sbatch) | 上の 14 測定を、分子が train にあるかどうかで分割 | 2026-11-10 |
| [`molnl_trainsplit_difference.py`](molnl_trainsplit_difference.py)<br>[`workflows/molnl-trainsplit-difference.sbatch`](../workflows/molnl-trainsplit-difference.sbatch) | 上の 2 群の差の大きさ | 2026-11-10 |
| [`molnl_downstream_contamination.py`](molnl_downstream_contamination.py) | test の分子が事前学習コーパスに入っているかの確認 | 2026-10-14 |
| [`molnl_downstream_pair_overlap.py`](molnl_downstream_pair_overlap.py)<br>[`workflows/molnl-pair-overlap.sbatch`](../workflows/molnl-pair-overlap.sbatch) | test の対そのものが入っているかの確認 | 2026-10-14 |
| [`molnl_retrieval_overlap_split.py`](molnl_retrieval_overlap_split.py) | 測定済みの結果を、コーパスに対があるかどうかで分割 | 2026-10-28 |
| [`molnl_mol_instructions_inventory.py`](molnl_mol_instructions_inventory.py)<br>[`workflows/molnl-mi-inventory.sbatch`](../workflows/molnl-mi-inventory.sbatch) | Mol-Instructions での測定が残したファイルの計数。`DELETE=1` を付けると一覧の分を削除 | 2026-11-10 |
| [`molnl_chebi20_build.py`](molnl_chebi20_build.py)<br>[`molnl_chebi20_overlap.py`](molnl_chebi20_overlap.py)<br>[`workflows/molnl-chebi20-prep.sbatch`](../workflows/molnl-chebi20-prep.sbatch) | ChEBI-20: 33,010 対の表を作り、コーパスとの重なりを測定 | 2026-11-26 |
| [`molnl_chebi20_arms.py`](molnl_chebi20_arms.py) | ChEBI-20: 出発点となる 8 つの checkpoint の一覧 | 2026-11-26 |
| [`molnl_chebi20_retrieval.py`](molnl_chebi20_retrieval.py)<br>[`workflows/molnl-chebi20-retrieval.sbatch`](../workflows/molnl-chebi20-retrieval.sbatch) | ChEBI-20: checkpoint 1 つを説明文→分子の検索用にファインチューニングして採点 | 2026-11-26 |
| [`workflows/molnl-chebi20-submit.sh`](../workflows/molnl-chebi20-submit.sh) | ChEBI-20: 8 本と集計ジョブを投入 | 2026-11-26 |
| [`molnl_chebi20_report.py`](molnl_chebi20_report.py) | ChEBI-20: 結果を表に集約 | 2026-11-26 |
| [`molnl_chebi20_split_metrics.py`](molnl_chebi20_split_metrics.py) | ChEBI-20: 事前学習データとの重なりで分けた指標 | 2026-11-26 |

<a id="protein"></a>

## protein_sequence

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/protein-gpt2-grid.sbatch`](../workflows/protein-gpt2-grid.sbatch) | バッチサイズ Grid の GPT-2 用。1 arm の 1 区間を実行。BERT は `bert-grid.sbatch` を使用 | 2026-11-23 |
| [`protein_batch_sweep_arms.py`](protein_batch_sweep_arms.py) | バッチサイズ Grid: 59 arm を導出し、指示書の表と照合 | 2026-11-20 |
| [`protein_batch_sweep_14arms.py`](protein_batch_sweep_14arms.py) | バッチサイズ Grid: 2026-12-08 に追加された学習率 1.4 倍の arm を導出 | 2026-12-08 |
| [`protein_batch_sweep_nextarms.py`](protein_batch_sweep_nextarms.py) | バッチサイズ Grid: 指定した cell の次の学習率の段を導出 | 2026-12-10 |
| [`protein_batch_sweep_configs.py`](protein_batch_sweep_configs.py) | バッチサイズ Grid: config の作成と照合 | 2026-11-20 |
| `workflows/protein-{bert,gpt2}-microbatch-trial.sbatch` (2 ファイル) | バッチサイズ Grid: 1 GPU のバッチを決めるための所要時間の測定 | 2026-11-20 |
| [`workflows/protein-bert-config-smoke.sbatch`](../workflows/protein-bert-config-smoke.sbatch) | バッチサイズ Grid: 生成した config 1 つを投入前に数 step だけ実行 | 2026-11-23 |
| [`workflows/submit-protein-batch-sweep.sh`](../workflows/submit-protein-batch-sweep.sh) | バッチサイズ Grid: 一覧から arm を投入 | 2026-11-23 |
| [`protein_batch_sweep_manifests.py`](protein_batch_sweep_manifests.py) | バッチサイズ Grid: 各 manifest を計画と照合 | 2026-12-07 |
| [`protein_batch_sweep_curves.py`](protein_batch_sweep_curves.py) | バッチサイズ Grid: 曲線と arm ごとの集計 | 2026-12-04 |
| [`protein_batch_sweep_spread.py`](protein_batch_sweep_spread.py) | バッチサイズ Grid: サイズごとの、到達 loss とバッチの関係 | 2026-12-07 |
| [`verify_protein_bert_grid.py`](verify_protein_bert_grid.py) | BERT の基本 config と学習率の Grid の config が実際に何を指すかの確認 | 2026-09-17 |
| [`protein_bert_grid_curves.py`](protein_bert_grid_curves.py) | BERT の 3×3 の学習率の Grid の曲線 | 2026-10-30 |
| [`protein_bert_seed42_curves.py`](protein_bert_seed42_curves.py) | seed 42 の BERT の曲線と arm 一覧（2026-11-20 の指示） | 2026-11-20 |
| [`protein_gpt2_retrain_curves.py`](protein_gpt2_retrain_curves.py) | 再学習した GPT-2 21 本の集計と曲線 | 2026-10-30 |
| [`protein_loss_curves_tsv.py`](protein_loss_curves_tsv.py) | BERT・GPT-2 の全評価点を 1 つの表に集約 | 2026-10-06 |
| [`protein_proteingym_tables.py`](protein_proteingym_tables.py)<br>[`protein_loss_curves_trainval.py`](protein_loss_curves_trainval.py)<br>[`workflows/protein-proteingym-rebuild.sbatch`](../workflows/protein-proteingym-rebuild.sbatch) | ProteinGym の表と、最良の学習率のモデルの train・valid 曲線を作り直し | 2026-10-22 |
| [`protein_gpt2_coresidence_diag.py`](protein_gpt2_coresidence_diag.py) | GPT-2 が同じブロックの別のタンパク質を文脈として使うかの診断 | 2026-10-30 |
| [`audit_protein_corpus_provenance.py`](audit_protein_corpus_provenance.py)<br>[`workflows/protein-corpus-provenance-audit.sbatch`](../workflows/protein-corpus-provenance-audit.sbatch) | UniRef50 の配列数を段階ごとに計数 | 2026-10-27 |
| [`workflows/protein-uniref-integrity-check.sbatch`](../workflows/protein-uniref-integrity-check.sbatch) | 取得した UniRef50 のファイルが途中で切れていないかの確認 | 2026-10-27 |

<a id="pgym"></a>

## protein: ProteinGym 評価

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/eval-proteingym.sh`](../workflows/eval-proteingym.sh) | 1 アッセイのゼロショット評価 | 2026-04-30 |
| [`workflows/eval-proteingym-sweep.sh`](../workflows/eval-proteingym-sweep.sh)<br>[`workflows/eval-gpu-proteingym-sweep.sbatch`](../workflows/eval-gpu-proteingym-sweep.sbatch) | 全アッセイでの評価と、その GPU ジョブ | 2026-05-15 |
| [`check_proteingym_sweep_complete.py`](check_proteingym_sweep_complete.py) | 全アッセイが採点されたかの確認 | 2026-11-09 |
| [`workflows/submit-protein-proteingym-rescore.sh`](../workflows/submit-protein-proteingym-rescore.sh) | seed 42 のモデルの採点し直しを投入（アッセイごとに 200 変異） | 2026-11-02 |
| [`workflows/submit-protein-proteingym-rescore-bert-smed.sh`](../workflows/submit-protein-proteingym-rescore-bert-smed.sh) | 同上、BERT small と medium の採用 checkpoint | 2026-11-10 |
| `workflows/submit-protein-proteingym-official-{fullassay,indels}.sh` (2 ファイル) | 公式集計用に全変異の採点を投入。置換 217 アッセイと挿入欠失 66 アッセイ | 2026-11-18 |
| [`workflows/data/proteingym-official-setup.sh`](../workflows/data/proteingym-official-setup.sh) | 公式の ProteinGym ベンチマークを導入 | 2026-11-18 |
| [`proteingym_inventory.py`](proteingym_inventory.py) | 対象アッセイの一覧と整合性の確認 | 2026-11-18 |
| [`proteingym_emit_official.py`](proteingym_emit_official.py)<br>[`proteingym_prepare_config.py`](proteingym_prepare_config.py)<br>[`workflows/run-proteingym-official-aggregate.sbatch`](../workflows/run-proteingym-official-aggregate.sbatch) | 採点結果を公式の形式に変換し、モデルを登録して公式の集計を実行 | 2026-11-18 |
| [`workflows/eval-proteingym-official-aggregate.sh`](../workflows/eval-proteingym-official-aggregate.sh) | 公式の集計の段のみを実行 | 2026-11-18 |

<a id="rna"></a>

## rna

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/rna-gpt2-grid.sbatch`](../workflows/rna-gpt2-grid.sbatch) | **現行の GPT-2 用。** 1 arm の 1 区間を実行し、値はすべて config から取得。BERT は `bert-grid.sbatch` を使用 | 2026-09-18 |
| `workflows/rna-{gpt2,bert}.sbatch` (2 ファイル) | 以前の、サイズを指定する学習用。短い試走にも対応 | 2026-08-07 |
| [`rna_check_gpt2_grid.py`](rna_check_gpt2_grid.py)<br>[`workflows/rna-check-gpt2-grid.sbatch`](../workflows/rna-check-gpt2-grid.sbatch) | GPT-2 Grid の config を実行し、投入前に 7 項目を確認 | 2026-09-18 |
| [`workflows/submit-rna-gpt2-grid.sh`](../workflows/submit-rna-gpt2-grid.sh) | GPT-2 の学習率の Grid 全体を投入（3 エポック） | 2026-09-18 |
| [`workflows/submit-rna-gpt2-9epoch.sh`](../workflows/submit-rna-gpt2-9epoch.sh) | 9 エポックの GPT-2 17 本を投入 | 2026-10-16 |
| [`workflows/submit-rna-gpt2-9epoch-continue.sh`](../workflows/submit-rna-gpt2-9epoch-continue.sh) | 途中まで進んだ 9 エポックの run の継続分を投入 | 2026-10-22 |
| [`workflows/submit-rna-gpt2-lr1p2e3.sh`](../workflows/submit-rna-gpt2-lr1p2e3.sh) | 学習率 1.2e-3 の GPT-2 4 本を投入 | 2026-09-25 |
| [`workflows/submit-rna-gpt2-seedvar.sh`](../workflows/submit-rna-gpt2-seedvar.sh) | seed のばらつきを測る GPT-2 の run を投入 | 2026-10-02 |
| [`workflows/submit-rna-bert-grid-fill.sh`](../workflows/submit-rna-bert-grid-fill.sh) | BERT Grid の空きを埋める 9 本を投入 | 2026-09-25 |
| [`workflows/submit-rna-bert-xl.sh`](../workflows/submit-rna-bert-xl.sh) | BERT xl の 3 本を投入 | 2026-09-30 |
| [`workflows/submit-rna-bert-xl-lower.sh`](../workflows/submit-rna-bert-xl-lower.sh) | より低い学習率の BERT xl 3 本を投入し、5e-5 の run を再開 | 2026-10-16 |
| [`workflows/submit-rna-bert-continue.sh`](../workflows/submit-rna-bert-continue.sh) | 外からの取り消しで止まった BERT run の継続分を投入 | 2026-10-22 |
| [`prepare_rna_extension.py`](prepare_rna_extension.py)<br>[`workflows/rna-extend-prepare.sbatch`](../workflows/rna-extend-prepare.sbatch) | 2026-11-18 の延長: 再開位置を run ごとの出力先に複製 | 2026-11-18 |
| [`workflows/submit-rna-extend-1118.sh`](../workflows/submit-rna-extend-1118.sh) | 2026-11-18 の延長: 120,960→241,920 step の 8 本を投入 | 2026-11-18 |
| [`rna_extension_progress.py`](rna_extension_progress.py)<br>[`workflows/rna-extension-progress.sbatch`](../workflows/rna-extension-progress.sbatch) | 2026-11-18 の延長: 各 run の進み具合 | 2026-11-19 |
| [`rna_batch_sweep_premises.py`](rna_batch_sweep_premises.py)<br>[`workflows/rna-batch-sweep-premises.sbatch`](../workflows/rna-batch-sweep-premises.sbatch) | バッチサイズ Grid: 指示書の前提を実測で確認 | 2026-11-20 |
| [`rna_batch_sweep_arms.py`](rna_batch_sweep_arms.py)<br>[`workflows/rna-batch-sweep-arms.sbatch`](../workflows/rna-batch-sweep-arms.sbatch) | バッチサイズ Grid: arm を導出し、指示書の表と照合 | 2026-11-20 |
| [`workflows/submit-rna-microbatch-probe.sh`](../workflows/submit-rna-microbatch-probe.sh) | バッチサイズ Grid: 1 GPU のブロック数ごとの所要時間の測定を、両枠組みについて投入 | 2026-11-20 |
| [`workflows/submit-rna-gpt2-remeasure.sh`](../workflows/submit-rna-gpt2-remeasure.sh) | バッチサイズ Grid: GPT-2 の測定を順序を混ぜて反復 | 2026-11-23 |
| [`rna_microbatch_probe_table.py`](rna_microbatch_probe_table.py)<br>[`workflows/rna-microbatch-probe-table.sbatch`](../workflows/rna-microbatch-probe-table.sbatch) | バッチサイズ Grid: 上の log から 1 GPU のブロック数を決定 | 2026-11-20 |
| [`rna_batch_sweep_configs.py`](rna_batch_sweep_configs.py)<br>[`workflows/rna-batch-sweep-generate.sbatch`](../workflows/rna-batch-sweep-generate.sbatch) | バッチサイズ Grid: config の作成と照合、投入計画の表示 | 2026-11-20 |
| [`workflows/submit-rna-batch-sweep.sh`](../workflows/submit-rna-batch-sweep.sh) | バッチサイズ Grid: 68 arm を連鎖ジョブで投入 | 2026-11-20 |
| [`workflows/rna-bsweep-daily-check.sbatch`](../workflows/rna-bsweep-daily-check.sbatch) | rna の無人の日次チェック。報告のみ | 2026-11-23 |
| [`rna_batch_sweep_cells.py`](rna_batch_sweep_cells.py)<br>[`workflows/rna-batch-sweep-cells.sbatch`](../workflows/rna-batch-sweep-cells.sbatch) | バッチサイズ Grid: BERT の cell ごと・arm ごとの表 | 2026-12-14 |
| [`rna_gpt2_grid_consumption.py`](rna_gpt2_grid_consumption.py) | バッチサイズ Grid: GPT-2 の各 arm を予算のどこまで読めるか | 2026-12-14 |
| [`workflows/rna-gpt2-retention-check.sbatch`](../workflows/rna-gpt2-retention-check.sbatch) | 定期保存を有効にした GPT-2 xl の arm が残す checkpoint の記録 | 2026-12-09 |
| [`workflows/rna-bert-batch-shape.sbatch`](../workflows/rna-bert-batch-shape.sbatch) | BERT の 1 サイズで、あるバッチの形が載るかと速度 | 2026-09-30 |
| [`workflows/rna-gpt2-shape-probe.sbatch`](../workflows/rna-gpt2-shape-probe.sbatch) | GPT-2 の 1 サイズで、指定のマイクロバッチが載るか | 2026-09-18 |
| [`workflows/rna-gpt2-tput-arm.sbatch`](../workflows/rna-gpt2-tput-arm.sbatch) | GPT-2 の 1 サイズ・1 マイクロバッチでの 1 step の所要時間 | 2026-11-20 |
| [`verify_rna_bert_io.py`](verify_rna_bert_io.py)<br>[`workflows/verify-rna-bert-io.sbatch`](../workflows/verify-rna-bert-io.sbatch) | BERT の run が読むデータと、GPT-2 の memmap を流用できるかの確認 | 2026-09-16 |
| [`rna_revalidate_gpt2.py`](rna_revalidate_gpt2.py)<br>[`workflows/rna-revalidate-gpt2.sbatch`](../workflows/rna-revalidate-gpt2.sbatch) | 完走した GPT-2 の checkpoint を固定した検証集合で測り直し | 2026-09-25 |
| [`workflows/submit-rna-gpt2-reval.sh`](../workflows/submit-rna-gpt2-reval.sh) | 上の測り直しを投入 | 2026-10-19 |
| [`rna_loss_curves.py`](rna_loss_curves.py)<br>[`workflows/rna-loss-curves.sbatch`](../workflows/rna-loss-curves.sbatch) | GPT-2 Grid の loss 曲線と、そのもとの表 | 2026-09-24 |
| [`rna_bert_loss_curves.py`](rna_bert_loss_curves.py)<br>[`workflows/rna-bert-loss-curves.sbatch`](../workflows/rna-bert-loss-curves.sbatch) | BERT Grid の loss 曲線と、そのもとの表 | 2026-09-24 |
| [`rna_curve_table.py`](rna_curve_table.py)<br>[`workflows/rna-curve-table.sbatch`](../workflows/rna-curve-table.sbatch) | 全 loss 曲線を 1 評価点 1 行の表に集約 | 2026-10-23 |
| [`rna_curve_stats.py`](rna_curve_stats.py)<br>[`workflows/rna-curve-stats.sbatch`](../workflows/rna-curve-stats.sbatch) | 上の表から最小点と末尾の傾きを計算 | 2026-09-24 |
| [`rna_curve_compare.py`](rna_curve_compare.py)<br>[`workflows/rna-curve-compare.sbatch`](../workflows/rna-curve-compare.sbatch) | 上の表から、同じ step の区間で run を比較 | 2026-09-25 |
| [`rna_small_handoff.py`](rna_small_handoff.py)<br>[`workflows/rna-small-handoff.sbatch`](../workflows/rna-small-handoff.sbatch) | small 2 モデルの重みだけの受け渡し一式を作成（2026-12-10 の指示） | 2026-12-10 |
| [`rna_block_composition.py`](rna_block_composition.py)<br>[`workflows/rna-block-composition.sbatch`](../workflows/rna-block-composition.sbatch) | 1 ブロックあたりの細胞数と、pad が占める割合 | 2026-09-14 |

<a id="rnaeval"></a>

## rna: 細胞種の評価

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/rna-celltype-probe.sbatch`](../workflows/rna-celltype-probe.sbatch) | **主となる評価。** 凍結した埋め込みによる細胞種の線形分類（Tabula Sapiens の評価器） | 2026-09-14 |
| [`rna_make_untrained_ckpt.py`](rna_make_untrained_ckpt.py)<br>[`workflows/rna-celltype-floor.sbatch`](../workflows/rna-celltype-floor.sbatch) | 学習していないモデルで同じプローブを行い、床を測定 | 2026-09-25 |
| [`rna_hvg_control.py`](rna_hvg_control.py)<br>[`workflows/rna-hvg-control.sbatch`](../workflows/rna-hvg-control.sbatch) | モデルを使わない対照。変動の大きい遺伝子の主成分による分類 | 2026-09-25 |
| [`rna_downstream_table.py`](rna_downstream_table.py) | プローブの結果を 1 つの表に集約 | 2026-10-23 |
| [`rna_celltype_cell_accounting.py`](rna_celltype_cell_accounting.py)<br>[`workflows/rna-celltype-cell-accounting.sbatch`](../workflows/rna-celltype-cell-accounting.sbatch) | 分割の各側の細胞数と、除外された細胞数 | 2026-11-13 |
| [`workflows/rna-ck-sensitivity-prepare.sbatch`](../workflows/rna-ck-sensitivity-prepare.sbatch)<br>[`workflows/submit-rna-ck-sensitivity.sh`](../workflows/submit-rna-ck-sensitivity.sh) | プローブの値が checkpoint の選び方にどれだけ左右されるかの測定。準備と投入 | 2026-10-30 |
| [`rna_eval_env_probe.py`](rna_eval_env_probe.py)<br>[`workflows/rna-eval-env-probe.sbatch`](../workflows/rna-eval-env-probe.sbatch) | 評価用パッケージを学習環境と同居させられるかの調査。導入はしない | 2026-09-12 |
| [`workflows/rna-eval-env.sbatch`](../workflows/rna-eval-env.sbatch) | 評価用の別環境を構築 | 2026-09-12 |
| [`rna_scib_smoke.py`](rna_scib_smoke.py)<br>[`workflows/rna-scib-smoke.sbatch`](../workflows/rna-scib-smoke.sbatch) | scib-metrics が実データで動くかの確認 | 2026-09-14 |
| [`rna_eval_split_candidates.py`](rna_eval_split_candidates.py)<br>[`workflows/rna-eval-split-candidates.sbatch`](../workflows/rna-eval-split-candidates.sbatch) | 細胞数・測定様式・組織区分の比が揃う、ドナー単位の分割を探索 | 2026-09-12 |
| [`rna_truncation_and_size.py`](rna_truncation_and_size.py)<br>[`workflows/rna-truncation-and-size.sbatch`](../workflows/rna-truncation-and-size.sbatch) | 切り出し長ごとに失われる遺伝子と、必要な容量 | 2026-09-12 |
| [`rna_build_eval_anndata.py`](rna_build_eval_anndata.py)<br>[`workflows/rna-build-eval-anndata.sbatch`](../workflows/rna-build-eval-anndata.sbatch) | 評価用の AnnData と JSONL を作成。投入前に先頭の前提を読むこと | 2026-09-12 |
| [`workflows/rna-testis-jsonl.sbatch`](../workflows/rna-testis-jsonl.sbatch) | testis の評価用 JSONL を学習時と同じ遺伝子の順序で作り直し | 2026-09-14 |
| [`rna_rank_basis_check.py`](rna_rank_basis_check.py)<br>[`workflows/rna-rank-basis-check.sbatch`](../workflows/rna-rank-basis-check.sbatch) | 評価側の遺伝子の順序が学習時と同じかの確認 | 2026-09-12 |
| [`rna_expression_match_prep.py`](rna_expression_match_prep.py)<br>[`workflows/rna-expression-match-prep.sbatch`](../workflows/rna-expression-match-prep.sbatch) | コーパスとの重複 1: 照合の前提と陽性対照の確認 | 2026-09-12 |
| [`rna_corpus_coverage.py`](rna_corpus_coverage.py)<br>[`workflows/rna-corpus-coverage.sbatch`](../workflows/rna-corpus-coverage.sbatch) | コーパスとの重複 2: 手元のファイルが学習に使った細胞をどれだけ含むか | 2026-09-12 |
| [`rna_fetch_missing_signatures.py`](rna_fetch_missing_signatures.py)<br>[`workflows/rna-fetch-missing.sbatch`](../workflows/rna-fetch-missing.sbatch) | コーパスとの重複 3: 足りない細胞を census から取得 | 2026-09-12 |
| [`rna_expression_match.py`](rna_expression_match.py)<br>[`workflows/rna-corpus-match.sbatch`](../workflows/rna-corpus-match.sbatch) | コーパスとの重複 4: 評価の細胞と学習の細胞を発現の中身で照合 | 2026-09-12 |
| [`rna_near_duplicate.py`](rna_near_duplicate.py)<br>[`workflows/rna-near-duplicate.sbatch`](../workflows/rna-near-duplicate.sbatch) | コーパスとの重複 5: 検出遺伝子の集合で近い重複を探索 | 2026-09-12 |
| [`rna_identifier_match_deprecated.py`](rna_identifier_match_deprecated.py)<br>[`rna_identifier_match_verify_deprecated.py`](rna_identifier_match_verify_deprecated.py)<br>[`workflows/rna-identifier-match-deprecated.sbatch`](../workflows/rna-identifier-match-deprecated.sbatch)<br>[`workflows/rna-identifier-match-verify-deprecated.sbatch`](../workflows/rna-identifier-match-verify-deprecated.sbatch) | **使用禁止。** 細胞の名前による照合で、重複を検出できない。記録の再現用に残したもの | 2026-09-12 |

<a id="config"></a>

## config・seed・データの検査

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`pretrain_config_index.py`](pretrain_config_index.py)<br>[`workflows/pretrain-config-index.sbatch`](../workflows/pretrain-config-index.sbatch) | 事前学習 config の索引（どれをいつ投入したか）を作成 | 2026-12-03 |
| [`list_config_keys.py`](list_config_keys.py) | config で指定できるキーの一覧（`README_config_keys.md` のもと） | 2026-12-03 |
| [`hparam_inventory.py`](hparam_inventory.py)<br>[`workflows/hparam-inventory.sbatch`](../workflows/hparam-inventory.sbatch) | config の学習条件を表に集約 | 2026-09-28 |
| [`check_seed_declarations.py`](check_seed_declarations.py)<br>[`workflows/check-seed-declarations.sbatch`](../workflows/check-seed-declarations.sbatch) | config ごとの seed の一覧。規則から外れるものがあれば失敗 | 2026-09-30 |
| [`bert_seed_inventory.py`](bert_seed_inventory.py)<br>[`workflows/bert-seed-inventory.sbatch`](../workflows/bert-seed-inventory.sbatch) | BERT の run ごとに、config の seed と実行時に記録された seed を並べて表示 | 2026-11-10 |
| [`gpt2_seed_inventory.py`](gpt2_seed_inventory.py)<br>[`workflows/gpt2-seed-inventory.sbatch`](../workflows/gpt2-seed-inventory.sbatch) | 同上、GPT-2 | 2026-11-11 |
| [`seed_inventory_runs.py`](seed_inventory_runs.py)<br>[`workflows/seed-inventory-runs.sbatch`](../workflows/seed-inventory-runs.sbatch) | 最近の全 run が実際に使った seed（枠組みを問わない） | 2026-09-30 |
| [`check_global_batch_declarations.py`](check_global_batch_declarations.py)<br>[`workflows/check-global-batch.sbatch`](../workflows/check-global-batch.sbatch) | config が宣言するグローバルバッチが、掛け合わせた値と一致するかの検査 | 2026-09-29 |
| [`check_grid_configs.py`](check_grid_configs.py) | Grid の config どうしが、意図した箇所だけで違うかの検査 | 2026-09-25 |
| [`audit_eval_save_intervals.py`](audit_eval_save_intervals.py) | config ごとの評価間隔と保存間隔 | 2026-09-15 |
| [`verify_bert_speed_keys.py`](verify_bert_speed_keys.py)<br>[`workflows/verify-bert-speed-keys.sbatch`](../workflows/verify-bert-speed-keys.sbatch) | BERT の config ごとの実行設定の実効値 | 2026-09-16 |
| [`verify_tput_arm_configs.py`](verify_tput_arm_configs.py)<br>[`workflows/verify-tput-arm-configs.sbatch`](../workflows/verify-tput-arm-configs.sbatch) | 速度測定用の config が、4 つの実行フラグだけで違うかの検査 | 2026-09-16 |
| [`audit_data_parameters.py`](audit_data_parameters.py)<br>[`workflows/audit-data-parameters.sbatch`](../workflows/audit-data-parameters.sbatch) | 分割・行の長さ・総トークン数をデータから実測 | 2026-10-16 |
| [`audit_corpus_item_counts.py`](audit_corpus_item_counts.py)<br>[`workflows/audit-corpus-item-counts.sbatch`](../workflows/audit-corpus-item-counts.sbatch) | 学習の窓数ではなく、細胞やレコードの件数を計数 | 2026-10-27 |
| [`workflows/readme-dataset-stats.sbatch`](../workflows/readme-dataset-stats.sbatch) | リポジトリ直下の README にあるデータ統計を再現 | 2026-11-09 |
| [`verify_training_ready.py`](verify_training_ready.py) | 学習データが正しく読み書きできるかの検査 | 2026-07-16 |
| [`fingerprint_datasets.py`](fingerprint_datasets.py)<br>[`workflows/fingerprint-datasets.sbatch`](../workflows/fingerprint-datasets.sbatch) | 学習データの指紋を記録し、後の変化を検出できるようにする | 2026-10-30 |
| [`preserve_learning_source.py`](preserve_learning_source.py)<br>[`workflows/preserve-learning-source.sbatch`](../workflows/preserve-learning-source.sbatch) | `learning_source*` 以下の全ファイルの MD5 | 2026-10-30 |
| [`scan_packing_boundary.py`](scan_packing_boundary.py)<br>[`workflows/scan-packing-boundary.sbatch`](../workflows/scan-packing-boundary.sbatch) | 詰めたコーパスの文書の境目に何が入っているかと、マスクがそれを使うかの確認 | 2026-09-15 |
| [`tokenization_samples.py`](tokenization_samples.py)<br>[`workflows/tokenization-samples.sbatch`](../workflows/tokenization-samples.sbatch) | 全モダリティのトークン化の実例を出力 | 2026-12-08 |
| [`check_mlm_special_tokens.py`](check_mlm_special_tokens.py)<br>[`workflows/mlm-special-tokens-check.sbatch`](../workflows/mlm-special-tokens-check.sbatch) | BERT の config ごとの特殊トークンの ID | 2026-08-31 |
| [`check_mlm_mask_worker_parity.py`](check_mlm_mask_worker_parity.py)<br>[`workflows/check-mlm-mask-worker-parity.sbatch`](../workflows/check-mlm-mask-worker-parity.sbatch) | データローダの worker 数でマスク位置が変わるかの確認 | 2026-09-16 |
| [`mlm_pad_exclusion_check.py`](mlm_pad_exclusion_check.py)<br>[`workflows/mlm-pad-exclusion-check.sbatch`](../workflows/mlm-pad-exclusion-check.sbatch) | pad がマスクと loss から除外されているかの確認 | 2026-09-12 |
| [`check_tokenizer_save_race.py`](check_tokenizer_save_race.py)<br>[`workflows/check-tokenizer-save-race.sbatch`](../workflows/check-tokenizer-save-race.sbatch) | 複数の run が同じトークナイザを同時に保存するときの競合の再現 | 2026-09-17 |
| [`check_bert_grid_segments.sh`](check_bert_grid_segments.sh) | `bert-grid.sbatch` の再開ガードを偽の checkpoint で試験 | 2026-09-17 |
| [`verify_gpt2_pad_loss_mask.py`](verify_gpt2_pad_loss_mask.py) † | GPT-2 の loss が pad を無視しているかの確認 | 2026-07-16 |
| [`verify_weight_decay_2d_only.py`](verify_weight_decay_2d_only.py) † | weight decay が 2 次元の重みだけに効いているかの確認 | 2026-07-16 |
| [`probe_bert_read_path.py`](probe_bert_read_path.py)<br>[`workflows/probe-bert-read-path.sbatch`](../workflows/probe-bert-read-path.sbatch) | BERT のデータ読み出しを Arrow と memmap で計時（GPU 不要） | 2026-09-16 |

<a id="ckpt"></a>

## checkpoint: 採用の確認と採点し直し

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`adopt_best_mlm_checkpoint.py`](adopt_best_mlm_checkpoint.py) | 完走した BERT run から `eval_loss_mask` で採用する checkpoint を選択 | 2026-08-27 |
| [`audit_checkpoint_metric_match.py`](audit_checkpoint_metric_match.py)<br>[`workflows/audit-checkpoint-metric-match.sbatch`](../workflows/audit-checkpoint-metric-match.sbatch) | BERT の run ごとに、記録された最良の checkpoint が指標の選ぶものと一致するかの監査 | 2026-10-28 |
| [`audit_best_checkpoint_exists.py`](audit_best_checkpoint_exists.py) | 最良点の checkpoint が run に残っているかの確認 | 2026-10-16 |
| [`audit_legacy_ckpt.py`](audit_legacy_ckpt.py)<br>[`workflows/audit-legacy-ckpt.sbatch`](../workflows/audit-legacy-ckpt.sbatch) | GPT-2 の `ckpt.pt` が最良の重みか最終の重みかの判定 | 2026-09-15 |
| [`audit_downstream_uses_of_runs.py`](audit_downstream_uses_of_runs.py)<br>[`workflows/audit-downstream-uses.sbatch`](../workflows/audit-downstream-uses.sbatch) | 指定した run を使った下流評価の結果の一覧 | 2026-10-28 |
| [`ladder_checkpoint_crosscheck.py`](ladder_checkpoint_crosscheck.py)<br>[`workflows/ladder-checkpoint-crosscheck.sbatch`](../workflows/ladder-checkpoint-crosscheck.sbatch) | 論文のサイズ系列と checkpoint の選び方による誤差の対比 | 2026-11-02 |
| [`mlm_lookup_baselines.py`](mlm_lookup_baselines.py)<br>[`workflows/mlm-baselines.sbatch`](../workflows/mlm-baselines.sbatch) | モデルを使わない BERT の基準線。データをパスで指定 | 2026-08-22 |
| [`workflows/mlm-baselines-by-config.sbatch`](../workflows/mlm-baselines-by-config.sbatch) | 同じ基準線。データ・トークナイザ・マスク率を config から取得 | 2026-11-02 |
| [`eval_mlm_checkpoint.py`](eval_mlm_checkpoint.py)<br>[`workflows/mlm-plateau-scan.sbatch`](../workflows/mlm-plateau-scan.sbatch) | 保存済みの BERT の checkpoint を採点。ジョブは run の checkpoint を順に採点し、平坦になる位置を探索 | 2026-08-21 |
| [`eval_mlm_checkpoint_protein.py`](eval_mlm_checkpoint_protein.py) | 同じ採点の protein トークナイザ版 | 2026-10-30 |
| [`eval_bert_mlm_accuracy.py`](eval_bert_mlm_accuracy.py) | BERT の checkpoint 1 つのマスク予測の正解率 | 2026-07-30 |
| [`eval_gpt2_perplexity.py`](eval_gpt2_perplexity.py)<br>[`workflows/eval-ladder-perplexity-gpt2.sbatch`](../workflows/eval-ladder-perplexity-gpt2.sbatch) | GPT-2 の各サイズの、分割全体での loss と perplexity | 2026-08-17 |
| [`gpt2_hf_maxstep_to_nanogpt.py`](gpt2_hf_maxstep_to_nanogpt.py) | run の最後の HF 形式の checkpoint から `ckpt.pt` を作成 | 2026-09-15 |
| [`workflows/data/convert-hf-gpt2-to-ckpt.py`](../workflows/data/convert-hf-gpt2-to-ckpt.py) | HF 形式の checkpoint を、評価器が読む `ckpt.pt` に変換 | 2026-05-15 |

<a id="report"></a>

## 一覧・図・報告用の表

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`run_inventory_scan.py`](run_inventory_scan.py)<br>[`workflows/run-inventory-scan.sbatch`](../workflows/run-inventory-scan.sbatch) | run の出力先を走査し、1 run 1 行で一覧化 | 2026-10-28 |
| [`downstream_inventory_scan.py`](downstream_inventory_scan.py)<br>[`workflows/downstream-inventory-scan.sbatch`](../workflows/downstream-inventory-scan.sbatch) | 下流評価を、採点した事前学習 run と対応づけて一覧化 | 2026-10-29 |
| [`build_run_inventory_page.py`](build_run_inventory_page.py)<br>[`workflows/run-inventory-page.sbatch`](../workflows/run-inventory-page.sbatch) | 上の走査結果から run 一覧の HTML を作成 | 2026-10-28 |
| [`run_report_pages.py`](run_report_pages.py)<br>[`workflows/run-report-pages.sbatch`](../workflows/run-report-pages.sbatch) | run ごとの 1 ページ。実行時期・コード・データを記載 | 2026-10-29 |
| [`batch_sweep_arm_outputs.py`](batch_sweep_arm_outputs.py)<br>[`workflows/batch-sweep-arm-outputs.sbatch`](../workflows/batch-sweep-arm-outputs.sbatch) | バッチサイズ Grid の各 arm の出力先と採用 checkpoint | 2026-12-10 |
| [`batch2560_arm_outputs.py`](batch2560_arm_outputs.py)<br>[`workflows/batch2560-arm-outputs.sbatch`](../workflows/batch2560-arm-outputs.sbatch) | 同上、特定のグローバルバッチ（既定 2,560）の全 arm。設定値も収録 | 2026-12-11 |
| [`lr_schedule_end_table.py`](lr_schedule_end_table.py)<br>[`workflows/lr-schedule-end-table.sbatch`](../workflows/lr-schedule-end-table.sbatch) | モダリティごとの、学習率の終わり方 | 2026-11-02 |
| [`lr_at_stage_head_tsv.py`](lr_at_stage_head_tsv.py)<br>[`workflows/lr-at-stage-head.sbatch`](../workflows/lr-at-stage-head.sbatch) | 継続した段の先頭で記録された学習率 | 2026-11-09 |
| [`gpu_hours_by_modality.py`](gpu_hours_by_modality.py)<br>[`workflows/gpu-hours-by-modality.sbatch`](../workflows/gpu-hours-by-modality.sbatch) | モダリティごとの累計 GPU 時間（Slurm の記録から） | 2026-12-15 |
| [`plot_gpu_usage_by_day.py`](plot_gpu_usage_by_day.py)<br>[`workflows/gpu-usage-figure.sbatch`](../workflows/gpu-usage-figure.sbatch) | 日別・モダリティ別の GPU 使用時間の図 | 2026-12-13 |
| [`workflows/sample-gpu-utilization.sh`](../workflows/sample-gpu-utilization.sh) | 走行中のジョブの GPU 使用率を、その割り当ての中から採取 | 2026-12-14 |
| [`summarize_gpu_utilization.py`](summarize_gpu_utilization.py)<br>[`workflows/gpu-utilization-summary.sbatch`](../workflows/gpu-utilization-summary.sbatch) | 上の採取結果を GPU ごとに 1 行に集計 | 2026-12-14 |
| [`plot_eval_loss_series.py`](plot_eval_loss_series.py)<br>[`workflows/plot-eval-loss-series.sbatch`](../workflows/plot-eval-loss-series.sbatch) | 任意の run の評価 loss を作図 | 2026-09-24 |
| [`plot_tsv_scaling.py`](plot_tsv_scaling.py)<br>[`workflows/plot-tsv-scaling.sbatch`](../workflows/plot-tsv-scaling.sbatch) | 既存の曲線の表から、loss とサイズの関係を作図 | 2026-09-30 |
| [`report_tsv.py`](report_tsv.py) | 列の規約に沿った報告用 TSV の書き出し（他のスクリプトから読み込み） | 2026-11-19 |
| [`verify_report_tsv.py`](verify_report_tsv.py) | 報告用 TSV が規約を満たすかの検査 | 2026-11-17 |
| [`build_run_conditions_deck.py`](build_run_conditions_deck.py)<br>[`workflows/build-run-conditions-deck.sbatch`](../workflows/build-run-conditions-deck.sbatch) | run の条件一覧を `.pptx` と TSV で作成 | 2026-10-28 |
| [`arch_side_by_side_scan.py`](arch_side_by_side_scan.py)<br>[`workflows/arch-side-by-side-scan.sbatch`](../workflows/arch-side-by-side-scan.sbatch) | 2 つのアーキテクチャを横に並べた表を検出 | 2026-11-02 |
| [`collect_bert_order_facts.py`](collect_bert_order_facts.py) | 2026-09-17 の BERT の指示が報告を求める事項を run から収集 | 2026-09-17 |
| [`collect_hf_published_eval.py`](collect_hf_published_eval.py) | Hugging Face で公開済みのモデルの評価の系列を収集 | 2026-10-30 |
| [`param_history_grid_rows.py`](param_history_grid_rows.py) | パラメータ履歴のページのうち、バッチサイズ×学習率 Grid の行を、ある commit の config を ast で読んで作り直す | 2026-12-18 |
| [`script_catalogue.py`](script_catalogue.py) † | `scripts/script_catalogue.tsv` からこの目録を作成し、載っていないスクリプトが無いかを検査 | 2026-12-15 |

<a id="evald"></a>

## 下流評価: データの取得

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/data/_eval_data_common.sh`](../workflows/data/_eval_data_common.sh) | `eval-data-*.sh` の共通関数 | 2026-05-14 |
| [`workflows/data/eval-data-all.sh`](../workflows/data/eval-data-all.sh) | 下の取得スクリプトを順にすべて実行 | 2026-05-14 |
| `workflows/data/eval-data-{chebi20,chemllmbench,clinvar,cosmic,deeploc,gnomad,gue,moleculenet,moses,omim,proteingym,replogle-perturb-seq,tabula-sapiens,tape}.sh` (14 ファイル) | 名前にあるベンチマークを取得。`omim` は API キーが必要 | 2026-05-14 |
| `workflows/data/eval-data-{chembl-heldout,molecule-nat-lang,rna-benchmark}.sh` (3 ファイル) | 手元にあるファイルを評価データとして登録 | 2026-05-14 |
| [`workflows/data/eval-data-protein-foldability.sh`](../workflows/data/eval-data-protein-foldability.sh) | 参照用の小さな UniRef50 の FASTA を作成 | 2026-05-14 |
| [`workflows/eval-moleculenet-fetch.sh`](../workflows/eval-moleculenet-fetch.sh)<br>[`workflows/eval-moleculenet-fetch.sbatch`](../workflows/eval-moleculenet-fetch.sbatch) | 評価器が読む MoleculeNet の CSV の取得と、その Slurm ジョブ | 2026-08-14 |

<a id="evalr"></a>

## 下流評価: 実行

| スクリプト | 担当 | 追加日 |
|---|---|---|
| `workflows/eval-{chembl-heldout,moleculenet,moses,chemllmbench}.sh` (4 ファイル) | compounds: 名前にあるベンチマークで 1 モデルを評価 | 2026-04-30 |
| `workflows/eval-{clinvar,cosmic,gnomad,gue}.sh` (4 ファイル) | genome: 名前にあるベンチマークで 1 モデルを評価 | 2026-04-30 |
| `workflows/eval-{deeploc,protein-foldability,tape}.sh` (3 ファイル) | protein: 名前にあるベンチマークで 1 モデルを評価 | 2026-04-30 |
| `workflows/eval-{replogle-perturb-seq,rna-benchmark,tabula-sapiens}.sh` (3 ファイル) | rna: 名前にあるベンチマークで 1 モデルを評価 | 2026-04-30 |
| `workflows/eval-{chebi20,molecule-nat-lang}.sh` (2 ファイル) | molnl: 名前にあるベンチマークで 1 モデルを評価 | 2026-04-30 |
| [`workflows/eval-moleculenet-compounds-gpt2.sbatch`](../workflows/eval-moleculenet-compounds-gpt2.sbatch) | compounds GPT-2 の各サイズでの MoleculeNet | 2026-08-17 |
| [`workflows/eval-external-baselines.sh`](../workflows/eval-external-baselines.sh)<br>[`workflows/eval-gpu-external-baselines.sbatch`](../workflows/eval-gpu-external-baselines.sbatch) | 比較用に公開モデル（ChemBERTa-2・ESM-2・DNABERT-2）を評価。およびその GPU ジョブ | 2026-05-15 |
| [`workflows/eval-gapfill.sh`](../workflows/eval-gapfill.sh)<br>[`workflows/eval-gpu-gapfill-full.sbatch`](../workflows/eval-gpu-gapfill-full.sbatch) | checkpoint はあるが結果がない組をすべて実行。およびその GPU ジョブ | 2026-05-15 |
| [`workflows/eval-gapfill-finetune.sh`](../workflows/eval-gapfill-finetune.sh)<br>[`workflows/eval-gpu-gapfill-finetune.sbatch`](../workflows/eval-gpu-gapfill-finetune.sbatch) | 同上、ファインチューニング済みモデル | 2026-05-15 |
| [`workflows/eval-gpu-gapfill.sbatch`](../workflows/eval-gpu-gapfill.sbatch) | CPU でメモリ不足になった組の固定リストを実行 | 2026-05-14 |
| [`workflows/eval-gpu-chebi20-mol-instructions-retry.sbatch`](../workflows/eval-gpu-chebi20-mol-instructions-retry.sbatch) | 失敗した ChEBI-20 の評価 3 件の再実行 | 2026-05-15 |
| [`workflows/eval-matrix-bench.sh`](../workflows/eval-matrix-bench.sh) | 文書のダッシュボードを埋めるための、代表的な組の小規模な評価 | 2026-05-14 |
| [`workflows/eval-report-weekly.sh`](../workflows/eval-report-weekly.sh) | すべての `metrics.json` を日付つきの一覧に集約 | 2026-04-30 |
| [`workflows/eval-_smoke.sh`](../workflows/eval-_smoke.sh) | 評価の枠組みの動作確認 | 2026-04-30 |
| [`workflows/run_rna_benchmark_evaluation.sh`](../workflows/run_rna_benchmark_evaluation.sh) | 以前の、単独で動く rna のベンチマーク評価 | 2026-02-12 |
| [`workflows/batch_test_gpt2.sh`](../workflows/batch_test_gpt2.sh) | ディレクトリ内の GPT-2 の checkpoint を一括で試験 | 2026-01-23 |
| [`workflows/gpt2_test_checkpoint.sh`](../workflows/gpt2_test_checkpoint.sh) | GPT-2 の checkpoint 1 つを試験する使用例 | 2026-01-23 |

<a id="old"></a>

## 以前の作業（2026 年 5〜7 月）の記録

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`run_phase1_1_combine_all.py`](run_phase1_1_combine_all.py) †<br>[`run_phase1_2_training_ready.py`](run_phase1_2_training_ready.py) †<br>[`run_phase1_2_training_ready_v3.py`](run_phase1_2_training_ready_v3.py) † | `run_phase1_1_combine_all_v3.py` と `run_phase1_2_training_ready_v4_packed.py` に置き換えられた compounds のデータ作成 | 2026-07-16 |
| [`verify_combine_all_dedup.py`](verify_combine_all_dedup.py) | compounds の元データの統合で重複が除去されるかの確認 | 2026-07-16 |
| [`audit_configs_phase0_5.py`](audit_configs_phase0_5.py) †<br>[`apply_phase0_5_config_updates.py`](apply_phase0_5_config_updates.py) †<br>[`apply_phase1_3_config_updates.py`](apply_phase1_3_config_updates.py) † | 本番の値を config に書き込んだ一度きりの修正と、その監査 | 2026-07-16 |
| [`verify_genome_f2_smallsample.py`](verify_genome_f2_smallsample.py) †<br>[`verify_streaming_split_equivalence.py`](verify_streaming_split_equivalence.py) | genome のデータ処理の作り直しを小さな標本で確認 | 2026-07-16 |
| `analyze_valset_{characterization,histograms}.py` (2 ファイル) † | genome の 9 サブセットの train・valid の統計 | 2026-07-30 |
| [`eval_val_loss_phase4_arrow.py`](eval_val_loss_phase4_arrow.py)<br>[`workflows/eval-val-loss-phase4.sh`](../workflows/eval-val-loss-phase4.sh) | Arrow の分割を直した後の、サブセットの checkpoint の再評価 | 2026-07-30 |
| [`workflows/eval-subset-pretrain-9runs.sh`](../workflows/eval-subset-pretrain-9runs.sh) | genome のサブセットの事前学習を投入（名前は範囲が広がる前のもの） | 2026-06-08 |
| [`eval_encoder_tier_a.py`](eval_encoder_tier_a.py)<br>[`workflows/eval-small-encoder-tier-a.sh`](../workflows/eval-small-encoder-tier-a.sh) | 上限なしのコーパスでの、小型エンコーダモデルの perplexity と正解率 | 2026-06-08 |
| `workflows/eval-{medium,remaining}-gpt2-tier-a.sh` (2 ファイル) † | 5 万行の上限ありとなしで学習した GPT-2 の perplexity | 2026-06-09 |
| [`workflows/eval-molnatlang-sizes-tier-a.sh`](../workflows/eval-molnatlang-sizes-tier-a.sh) † | 同上、molnl の medium・large・xl | 2026-07-30 |
| `workflows/eval-{genome,molnatlang,protein}-old-vs-new-uncapped.sh` (3 ファイル) | 同上、名前にあるモダリティの GPT-2 small | 2026-06-08 |
| `eval_{genome,molnatlang,protein}_tier_b.py` (3 ファイル)<br>`workflows/eval-{genome,molnatlang,protein}-tier-b.sh` (3 ファイル) | 上の 2 モデルの差を、トークン別・位置別に分解 | 2026-06-08 |
| [`submit_all_mlm_acc.sh`](submit_all_mlm_acc.sh) †<br>[`run_all_mlm_acc_sequential.sh`](run_all_mlm_acc_sequential.sh) †<br>[`run_all_mlm_acc_rocm.sbatch`](run_all_mlm_acc_rocm.sbatch) † | 全 BERT の正解率。1 モデル 1 ジョブ、1 ジョブで順に実行、AMD GPU 版の 3 通り | 2026-07-30 |
| [`assemble_genome_seq_tba.py`](assemble_genome_seq_tba.py) †<br>[`run_genome_seq_tba_mlm_acc.sbatch`](run_genome_seq_tba_mlm_acc.sbatch) † | 以前の論文用の表で欠けていた genome の指標の補完 | 2026-07-30 |
| [`collect_metrics_discovery.py`](collect_metrics_discovery.py) †<br>[`render_metrics_markdown.py`](render_metrics_markdown.py) †<br>[`assemble_paper_metrics.py`](assemble_paper_metrics.py) † | 以前の論文用の表に使う指標の収集と整形 | 2026-07-30 |
| [`autopilot/coordinator.py`](autopilot/coordinator.py) †<br>[`autopilot/kickoff.sh`](autopilot/kickoff.sh) †<br>[`autopilot/state/enable_flags.sh`](autopilot/state/enable_flags.sh) † | 2026 年 7 月の 4 日間の無人運転。本体・起動・開始許可の切り替え。詳細は `scripts/autopilot/README.md` | 2026-07-16 |
| [`autopilot/bootstrap_fastas.sh`](autopilot/bootstrap_fastas.sh) †<br>[`autopilot/sbatch/genome_g2_subset_steps1_3.sbatch`](autopilot/sbatch/genome_g2_subset_steps1_3.sbatch) †<br>[`autopilot/sbatch/genome_g2_subset_step4.sbatch`](autopilot/sbatch/genome_g2_subset_step4.sbatch) † | autopilot: genome のサブセットのデータ準備 | 2026-07-16 |
| `autopilot/sbatch/{compounds,subset}_train.sbatch` (2 ファイル) †<br>[`autopilot/sbatch/subset_smoke.sbatch`](autopilot/sbatch/subset_smoke.sbatch) † | autopilot: 学習ジョブと動作確認 | 2026-07-16 |
| [`autopilot/kick_lr_sweep.sh`](autopilot/kick_lr_sweep.sh) †<br>[`autopilot/sbatch/subset_lr_sweep.sbatch`](autopilot/sbatch/subset_lr_sweep.sbatch) †<br>[`autopilot/analyzers/aggregate_lr_sweep.py`](autopilot/analyzers/aggregate_lr_sweep.py) † | autopilot: 小規模な学習率の走査と集計 | 2026-07-16 |
| [`autopilot/sbatch/kick_lost17_rerun.sh`](autopilot/sbatch/kick_lost17_rerun.sh) † | autopilot: 最良の checkpoint を失ったサブセット 17 本の再学習 | 2026-07-30 |
| `autopilot/sbatch/bert_seed10_{smoke_debug,prod_path_smoke}.sbatch` (2 ファイル) † | autopilot: 起動時に落ちたサブセット BERT の診断 | 2026-07-30 |
| `autopilot/analyzers/{aggregate_realized_windows,parse_train_log_for_divergence,verify_byte_parity_iter_acgt_segments,verify_subset_configs_resolved}.py` (4 ファイル) † | autopilot: 窓数の集計、発散の検知、区間分割の一致確認、config の確認 | 2026-07-16 |

<a id="web"></a>

## Web 画面・実験管理・モデル公開

| スクリプト | 担当 | 追加日 |
|---|---|---|
| [`workflows/web.sh`](../workflows/web.sh) | `molcrawl-web` の画面を開発モードで起動 | 2026-01-23 |
| [`workflows/start_api_server.py`](../workflows/start_api_server.py) | 実験管理の API サーバを起動 | 2026-01-23 |
| `workflows/{setup,start,demo}_experiment_system.sh` (3 ファイル) | 実験管理システムの初回設定・起動・実演 | 2026-01-23 |
| [`misc/experiment_tracker_sample.py`](../misc/experiment_tracker_sample.py) | 実験管理 API の見本。import 先（`src.`）は現在のパッケージ構成より前のもの | 2025-10-15 |
| `workflows/upload_to_huggingface.{py,sh}` (2 ファイル) | Hugging Face Hub へモデルをアップロード | 2026-02-05 |
| `workflows/test_huggingface_download.{py,sh}` (2 ファイル) | Hub からモデルを取得して試験 | 2026-02-10 |
