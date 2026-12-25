# 事前学習 run の再現手順

[English](REPRODUCING_A_RUN.md)

空のディレクトリから学習済み checkpoint までを、実行しなければならない順に、5 つのモダリティそれぞれについて示す。README の Quick Start はコマンドの一覧であり、本書はそのうちどれが本番 config の実際に読むデータを作るのか、各段の前に何を設定しておく必要があるのか、そして現時点でこのリポジトリに動くコマンドが存在しない段はどれか (§10) を述べる。

対象は事前学習まで。下流評価は [`docs/04-evaluation`](../04-evaluation/) の各ページと [`workflows/README.md`](../../workflows/README.md) の表にある。本書は checkpoint ができた時点で終わり、どれを採るかまでを書く。

以下の記述はすべて読み取り元のファイルを明示する。リポジトリから決まらないことは、推測せずそう書く。

---

## 1. 6 つの段

| # | 段 | 生成物 | 実行場所 |
|---|---|---|---|
| 1 | 環境 | conda 環境・環境変数 | ログインノード |
| 2 | ダウンロードと前処理 | モダリティごとの生データ・トークン化データ | 計算ノード |
| 3 | training-ready ビルド | config が読むディレクトリ | 計算ノード |
| 4 | config の選択 | `molcrawl/tasks/pretrain/configs/` 配下の 1 ファイル | — |
| 5 | 投入 | `checkpoint-<step>/`・`run_manifest.json` | 計算ノード・GPU 4 枚 |
| 6 | checkpoint の選択 | 報告に用いる重み | — |

段 2 と段 3 は出力の異なる別の段であり、段 3 はモダリティごとにスクリプトが違う。ここを取り違えるのが、誤ったデータで学習する最も多い経路である。§4 の表を見ること。

**段 2・3・5 のいずれもログインノードで走らせてはならない。** 番号つきの `workflows/01-*-prepare.sh` および `02-*-prepare-gpt2.sh` は `nohup … &` のラッパであって Slurm ジョブではなく、呼ばれた場所で走る。計算ノードに届くのは `.sbatch` と `*-slurm.sh` の側で、存在するものは §3・§4 に挙げ、存在しない段は §10 に挙げる。

---

## 2. 着手前

### 環境

```bash
conda config --remove channels defaults
conda config --add channels conda-forge
conda config --set channel_priority strict

conda env create --name molcrawl --file=environment.yaml
conda activate molcrawl
pip install --no-build-isolation -e .
```

詳細と Anaconda チャンネルの注意は [環境構築](README.md) (英語)。

### 環境変数

| 変数 | 必要な場面 | 未設定のとき |
|---|---|---|
| `LEARNING_SOURCE_DIR` | すべて | `molcrawl/core/paths.py:22` が `""` に落とすため、データパスが `/rna`・`/compounds` などになり、後段で分かりにくいエラーになる。Grid のジョブスクリプトは冒頭で拒否する (`workflows/bert-grid.sbatch:79`)。 |
| `MODEL_OUTPUT_ROOT` | 学習 | 黙って `LEARNING_SOURCE_DIR` に落ちる (`molcrawl/core/paths.py:136`)。すなわち checkpoint が入力ツリーの中に書かれる。BERT は `molcrawl/core/output_guard.py` により起動時に拒否するが、GPT-2 の `train.py` はこのガードを呼ばないため、ジョブスクリプトが別プロセスで実行している (`workflows/bert-grid.sbatch:190`)。必ず設定する。 |
| `GPT2_TOKENIZER_DIR` | `molecule_nat_lang` のみ | GPT-2 トークナイザを Hugging Face に取りに行き、`TRANSFORMERS_OFFLINE=1` の下で失敗する。2026-11-20 のバッチ Grid の 112 ジョブ全部が各 26 秒で死んだ原因 (`workflows/bert-grid.sbatch:110-116`)。`assets/tokenizers/gpt2` に事前取得しておけば、molnl の workflow スクリプトが自ら export する。 |
| `EXPECT_COMMIT` | 任意・推奨 | commit が固定されず、ジョブ開始時点の `HEAD` で走る。連鎖する run では開始が数日後になりうる。shell スクリプトだけが使い、Python 側では読まれない。 |
| `SUBMIT_RECORD` | `workflows/sbatch-watched.sh` | 投入を拒否する。 |

この背後にある規則 — 追跡対象ソースに絶対パスを書かない、出力を checkout からの相対で決めない、インタプリタは main checkout から解決する — は [`.claude/skills/portable-run-paths`](../../.claude/skills/portable-run-paths/SKILL.md)。

### 容量

README の「少なくとも 100GB」は本作業の一部に対する値であり、全ビルドに対する値ではない。リポジトリ自身の実測から桁を示す。

- RNA: Arrow で 329 GB、加えて GPT-2 config が読む packed memmap が 83 GB ([`RNA_PACKED_MEMMAP.md`](../02-datasets/RNA_PACKED_MEMMAP.md))。
- genome: **subset 1 つあたり** 350〜480 億トークン、subset は 21 個。
- compounds と molecule_nat_lang は小さい側で 5.1 億・3.3 億トークン (README のデータセット表・2026-11-09 実測)。

5 つ全部を作るのでなければ、モダリティ単位で見積もる。

---

## 3. 段 2 — ダウンロードと前処理

モダリティごとに入口が 1 つ、`assets/configs/` の YAML で駆動する。

```bash
python molcrawl/data/<modality>/preparation.py assets/configs/<modality>.yaml
```

| モダリティ | config | 取得元 | 出力先 |
|---|---|---|---|
| compounds | `compounds.yaml` | ZINC20 (`files.docking.org`)・commit 固定の LlaMol parquet 群・OPV | `$LEARNING_SOURCE_DIR/compounds/{data,processed,tokenized,hf_datasets}/` |
| protein_sequence | `protein_sequence.yaml` | `ftp.uniprot.org` の UniRef50 FASTA | `$LEARNING_SOURCE_DIR/protein_sequence/{archive,fasta_file,raw_files,parquet_files}/` |
| rna | `rna.yaml` | CELLxGENE Census (`census_version: 2023-12-15`) | `$LEARNING_SOURCE_DIR/rna/{download_dir,extract,parquet_files}/` |
| genome_sequence | `genome_sequence.yaml` | `ncbi_genome_download` 経由の NCBI RefSeq | `$LEARNING_SOURCE_DIR/genome_sequence/…` |
| molecule_nat_lang | `molecule_nat_lang_config.yaml` | Hugging Face `osunlp/SMolInstruct`。先に `molcrawl/data/molecule_nat_lang/download_smolinstruct.sh` で取得 | `$LEARNING_SOURCE_DIR/molecule_nat_lang/…` |

ここに認証情報は要らない。SMolInstruct の Hugging Face ログインは任意であり、リポジトリにある認証つきダウンロード (COSMIC・OMIM) は評価のものであって事前学習のものではない。

この段に存在する Slurm ジョブスクリプトは `workflows/01-genome_sequence-prepare-local-slurm.sh` と `workflows/genome-bert-1024-prep.sbatch`。compounds・protein・rna には無いので、`01-*` をログインノードで走らせるのではなく書き足すこと (§10)。

genome だけは「モダリティにつき 1 コマンド」の形から外れる。本番の 21 subset は `preparation.py --subset <NAME>` が 4 フェーズすべてを自ら実行し、training-ready まで到達する。§4 を見ること。

---

## 4. 段 3 — config が実際に読むビルド

ここが要点。本番 config が開くもの。

| モダリティ | config が読む先 | 生成するもの |
|---|---|---|
| compounds・GPT-2 と BERT | `compounds/organix13/training_ready_hf_dataset_{gpt2,bert}` | `MOLCRAWL_REPO=… ORGANIX13_DIR=… python scripts/run_phase1_2_training_ready_v4_packed.py` — Slurm: `workflows/compounds-v4-packed.sbatch` |
| protein・GPT-2 と BERT | `protein_sequence/training_ready_hf_dataset` | `python molcrawl/data/protein_sequence/dataset/prepare_gpt2.py assets/configs/protein_sequence.yaml` — Slurm: `workflows/02-protein_sequence-prepare-gpt2-slurm.sh` |
| rna・**BERT** | `rna/training_ready_hf_dataset` | `python molcrawl/data/rna/dataset/prepare_gpt2.py assets/configs/rna.yaml` |
| rna・**GPT-2** | `rna/training_ready_bin` (平坦な `uint16` memmap) | 上の Arrow ビルドの後に `python scripts/rna_pack_to_bin.py --dataset <arrow> --split {train,valid,test} --out …` |
| molecule_nat_lang・GPT-2 と BERT | `molecule_nat_lang/training_ready_hf_dataset_shuffled` | `PREP_OUT_SUFFIX=_shuffled python molcrawl/data/molecule_nat_lang/dataset/prepare_gpt2.py assets/configs/molecule_nat_lang_config.yaml` — Slurm: `workflows/molnl-prepare-shuffled-corpus.sbatch` |
| genome・21 subset | `genome_sequence/<SUBSET>/training_ready_hf_dataset_{gpt2,bert}` | `python molcrawl/data/genome_sequence/preparation.py assets/configs/genome_sequence.yaml --subset <NAME>` (第 2 のスクリプトは無い) |
| genome・全コーパス (旧) | `genome_sequence/training_ready_hf_dataset` | `python molcrawl/data/genome_sequence/dataset/prepare_gpt2.py assets/configs/genome_sequence.yaml` |

この表が防ごうとしている 4 点。

- **rna の GPT-2 には第 2 のビルドが要る。** `configs/rna/gpt2_*.py` の 4 本は `rna_bin_dir` を設定しており、Arrow だけでは起動しない。`RNABinDataset` は欠落・切断・dtype 違いのディレクトリを拒否するので、黙って進まず起動時に落ちる。memmap がある理由とビルドの出力は [`RNA_PACKED_MEMMAP.md`](../02-datasets/RNA_PACKED_MEMMAP.md)。Arrow の 8.20 秒/iter に対し 1.36 秒/iter、3 分割の構築に 3 時間 38 分。
- **compounds は `molcrawl/data/compounds/dataset/prepare_gpt2.py` を使わない。** これは GuacaMol のベンチマーク集合を作るスクリプトである。事前学習コーパスは packed v4 スクリプトが作り、`molcrawl/core/paths.py` の `COMPOUNDS_DATASET_DIR` は legacy と明記されている (新規の事前学習には使わない)。
- **genome の subset には段 3 のスクリプトが無い。** `preparation.py --subset` が全体である。21 subset は `assets/genome_species_list/subsets/` の CSV。学習時に `GENOME_SUBSET` を設定しないと config が import 時に例外を出す。また `scripts/verify_genome_training_source.py` が v2 (contig 分割) の書き出しと v2 以前とを見分ける関門である。両者は名前も構成も同じなので、`LEARNING_SOURCE_DIR` を間違えると黙って別のデータで学習してしまう。`workflows/genome-train.sbatch:66-70` がこれを実行し、失敗したら投入しない。
- **`PREP_OUT_SUFFIX` が、完成済みビルドを上書きしないための手段である。** 各 prep モジュールがこれを見る。molnl では本番コーパスが suffix 付きの側 (`_shuffled`) であり、suffix 無しのツリーは Mol-Instructions の fine-tuning 経路のために残してある。

---

## 5. 段 4 — config の選択

config はモジュール直下の代入だけからなる素の Python ファイルで、`molcrawl/models/{gpt2,bert}/configurator.py` が入口のグローバルに `exec` する。帰結は 3 つ。

- Grid の config は `from ..bert_small import *` の後に 2〜3 個を上書きするので、学習率を config ファイルの grep では読めない。ジョブスクリプトは `runpy.run_path` で config を実行して値を解決する (`workflows/bert-grid.sbatch:158-176`)。値が要るときは同じようにする。
- コマンドラインの `--key=value` は、入口が既に宣言している key でなければならず、型も一致しなければならない。違えば `Unknown config key` / `Type mismatch` で停止する。適用順は config ファイルが先、上書きが後。
- configurator は `Overriding config with <path>` を印字する。Slurm の log から config を辿る手がかりはこの行である。

**どの config がどの run か**は、生成物である[事前学習 config 索引](../../molcrawl/tasks/pretrain/configs/README.ja.md)が答える。config ファイル 1 本が 1 行で、投入された日付・走ったジョブ数・GPU 時間が付く。`workflows/pretrain-config-index.sbatch` で再生成するものであり、手で編集しない。「Launched on」が空なのは集計期間に読み込んだジョブが無いという意味で、一度も走っていない証拠ではない。

config を「本番」と名指すファイルは存在しない。本番の Grid arm は submitter (`workflows/submit-bert-grids.sh`・`workflows/submit-rna-gpt2-grid.sh`) に直接列挙されており、索引の上ではジョブ数と GPU 時間の大きい行がそれにあたる。

新しい config で外してはならない設定が 2 つ。

- **seed。** config に `seed = 42` と書く。コマンドラインでは渡さない。seed 変動の測定は 1 と 17、既存 Grid への追加点は既にある arm の seed に合わせる。規則と例外は [`.claude/skills/config-seed-policy`](../../.claude/skills/config-seed-policy/SKILL.md)。`data_seed` は `seed` と違う値なら拒否される (読む実装が無いため)。
- **`expected_global_batch`。** 設定されていれば、`batch × 勾配累積 × world_size` が違うとき起動時に停止する。genome が 2,560 のつもりで 640 で学習し、protein の学習率 pilot が 480 で走った経緯による (`molcrawl/models/gpt2/train.py:380-390`)。別の GPU 数で smoke test するときは `--expected_global_batch=<n>` で明示する。その run は梯子と比較できない。

---

## 6. 段 5 — 投入

### クラスタ上

BERT の arm 1 本、リポジトリルートから。

```bash
sbatch --export=ALL,MODALITY=rna,LEARNING_SOURCE_DIR=<入力ルート>,\
MODEL_OUTPUT_ROOT=<出力ルート>,CONFIG=molcrawl/tasks/pretrain/configs/rna/bert_small_lr1e4.py,SEGMENT=1 \
  workflows/bert-grid.sbatch
```

GPT-2 の arm 1 本 (`rna-gpt2-grid.sbatch`・`protein-gpt2-grid.sbatch`・`compounds-gpt2-grid.sbatch`・`molnl-gpt2-grid.sbatch`) に要る変数は `GRID_CONFIG`・`LEARNING_SOURCE_DIR`・`MODEL_OUTPUT_ROOT`。genome は `genome-{bert,gpt2}-train.sbatch` の対を持つ。全体は [`scripts/README.ja.md`](../../scripts/README.ja.md) の「ここから始める」表にある。

どちらの経路も GPU 4 枚を要求し、`torchrun --standalone --nproc_per_node=4` で走る。出力ディレクトリは渡すのではなく config から導出され、`bert-grid.sbatch` がそれを `MODEL_OUTPUT_ROOT` の下にあること・名前に `-lr` を含むことで検査する。1 サイズの学習率 3 本が同じディレクトリに入ることはない。

投入は素の `sbatch` でなく `workflows/sbatch-watched.sh` を通す。

```bash
SUBMIT_RECORD=<ファイル> workflows/sbatch-watched.sh <ラベル> -- <sbatch の引数…>
```

`sbatch --parsable` と同じく job id を印字し、記録に追記し、`--dependency=afternotok` のジョブを連ねて、誰も見ていなくても Slurm が異常終了を書き残すようにする。compounds BERT の 4 本が金曜夜に死に、月曜まで気づかれなかったことによる。見張りは投入したセッション内の背景シェルだけだった。

### 実行時間の上限を越える run

どちらの経路も、本番の run は 1 ジョブで終わらない。

- **GPT-2 の link:** `init_from="resume"` は基底 config にある。link 1 は空の出力ディレクトリから始め、以降の link が続け、既に `max_iters` に達している run の link は即座に終了する。したがって link を多めに積むのは安い。連鎖は `afterok` でなく `--dependency=afterany`。実行時間の上限で切られたジョブは `TIMEOUT` で終わるため。
- **BERT の segment:** `SEGMENT=1` が最初、`2, 3, …` が継続。`bert-grid.sbatch` は、checkpoint があるのに segment 1 のとき、checkpoint が無いのに 2 以降のとき、`max_steps` が最新 checkpoint のそれと違うときに拒否し、直前のジョブが `TIMEOUT` で終わったことを `sacct` で確かめる。`COMPLETED` は拒否、`CANCELLED` は `RESUME_AFTER_CANCELLED=<その job id>` が要る。

完走した BERT の run を大きな `max_steps` へ延長する (`EXTEND=1`) 場合はさらに関門が増え、それを決めるファイルが `scheduler.pt` である。これを復元すると `base_lrs` と `last_epoch` が戻るため、素朴な延長は warmup を終えた状態で元の peak 学習率から再開する。かといって削除も正解ではない。transformers 4.45.1 は optimizer と scheduler の読み込みをこのファイル 1 つの `if` で守っているので、消すと Adam の moment も落ちる。受け付けられるのは書き換え (`scripts/prepare_rna_extension.py --scheduler rewrite`) だけである。

### 単一マシン上

README の単一プロセスおよび `torchrun` のコマンドは smoke test には使える。本番 run の再現にはならない。上書きしない限りバッチの検査で止まり、上書きした run は梯子と比較できない。

---

## 7. 完走した run が残すもの

run の出力ディレクトリ (`<MODEL_OUTPUT_ROOT>/<domain>/{gpt2,bert}-output/<domain>-<size>[-lr…]`) の中。

| ファイル | 書く側 | 中身 |
|---|---|---|
| `checkpoint-<step>/` | 両方 | 重み。BERT は加えて `trainer_state.json`・`optimizer.pt`・`scheduler.pt`、GPT-2 は `training_state.bin` と rank ごとの乱数状態 |
| `ckpt.pt` | GPT-2 | best-val の重み。改善したときだけ書き換わる |
| `run_manifest.json` | 両方 | 解決後の config とその既定値、seed、`expected_global_batch`、`world_size`、`LEARNING_SOURCE_DIR`、作業ツリーが dirty だった場合の警告 |
| `segments.log` | BERT のジョブスクリプト | segment ごとに 1 行: segment 番号・job id・日付 |

Slurm の log は stdout と stderr をまとめて `workflows/slurm-logs/%x-%j.out`。

run が実際に何をしたかを問うときに読むのは `run_manifest.json` である。import と上書きの構造、およびジョブスクリプトが足すコマンドライン上書きのため、config ファイルだけでは分からない。

---

## 8. 段 6 — どの checkpoint か

**保存済み checkpoint のうち検証損失が最小のもの。同値なら早い step。** 最終 step ではない。

GPT-2 では最終の重みは最良より目に見えて悪い。genome の 9 エポック 21 run では、終端が最良より中央値 +0.1800、最大 +0.5958 上にある。規則の全文と、それに当てはまらない 1 本は [`GENOME_ADOPTED_CHECKPOINTS_GPT2.ja.md`](../11-decisions/GENOME_ADOPTED_CHECKPOINTS_GPT2.ja.md) と BERT 側の対。nanoGPT の `ckpt.pt` は既に best-val の重みを保持する。BERT は `trainer_state.json` の `best_model_checkpoint` に最良を記録するが、持ち回るのはその絶対パスではなく step 番号。

異なるデータの best-val を並べない。genome の subset は難易度が違うので、比較は 1 つの subset の中で行う。

---

## 9. 評価と報告

評価は `molcrawl/tasks/evaluation/<task>/` のタスクごとのパッケージで、それぞれ `__main__.py` と `workflows/eval-<task>.sh` のドライバを持ち、データ取得は `workflows/data/eval-data-<task>.sh` にある。各評価器は `metrics.json`・`REPORT.md`・`predictions.jsonl`・`predictions.txt` を書く。モダリティごとのタスク一覧は [`workflows/README.md`](../../workflows/README.md)。認証つきダウンロード (COSMIC・OMIM) はリポジトリルートの `.env` を読む。

loss 図とそこから引く数値について、人に見せる前に図が満たすべき点検項目は [`.claude/skills/run-completion-figures`](../../.claude/skills/run-completion-figures/SKILL.md)。

---

## 10. 現状のリポジトリだけでは再現しないもの

実測で確かめた欠落。誰かに本書を通しでたどらせる前に直す価値がある。

1. **compounds は段 1 から段 3 へつながるコマンドが無い。** `scripts/run_phase1_2_training_ready_v4_packed.py` は `$ORGANIX13_DIR` の `OrganiX13.parquet` を読むが、このファイルを作る文書化された手段が無い。`molcrawl/data/compounds/preparation.py` が呼ぶのは `download_datasets_individually` であって `download_datasets` ではないため `combine_all` に到達せず、`scripts/run_phase1_1_combine_all.py` と `…_v3.py` はいずれも現存しない `/lustre/home/matsubara/…` を直書きしている。関数そのものは `molcrawl/data/compounds/dataset/organix13/combine_all.py:142` に健在であり、欠けているのは可搬な呼び出し側である。
2. **Slurm ジョブスクリプトが無い**段: compounds 段 1、protein 段 1、rna 段 1 と 2、`scripts/rna_pack_to_bin.py`。`01-*`/`02-*` の shell は `nohup` ラッパなので、README を字義どおりたどるとこれらがログインノードで走る。rna の memmap 構築はその場限りの投入で行われ、committed なジョブスクリプトが残っていない。
3. **prep のジョブスクリプトに固有サイトのパス。** `workflows/_stage_genome_from_local.sh` は `/work/hps0/home/ea0056/MolCrawl` と `/home/ea0056/genome` を直書きし、`workflows/02-{protein_sequence,molecule_nat_lang}-prepare-gpt2-slurm.sh` は log を `../learning_source_20260520_uncapped/…` に書く。他所で走らせる前に環境変数で上書きする必要がある。
4. **`configs/molecule_nat_lang/bert_large.py:17-19`** が `molcrawl.core.paths` を import せず、環境から局所の既定値つきでコーパスルートを導出している。`LEARNING_SOURCE_DIR` 未設定のとき、失敗せずもっともらしい誤ったディレクトリに解決しうる唯一の config である。
5. **README のデータセット統計表は 2026-11-09 時点**であり、容量の「少なくとも 100GB」は現行ビルド以前の値。表は `workflows/readme-dataset-stats.sbatch` で再現できる。

---

## 11. run 1 本のチェックリスト

- [ ] `LEARNING_SOURCE_DIR` と `MODEL_OUTPUT_ROOT` を設定。出力ルートはどの入力ツリーの外にも出す
- [ ] 段 3 のビルドが config の読む当のパスに在る (§4)。rna の GPT-2 は memmap も
- [ ] config の `seed` が 42、または比較相手の arm と同じ
- [ ] `expected_global_batch` が GPU 4 枚の投入と一致
- [ ] molecule_nat_lang: `GPT2_TOKENIZER_DIR` が中身のあるディレクトリを指す
- [ ] genome: `GENOME_SUBSET` を設定し、`verify_genome_training_source.py` が通る
- [ ] `SUBMIT_RECORD` を設定して `sbatch-watched.sh` 経由で投入
- [ ] segment / link を `--dependency=afterany` で連鎖。見込みの本数 +1
- [ ] 終了後: `run_manifest.json` を読み、結末は記憶でなく `scripts/check_job_outcomes.py` で確かめる
