# config のキー

[English](README_config_keys.md)

[`molcrawl/tasks/pretrain/configs/`](../../molcrawl/tasks/pretrain/configs/) の事前学習 config が
設定できるキーを、学習のエントリポイントごとに、既定値と働きとともに並べる。どの config を
いつ投入したかは [config の索引](../../molcrawl/tasks/pretrain/configs/README.ja.md) を見る。

キーの一覧は全数。`scripts/list_config_keys.py` でエントリポイントのソースを構文解析して得たもので、
エントリポイントにキーが増減したのにこのページ(と英語版)が追従していなければ
`tests/unit/test_config_keys_doc.py` が落ちる。

## config がエントリポイントに届くしくみ

config は import されない。エントリポイントの `configurator.py` が config ファイルを
エントリポイントのグローバル名前空間に `exec` し、そのあとコマンドラインの `--key=value` を適用する。
そのため config が何を設定できるかはエントリポイント側で決まり、次の 2 通りがある。

- **config + CLI**: configurator が走る前に、エントリポイントが既定値つきで代入しているキー。
  config で設定でき、`--key=value` でも上書きできる。値の型は既定値と同じでなければならない
  (既定値が `None` のときを除く)。既定値が `int` / `float` / `bool` / `str` のキーは、
  run の config 辞書と `run_manifest.json` にも記録される。
- **config のみ**: エントリポイントが宣言せず、あとから `globals().get("key", 既定値)` や
  `"key" in globals()` の確認つきで読むキー。config では設定できる。コマンドラインの `--key=value` は、
  同じコマンドラインでそれより前に置いた config ファイルがそのキーを設定していない限り、
  `Unknown config key` で拒否される。

config が代入するそれ以外の名前は、実行はされるが読まれない。途中の値(`dataset_dir`・`vocab`・
`tmp_tokenizer`・パス定数)を置いて `dataset_params` や `tokenizer` などのキーを組み立てるのに
使っている config が多く、それ自体は意図どおり。`python scripts/list_config_keys.py --check-configs` が、
そうした名前とそれを書いている config の本数を全部出す。

以下の説明は、各キーをコードがどう扱うかを書いたもの。run がどの値を使うべきかは書いていない。

**このリポジトリでの「ハイパーパラメータ」** は、学習後のモデルか報告値が変わる値を指し、
このページのキー全部を指すのではない。「モデル」「最適化と学習率スケジュール」「バッチ」「データ」
「評価」のキーはおおむねこれに当たる。運用の値に見えて結果を変えるキーもいくつかあり、
その行に **結果が変わる** と書いた。

## config とエントリポイントの対応

| エントリポイント | ソース | config ファイル |
|---|---|---|
| GPT-2 | `molcrawl/models/gpt2/train.py` | `gpt2_*.py` |
| BERT | `molcrawl/models/bert/main.py` | `bert_*.py` |
| Llama | `molcrawl/models/llama/train.py` | `llama_*.py` |
| RoBERTa | `molcrawl/models/roberta/main.py` | `roberta_*.py` |
| DNABERT-2 | `molcrawl/models/dnabert2/main.py` | `genome_sequence/dnabert2.py` |
| ESM-2 | `molcrawl/models/esm2/main.py` | `protein_sequence/esm2.py` |
| ChemBERTa-2 | `molcrawl/models/chemberta2/main.py` | `compounds/chemberta2.py` |

## GPT-2

`molcrawl/models/gpt2/train.py`(nanoGPT)。キー 61 個: config + CLI 50 個、config のみ 11 個。

### モデル

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `n_layer` | `12` | config + CLI | transformer ブロック数。 |
| `n_head` | `12` | config + CLI | ブロックあたりの attention head 数。 |
| `n_embd` | `768` | config + CLI | 隠れ層の次元。 |
| `block_size` | `1024` | config + CLI | トークン単位の文脈長。学習・評価の各系列の長さでもある。 |
| `dropout` | `0.0` | config + CLI | 残差・埋め込み・attention の dropout。 |
| `bias` | `False` | config + CLI | LayerNorm と Linear 層の bias の有無。 |
| `meta_vocab_size` | 未設定 | config のみ | モデルの語彙数。`dataset == "rna"` のとき(RNA ローダが設定する)以外は必須。`None` なら 50304。 |
| `init_from` | `"scratch"` | config + CLI | `"scratch"` は新規に作る。`"resume"` は `out_dir`(無ければ `pretrain_dir`)の checkpoint から続ける。`"gpt2*"` は OpenAI の GPT-2 の重みを読む。 |
| `pretrain_dir` | `""` | config + CLI | `out_dir` に checkpoint が無いときに `init_from = "resume"` が見に行く場所(事前学習済みの run を別ディレクトリで続けるとき)。 |

### 最適化と学習率スケジュール

学習率は `warmup_iters` の間に線形に上がり、その後 `learning_rate` から `lr_decay_iters` の時点の
`min_lr` までコサインで下がり、以降は `min_lr` のまま。

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `learning_rate` | `6e-4` | config + CLI | 学習率の最大値(AdamW)。 |
| `min_lr` | `6e-5` | config + CLI | コサインの終点とそれ以降の学習率。 |
| `warmup_iters` | `2000` | config + CLI | 線形 warmup の step 数。 |
| `lr_decay_iters` | `60000` | config + CLI | コサインが `min_lr` に達する step。 |
| `decay_lr` | `True` | config + CLI | `False` なら全期間 `learning_rate` のまま。 |
| `max_iters` | `60000` | config + CLI | optimizer の総 step 数。この step では必ず checkpoint を書く。 |
| `weight_decay` | `1e-1` | config + CLI | AdamW の weight decay。 |
| `beta1` | `0.9` | config + CLI | AdamW の β1。 |
| `beta2` | `0.95` | config + CLI | AdamW の β2。 |
| `grad_clip` | `1.0` | config + CLI | 勾配ノルムのクリップ値。`0.0` で無効。 |

### バッチ

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `batch_size` | `12` | config + CLI | GPU 1 枚の micro-batch の系列数。 |
| `gradient_accumulation_steps` | `5 * 8` | config + CLI | optimizer 1 step あたりの micro-batch 数の **全 GPU 合計**。エントリポイントが GPU 数で割る。グローバルバッチ = `batch_size` × `gradient_accumulation_steps`(BERT 側は逆に GPU 数を掛ける)。 |
| `expected_global_batch` | `None` | config + CLI | 設定すると、組み上がるグローバルバッチがこれと違うとき起動時に止まる。 |

### データ

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `dataset` | `"openwebtext"` | config + CLI | `"rna"` なら下の RNA ローダを使い、それ以外なら `dataset_params` で読む。損失から曖昧トークンを除くモダリティの指定も兼ね(**結果が変わる**)、run 名とタグにも出る。 |
| `dataset_params` | `{}` | config + CLI | `PreparedDataset` へのキーワード引数(例: `{"dataset_dir": ...}`)。辞書なので config 辞書には記録されない。 |
| `rna_data_dir` | `"path-to-rna-parquet"` | config のみ | RNA の parquet ディレクトリ。`dataset == "rna"` で `rna_bin_dir` が未設定のとき使う。 |
| `rna_vocab_file` | `"path-to-rna-vocab"` | config のみ | RNA の語彙ファイル。 |
| `rna_bin_dir` | `None` | config のみ | RNA の分割を詰めた uint16 memmap。設定すると parquet の代わりに読む。 |
| `tokenizer` | `None` | config のみ | モダリティの曖昧トークンの id を引くためだけに使う。引いた id は損失から除かれる。 |
| `pad_token_id_for_loss` | `None` | config のみ | ターゲットがこの id の位置を損失から除く(compounds は `0`)。`None` なら何も除かない。**結果が変わる。** |

### 評価

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `eval_interval` | `2000` | config + CLI | 評価の間隔(step)。評価ごとに最良 checkpoint の保存と早期停止の判定が進むので、採用 checkpoint がどの step から来うるかを決める。**結果が変わる。** |
| `eval_iters` | `200` | config + CLI | 1 回の評価で使う検証バッチ数。`eval_sequences` を設定すると無視。 |
| `eval_sequences` | `None` | config + CLI | 1 回の評価で使う検証系列数。`batch_size` から `eval_iters` を決め、バッチの違うサイズでも同じ系列数で平均させる。 |
| `deterministic_val_eval` | `False` | config + CLI | `True` なら毎回の評価で同じ固定の検証系列を走査する(無作為に引かない)。学習は変わらない。 |
| `eval_only` | `False` | config + CLI | 最初の評価のあと終了。 |

### checkpoint

検証損失が改善したとき、`max_iters` のとき、さらに下の 2 つの周期キーが求めるときに checkpoint を書く。

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `out_dir` | `"out-gpt2"` | config + CLI | checkpoint とログの出力先。 |
| `save_hf_checkpoints` | `True` | config + CLI | checkpoint を Hugging Face 形式の `checkpoint-{step}/` で書く。 |
| `save_checkpoint_steps` | `None` | config + CLI | N step ごとにも保存する(ジョブをつないで再開するため)。 |
| `always_save_checkpoint` | `False` | config + CLI | 評価のたびにも保存する。 |
| `max_checkpoints` | `3` | config + CLI | 残す `checkpoint-*` の数。検証損失が最良のものは消さない。 |
| `keep_legacy_ckpt` | `False` | config + CLI | 保存のたびに `ckpt.pt` も書く。改善時はこの値に関係なく書く。 |

### 停止

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `early_stopping` | `True` | config + CLI | 検証損失が `early_stopping_patience` 回の評価のあいだ改善しなければ止める。全日程を走らせる config は `False` を書く。既定値は 2026-11-16(commit ee318edf)まで `False` だったので、それより前に、このキーを書いていない config から投入した run は早期停止なしで走った。 |
| `early_stopping_patience` | `10` | config + CLI | 評価の回数で数える。step にすると `early_stopping_patience × eval_interval`。 |

### seed

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `seed` | `42` | config + CLI | torch・numpy・Python の乱数の種。GPU ごとに rank を足す。初期重みとバッチの引き方の両方を決める。 |
| `data_seed` | `None` | config のみ | 何にも使わない。`seed` と違う値を書いた config は起動時に拒否される。 |

### 精度とシステム

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `dtype` | GPU が対応していれば `"bfloat16"`、でなければ `"float16"` | config + CLI | autocast の型。`"float32"`・`"bfloat16"`・`"float16"`(最後は GradScaler が付く)。**結果が変わる。** |
| `compile` | `False` | config + CLI | モデルを `torch.compile` する。 |
| `device` | `"cuda"` | config + CLI | デバイス指定。 |
| `backend` | `"nccl"` | config + CLI | DDP のバックエンド。 |
| `mfu_peak_tflops` | `2250` | config + CLI | MFU の表示にだけ使うハードウェアのピーク性能。 |

### 記録

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `log_interval` | `1` | config + CLI | 学習損失と MFU のログ行の間隔(step)。この経路ではログだけ。 |
| `tensorboard` | `False` | config + CLI | TensorBoard に書く。 |
| `tensorboard_dir` | `"runs"` | config + CLI | TensorBoard の出力先。 |
| `use_wandb` | 環境変数 `USE_WANDB` | config + CLI | Weights & Biases に記録する。 |
| `wandb_project` | 環境変数 `WANDB_PROJECT`、無ければ `"gpt2-training"` | config + CLI | W&B のプロジェクト。 |
| `wandb_run_name` | 環境変数 `WANDB_RUN_NAME`、無ければ自動生成 | config + CLI | W&B の run 名。 |
| `wandb_entity` | 環境変数 `WANDB_ENTITY` | config + CLI | W&B の entity。 |
| `wandb_log_model` | 環境変数 `WANDB_LOG_MODEL` | config + CLI | checkpoint を W&B の artifact として上げる。 |

### 記録のみ

`run_manifest.json` に書くだけで、学習は読まない。

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `eos_token_id` | `None` | config のみ | データの文末(境界)トークンの id。 |
| `pad_token_id` | `None` | config のみ | データの pad の id。 |
| `bos_token_id` | `None` | config のみ | データの文頭トークンの id。 |

## BERT

`molcrawl/models/bert/main.py`(Hugging Face の `Trainer`)。キー 80 個: config + CLI 53 個、
config のみ 27 個。

### モデル

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `model_size` | `None` | config + CLI | `"small"`・`"medium"`・`"large"`・`"xl"`。`main.py` に固定した 4 つの構成から選ぶ。small は HF の `BertConfig` の既定(12 層 × 768)、medium 24 × 1024、large 36 × 1152、xl 48 × 1600。それ以外の値なら止まる。 |
| `max_length` | `1024` | config + CLI | 系列長。`max_position_embeddings` も決める。 |
| `meta_vocab_size` | 未設定 | config のみ | 語彙数。未設定なら `len(tokenizer)` を 8 の倍数に切り上げた値。 |
| `pretrain_model_path` | `""` | config + CLI | `model_path` に checkpoint が無いとき、このディレクトリの最新 checkpoint から始める。 |
| `flash_attention` | `False` | config のみ | FlashAttention 2 を要求する。このモデルクラスは対応していないので、設定するとモデルの構築で失敗する。 |

### 最適化と学習率スケジュール

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `learning_rate` | `6e-6` | config + CLI | 学習率の最大値。 |
| `warmup_steps` | `200` | config + CLI | 線形 warmup の step 数。 |
| `max_steps` | `60000` | config + CLI | optimizer の総 step 数。スケジュールはこの長さで減衰する。 |
| `lr_scheduler_type` | `None` | config + CLI | Hugging Face のスケジューラ名。`None` は HF の `"linear"` で、`max_steps` でちょうど 0 まで下がる。`"constant"` / `"constant_with_warmup"` は減衰を外す(run の延長に使う)。 |
| `weight_decay` | `1e-2` | config + CLI | AdamW の weight decay。埋め込みを除く 2 次元の重みにだけかける。 |
| `adam_beta1` | `0.9` | config + CLI | AdamW の β1。 |
| `adam_beta2` | `0.95` | config + CLI | AdamW の β2。 |
| `max_grad_norm` | `1.0` | config のみ | 勾配ノルムのクリップ値。 |
| `optim` | `"adamw_torch"` | config のみ | Hugging Face の optimizer 名。 |

### バッチ

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `batch_size` | `10` | config + CLI | GPU 1 枚の micro-batch の系列数。 |
| `gradient_accumulation_steps` | `5 * 8` | config + CLI | optimizer 1 step あたりの micro-batch 数(**GPU ごと**)。グローバルバッチ = `batch_size` × `gradient_accumulation_steps` × GPU 数(GPT-2 側は逆に GPU 数で割る)。 |
| `expected_global_batch` | 未設定 | config のみ | 設定すると、グローバルバッチがこれと違うとき起動時に止まる。 |

### データとマスク

マスク率はキーではない。既定の collator はトークンの 20 % をマスクする。別の率が要る config は
`data_collator` を自前で渡す。

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `dataset_dir` | `""` | config + CLI | 前処理済みデータセットのディレクトリ。 |
| `tokenizer` | `None` | config + CLI | config の中で作るトークナイザのオブジェクト。config が `data_collator` を渡さない限り必須。 |
| `data_collator` | 未設定 | config のみ | collator のオブジェクト。未設定ならマスク率 0.2 の MLM collator を作る(曖昧トークンのあるモダリティでは曖昧トークン対応のもの)。 |
| `preprocess_function` | 未設定 | config のみ | RNA 以外のデータセットに map して `attention_mask` を足す関数。 |
| `preprocess_num_proc` | `1` | config のみ | その map と RNA の前処理のプロセス数。 |
| `use_custom_rna_dataset` | `False` | config + CLI | RNA 専用のローダを使う。 |
| `rna_vocab_file` | `None` | config のみ | そのローダの語彙ファイル。 |
| `document_masking` | `False` | config + CLI | 詰めたブロックの中で attention を 1 文書の内側に閉じる。**結果が変わる。** |
| `boundary_token_id` | `None` | config + CLI | 詰めたデータで文書を区切る id。`None` ならトークナイザの `sep_token_id`。 |
| `boundary_scan_rows` | `2000` | config + CLI | 起動時に区切り id が現れることを確かめるために走査する行数。一度も現れなければ止まる。 |
| `reset_position_ids` | `True` | config + CLI | `document_masking` のとき、文書ごとに position id を振り直す。 |
| `dataloader_num_workers` | `0` | config + CLI | DataLoader の worker 数。**結果が変わる**: マスクする位置が worker 数で変わるので、格子の中で値を混ぜてはいけない。 |
| `dataloader_pin_memory` | `False` | config + CLI | バッチを pinned メモリに置く。 |
| `dataloader_persistent_workers` | `False` | config + CLI | エポックをまたいで worker を残す。 |

### 評価

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `log_interval` | `100` | config + CLI | ログ行の間隔であり、**評価の間隔**(`eval_steps`)でもある。評価が最良 checkpoint を決め、早期停止と崩壊検出を進める。**結果が変わる。** |
| `per_device_eval_batch_size` | `8` | config + CLI | 評価の micro-batch。`fixed_eval_mask` のとき **結果が変わる**: 行のまとめ方を決め、それがマスクする位置を決める。 |
| `judge_on` | `"eval_loss_mask"` | config + CLI | run を判定する指標。`metric_for_best_model`・`save_on_improve_metric`・`checkpoint_metric` は、設定しなければこれに従う。 |
| `metric_for_best_model` | `None` | config + CLI | HF の最良モデルの印に使う指標。`None` なら `judge_on`。 |
| `eval_split_name` | `"valid"` | config のみ | 評価に使う分割。 |
| `eval_subset_random` | `False` | config + CLI | 評価用の 10,000 行を、分割の先頭からでなく無作為に引く。 |
| `eval_subset_seed` | `EVAL_SUBSET_SEED`(42) | config + CLI | その抽出の種。ツリーの config がこれを書くと `tests/unit/test_bert_eval_subset.py` が拒否する。 |
| `fixed_eval_mask` | `False` | config + CLI | 毎回の評価で同じ位置をマスクする。 |
| `eval_mask_seed` | `42` | config + CLI | その固定マスクに混ぜる種。 |
| `eval_only` | `False` | config + CLI | 既存の checkpoint を 1 つ採点するだけで、学習しない。 |
| `eval_only_checkpoint` | `""` | config + CLI | `eval_only` が採点する checkpoint。 |
| `eval_only_out` | `""` | config + CLI | `eval_only` の指標を書く JSON。空なら `model_path` の下。 |
| `include_num_input_tokens_seen` | `False` | config + CLI | 入力トークン数を HF に数えさせる。 |

### checkpoint

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `model_path` | `""` | config + CLI | run の出力先。 |
| `save_steps` | `1000` | config + CLI | 周期 checkpoint の間隔(step)。 |
| `save_on_improve` | `False` | config + CLI | 判定指標が改善した評価のたびにも保存し、報告する最小値の checkpoint が残るようにする。 |
| `save_on_improve_metric` | `None` | config + CLI | その指標。`None` なら `judge_on`。 |
| `checkpoint_retention` | `True` | config のみ | HF の古い順の間引きでなく、最良と最新の checkpoint を残す(下の 3 つ)。 |
| `checkpoint_keep_best` | `10` | config のみ | 残す最良 checkpoint の数。 |
| `checkpoint_keep_latest` | `1` | config のみ | 残す最新 checkpoint の数。 |
| `checkpoint_metric` | `None` | config のみ | 残すものを順位づける指標。`None` なら `judge_on`。 |
| `save_total_limit` | `5` | config のみ | HF の上限。`checkpoint_retention = False` のときだけ使う。 |

### 停止

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `early_stopping` | `True` | config のみ | 判定指標が `early_stopping_patience` 回の評価のあいだ改善しなければ止める。全日程を走らせる事前学習 config は `False` を書く。 |
| `early_stopping_patience` | `10` | config のみ | 評価の回数で数える。 |
| `stop_at_step` | `0` | config + CLI | この step で run を終える。スケジュールの長さは `max_steps` のまま。`0` で無効。 |
| `degenerate_loss_threshold` | `None` | config + CLI | 崩壊検出: `eval_loss_mask` がこの値より上に居続けたら止める。`None` で無効。 |
| `degenerate_patience` | `5` | config + CLI | 止めるまでに、しきい値を上回る評価が続く回数。 |
| `degenerate_grace_steps` | `5000` | config + CLI | 検出器が発火しうるようになるまでの step 数。 |

### seed

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `seed` | `42` | config + CLI | 初期重みの種(config を読んだ直後の `set_seed`)と、HF の `seed` / `data_seed`(データの順序)。 |
| `data_seed` | `None` | config のみ | 何にも使わない。`seed` と違う値を書いた config は起動時に拒否される。 |

### 精度とシステム

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `bf16` | `False` | config + CLI | bf16 の混合精度。この行の無い config は fp32 で学習する。**結果が変わる。** |
| `tf32` | `False` | config + CLI | TF32 の行列積。**結果が変わる。** |
| `torch_compile` | `False` | config + CLI | HF 経由で `torch.compile` する。 |
| `torch_compile_backend` | `""` | config + CLI | そのバックエンド。`""` は HF の既定。 |
| `ddp_timeout` | `None` | config + CLI | collective で rank が待つ秒数。`None` は HF の 1,800 秒。 |
| `ddp_find_unused_parameters` | `False` | config のみ | HF の DDP オプション。 |
| `ddp_bucket_cap_mb` | `25` | config のみ | HF の DDP の勾配バケットの大きさ。 |

### 記録

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `use_wandb` | 環境変数 `USE_WANDB` | config + CLI | Weights & Biases に記録する。 |
| `wandb_project` | 環境変数 `WANDB_PROJECT`、無ければ `"bert-training"` | config + CLI | W&B のプロジェクト。 |
| `wandb_run_name` | 環境変数 `WANDB_RUN_NAME`、無ければ自動生成 | config + CLI | W&B の run 名。 |
| `wandb_entity` | 環境変数 `WANDB_ENTITY` | config + CLI | W&B の entity。 |
| `wandb_log_model` | 環境変数 `WANDB_LOG_MODEL` | config + CLI | 宣言はあるが読まれない。Trainer は `report_to="none"` で動く。 |

### 記録のみ

`run_manifest.json` に書くだけで、学習は読まない。

| キー | 既定値 | 設定元 | 説明 |
|---|---|---|---|
| `mlm_probability_effective` | 未設定 | config のみ | manifest に記録するマスク率。既定の collator は自分で 0.2 を入れる。config が `data_collator` を自前で渡すときは、ここに率を書いておく。 |
| `vocab_size` | `None` | config のみ | manifest に記録する語彙数。 |
| `degenerate_baseline` | `None` | config のみ | manifest に記録する基準の損失。 |
| `max_steps_source` | `"config-derived"` | config のみ | `max_steps` をどう決めたか。 |
| `_N_EPOCH` | `None` | config のみ | 予定エポック数。 |
| `actual_tokenizer` | `None` | config のみ | config が collator を自前で渡すとき、位置別の損失内訳のために `[MASK]` の id を引く内側のトークナイザ。 |

## その他のエントリポイント

Llama・RoBERTa・DNABERT-2・ESM-2・ChemBERTa-2。どれも
[config の索引](../../molcrawl/tasks/pretrain/configs/README.ja.md) に学習ジョブの記録が無い。
GPT-2 と同名のキー(Llama)や BERT と同名のキー(他の 4 つ)は同じ意味。違いはこの表の後に挙げる。

表の `—` はそのエントリポイントにキーが無いこと、ᶜ は config のみであることを表す。
DNABERT-2・ESM-2・ChemBERTa-2 は configurator が別実装なので、コマンドライン引数の扱いはそれぞれの
`configurator.py` を見る。

| キー | Llama | RoBERTa | DNABERT-2 | ESM-2 | ChemBERTa-2 |
|---|---|---|---|---|---|
| `model_size` | — | `None` | `None` | `None` | `None` |
| `n_layer` | `12` | — | — | — | — |
| `n_head` | `12` | — | — | — | — |
| `n_embd` | `768` | — | — | — | — |
| `block_size` | `1024` | — | — | — | — |
| `max_length` | — | `1024` | `512` | `1024` | `256` |
| `dropout` | `0.0` | — | — | — | — |
| `bias` | `False` | — | — | — | — |
| `meta_vocab_size` | 未設定 ᶜ | 未設定 ᶜ | 未設定 ᶜ | 未設定 ᶜ | `None` |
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
| `data_collator` | — | 未設定 ᶜ | 未設定 ᶜ | 未設定 ᶜ | — |
| `preprocess_function` | — | 未設定 ᶜ | 未設定 ᶜ | 未設定 ᶜ | `None` |
| `preprocess_num_proc` | — | `1` ᶜ | — | — | — |
| `use_custom_rna_dataset` | — | `False` | — | — | — |
| `use_custom_dataset_loader` | — | — | 未設定 ᶜ | 未設定 ᶜ | — |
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
| `dtype` | 対応していれば `"bfloat16"`、でなければ `"float16"` | — | — | — | — |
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
| `use_wandb` | 環境変数 | 環境変数 | 環境変数 | 環境変数 | 環境変数 |
| `wandb_project` | 環境変数 | 環境変数 | 環境変数 | 環境変数 | 環境変数 |
| `wandb_run_name` | 環境変数 | 環境変数 | 環境変数 | 環境変数 | — |
| `wandb_entity` | 環境変数 | 環境変数 | 環境変数 | 環境変数 | 環境変数 |
| `wandb_log_model` | 環境変数 | 環境変数 | 環境変数 | 環境変数 | — |

GPT-2 / BERT との違い:

- **既定値。** Llama は `early_stopping = False`・`save_hf_checkpoints = False`・
  `keep_legacy_ckpt = True` が既定で、GPT-2 はこの 3 つとも逆。他の 4 つは表のとおり
  学習率・step 数・バッチをそれぞれ独自に持つ。
- **`seed`。** 読むのは Llama だけ。RoBERTa・DNABERT-2・ESM-2・ChemBERTa-2 には `seed` キーが無く、
  `TrainingArguments` にも seed を渡さないので、HF の既定の 42 で走る。これらの config のうち
  `seed = 42` を書いている 18 本は、たまたまその既定値と一致しているだけで、別の値を書いても効かない。
- **`mlm_probability`**(ChemBERTa-2)はマスク率。他の MLM のエントリポイントは collator から取る。
- **`fp16`**(ESM-2・ChemBERTa-2)は fp16 の混合精度を有効にする。ESM-2 の既定は `bf16` の逆。
- **`use_custom_dataset_loader`**(DNABERT-2・ESM-2)はモダリティ専用のデータセットローダを選ぶ。
- **`wandb_log_model`** は、BERT と同じく RoBERTa・DNABERT-2・ESM-2 でも宣言はあるが読まれない。
