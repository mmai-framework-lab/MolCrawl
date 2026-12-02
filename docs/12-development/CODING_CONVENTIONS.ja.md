# コーディング規約

このリポジトリのコードの書き方。各規則に次のどちらかを付ける。

- **強制** — 破ると CI ジョブか pre-commit フックが失敗する。
- **慣習** — コードでは守られているが、ツールでは検査していない。

このページとコードが食い違うときは、動くのはコードの方。どちらかを同じ pull request で直し、
食い違いを残さない。

## 1. 整形と lint

**強制。** Ruff。設定は `pyproject.toml`。

| 項目 | 値 |
|---|---|
| 対象 | Python 3.9（`target-version = "py39"`） |
| 行長 | 128 |
| 規則 | `E`、`F`、`W`、`B` |
| 除外 | `E501`（行長）、`E721`、`B905` |

- CI（`.github/workflows/ruff.yml`）は `ruff check .` と `ruff check . --select F,E9` を順に
  走らせる。どちらの step も失敗が許されていないため、**指摘が 1 件でもあればジョブが落ちる**。
  commit の前に `ruff check .` を走らせる。
  （`.github/RUFF_SETUP.md` は 1 つ目の step を「警告のみ」と書いているが、実際は違う。）
- 使わない変数はループ変数も含めて `_` で始める（`B007`）。パターンは `pyproject.toml` の
  `lint.dummy-variable-rgx`。
- pre-commit（`.pre-commit-config.yaml`、`pre-commit install` で有効化）は `ruff --fix`、
  `ruff-format`、行末空白・ファイル末尾・LF の修正、追加ファイルの 10 MB 上限、秘密鍵の検出を行う。
- `.editorconfig`: UTF-8、LF、字下げは Python が 4 桁、JS / YAML / JSON / TOML が 2 桁。

## 2. 言語

**慣習。**

- コード・コメント・docstring・commit メッセージ・ドキュメントは英語。
- ドキュメントの日本語版は、拡張子の前に `.ja` を付けて英語版の隣に置く
  （`README_bert.md` と `README_bert.ja.md`）。英語版が正本。内容を変えたら `.ja.md` も同じ
  commit で直す。

## 3. モジュール名とパッケージ名

**慣習。** 名前は PEP 8 に従う（Ruff の `N` 規則は有効にしていないので、検査はされない）。

### 先頭の `_` は「このパッケージの内部用」

名前が `_` で始まるモジュールやディレクトリは、それを含むパッケージの中からしか import しない。
外から使われる前提を持たない。

| 形 | 意味 | 例 |
|---|---|---|
| `_name.py` | そのパッケージの入口や同じ階層のモジュールのための補助 | `molcrawl/models/bert/_early_stopping.py`、`_save_on_improve.py`、`_checkpoint_retention.py`（`bert/main.py` だけが import） |
| `_dir/` | 内部モジュールをまとめたディレクトリ。中のファイルには `_` を付けない | `molcrawl/models/_collators/`、`molcrawl/tasks/evaluation/_adapters/`、`_base/`、`_snapshot/` |
| `_` なし | 直接実行する入口、および他のパッケージや `scripts/` から import されるモジュール | `bert/main.py`、`gpt2/train.py`、`configurator.py`、`molcrawl/core/*`、`gpt2/model.py` |

- 「パッケージ」はディレクトリのこと。`molcrawl/models/_provenance.py` は `models/bert/` と
  `models/gpt2/` が共有しているが、どちらも `models/` の中なので内部用に当たる。
- テストは内部モジュールを import してよい。それで公開扱いにはならない。
- パッケージの外から import されるようになったら、同じ変更の中で `_` を外し、import 文も直す。

既知の例外（2026-12-02 時点、名前は未変更）:

| モジュール | 合わない理由 |
|---|---|
| `molcrawl/models/bert/_mlm_diagnostics.py` | `scripts/` の 4 本（`eval_mlm_checkpoint.py`、`eval_mlm_checkpoint_protein.py`、`mlm_lookup_baselines.py`、`score_genome_bert_final.py`）が import |
| `molcrawl/models/_representations.py` | `scripts/` の 3 本（`clinvar_linear_probe.py`、`compounds_downstream_eval.py`、`score_genome_gpt2_final.py`）が import |
| `molcrawl/tasks/evaluation/proteingym/masked_marginals.py` | 同じパッケージの `evaluator.py` しか使わないが `_` が無い |

### 学習の入口での `_` 付きグローバル変数

`bert/main.py` と `gpt2/train.py` の `config_keys` は、モジュール直下の名前のうち `_` で
**始まらず**、値が `int`・`float`・`bool`・`str` のものを集める。これが `config` になり、
run のログと記録に残る。`_` で始まるグローバル変数は作業用で、`config` に入らず記録もされない。

## 4. 学習の入口と config

印を付けたもの以外は**慣習**。

- config ファイルは Python で、`configurator.py` が入口のグローバル変数の中で実行する。
  **起動時に強制:** `--key=value` の上書きは入口で既に定義されているキーしか受け付けず、
  無ければ `Unknown config key` で止まる。型も既定値と一致が必要（既定値が `None` なら何でも可）。
- そのため新しい設定項目は、既定値と、何をする項目かのコメントを付けて入口で宣言する。記録に
  残したい項目は `None` 以外の `int` / `float` / `bool` / `str` を既定値にする（上の
  `config_keys` を参照）。「未設定」を表すときは `None` でなく `""` を使う。
- 新しい設定項目の既定値は、既存のどの run の挙動も変えない値にする。run の動きを変えるときは
  config ごとに有効にし、走行中の run の下で既定値を動かさない。
- seed: 新しい config は `seed = 42` を config に書く（コマンドラインで渡さない）。例外と
  格子の継ぎ足しは
  [`.claude/skills/config-seed-policy`](../../.claude/skills/config-seed-policy/SKILL.md) にある。
- パス: 追跡対象のソースにサーバーの絶対パスを書かない。起点は環境変数から読み、未設定なら
  はっきり失敗させる。詳細と、この規則ができた経緯は
  [`.claude/skills/portable-run-paths`](../../.claude/skills/portable-run-paths/SKILL.md) にある。

### コメントと docstring

**慣習。** コメントには、次の行が何をするかでなく、*なぜ*そうするかを書く。自明でない値や
挙動には、根拠になった測定（ジョブ ID、日付、測った run）を書く。書き方は
`molcrawl/models/bert/` のモジュール docstring を参照。

## 5. テスト

- 単体テストは `tests/unit/test_<topic>.py` に置き、pytest で走らせる。
  **強制:** CI（`.github/workflows/ci-tests.yml`）が `pytest tests/unit` を走らせる。
- **慣習。** リポジトリのファイルを読むテストは、自分のパスから場所を求める
  （例: `Path(__file__).resolve().parents[2]`）。作業ディレクトリや
  `git rev-parse --git-common-dir` からは求めない。worktree では common dir が main checkout
  側を指すので、そこから求めると修正前のファイルを読んでしまう。
- **慣習。** 確認や検証のためのスクリプトは、作業用ディレクトリに置き捨てず commit する
  （`tests/` か `scripts/`）。中に絶対パス・利用者名・アカウント名を書かない。

## 6. commit メッセージ

**慣習。**

```
type(scope): summary in English, lower case
```

- `type`: `feat`、`fix`、`docs`、`test`、`style`、`chore`、`perf`、`ci`、`refactor`。
- `scope`: モダリティ（`compounds`、`genome`、`molnl`、`protein`、`rna`）か部品（`bert`、
  `gpt2`、`workflows`、`scripts`、`tests` など）。
- summary には挙動として何が変わるかを書く。例:
  `fix(bert): decide early stopping when eval_loss_mask is logged`。
