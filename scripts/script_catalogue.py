"""Write the catalogue of scripts (``scripts/README.md`` and ``README.ja.md``), and check it is complete.

``scripts/script_catalogue.tsv`` holds the text: one row per script or group of scripts
that belong together, as ``files <TAB> English <TAB> Japanese``. A line starting with
``# `` opens a section. File names may use shell braces (``a-{small,large}.sh``), which
must expand to files that exist.

To add a script, add its row to the TSV and run this again:

    python scripts/script_catalogue.py            # write both README files
    python scripts/script_catalogue.py --check    # write nothing; non-zero if a script is
                                                  # missing, listed twice, or a README is stale

It reads file names, the scripts' text and git history only, so it needs no GPU and no
package outside the standard library.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import functools
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/script_catalogue.tsv"
DIRS = ["scripts", "workflows", "misc"]
SUFFIXES = {".py", ".sh", ".sbatch", ".slurm"}
OLD_MACHINE_PATH = "/lustre/home/"
# These submit whatever they are given, so they have no plan of their own to print.
WRAPPERS = {"workflows/sbatch-watched.sh", "workflows/slurm_submit.sh"}

TEXT = {
    "en": {
        "out": "README.md",
        "head": """# Script catalogue

[日本語](README.ja.md)

What each script under `scripts/`, `workflows/` and `misc/` is for. {n} files, in {rows} rows.

**Generated** from [`script_catalogue.tsv`](script_catalogue.tsv) by `python scripts/script_catalogue.py`;
edit the TSV, not this file. `--check` reports any script that is missing from it.

- `scripts/` holds the programs: they derive, check, measure, tabulate and draw.
- `workflows/` holds what is submitted or run from a shell: `.sbatch` files are Slurm jobs, `submit-*.sh`
  submit many jobs at once, and the numbered `0x-*.sh` are the original step-by-step scripts.
- A program and the job that runs it share a row. Training itself is in
  `molcrawl/models/<model>/` (`train.py` for GPT-2 and Llama, `main.py` for the others), which the training jobs call.
- Pretraining configs have [their own index](../molcrawl/tasks/pretrain/configs/README.md).
""",
        "start": "## Where to start",
        "start_cols": "| To do this | Use |\n|---|---|",
        "terms": """## Words used below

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
""",
        "toc": "## Sections",
        "cols": "| Script | What it does | Added |\n|---|---|---|",
        "submit": """## Submitters and their dry-run switch

Some of these scripts submit jobs as soon as they are run, others only print the plan. The switch between the
two is not the same everywhere, so check this table before running one.
""",
        "submit_cols": "| Behavior | Scripts |\n|---|---|",
        "modes": {
            "submit": "**Prints only.** `SUBMIT=1` submits.",
            "dry_no": "**Prints only.** `DRY_RUN=no` submits.",
            "dry_guarded": "**Submits.** `DRY=1` prints only. Stops if `DRY_RUN` is set by mistake.",
            "dry": "**Submits.** `DRY=1` prints only. `DRY_RUN=1` is ignored and the jobs are submitted.",
            "dry_run": "**Submits.** `DRY_RUN=1` prints only. `DRY=1` is ignored and the jobs are submitted.",
            "argument": "**Submits.** The argument `--dry-run` prints only.",
            "none": "**Submits.** There is no way to print only.",
        },
        "all": "{n} files",
    },
    "ja": {
        "out": "README.ja.md",
        "head": """# スクリプト目録

[English](README.md)

`scripts/`・`workflows/`・`misc/` にある各スクリプトの担当の一覧。{n} ファイルを {rows} 行に収録。

**自動生成。** [`script_catalogue.tsv`](script_catalogue.tsv) から `python scripts/script_catalogue.py` で作成する。
このファイルではなく TSV を編集すること。`--check` で、載っていないスクリプトを検出できる。

- `scripts/` はプログラム本体。条件の導出、検査、測定、集計、作図を行う。
- `workflows/` は投入またはシェルから実行するもの。`.sbatch` は Slurm ジョブ、`submit-*.sh` は多数のジョブの一括投入、
  番号つきの `0x-*.sh` は初期からの手順別スクリプト。
- プログラムと、それを実行するジョブは同じ行に記載。学習の本体は `molcrawl/models/<モデル>/` にあり
  （GPT-2 と Llama は `train.py`、ほかは `main.py`）、学習用のジョブがこれを呼び出す。
- 事前学習の config には[専用の索引](../molcrawl/tasks/pretrain/configs/README.ja.md)がある。
""",
        "start": "## 目的から探す",
        "start_cols": "| やりたいこと | 使うもの |\n|---|---|",
        "terms": """## 用語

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
""",
        "toc": "## 分類",
        "cols": "| スクリプト | 担当 | 追加日 |\n|---|---|---|",
        "submit": """## 投入スクリプトと空撃ちの指定

実行するとすぐにジョブを投入するものと、計画を表示するだけのものがある。切り替え方が揃っていないため、
実行する前にこの表で確認すること。
""",
        "submit_cols": "| 動作 | スクリプト |\n|---|---|",
        "modes": {
            "submit": "**表示のみ。** `SUBMIT=1` で投入",
            "dry_no": "**表示のみ。** `DRY_RUN=no` で投入",
            "dry_guarded": "**投入する。** `DRY=1` で表示のみ。誤って `DRY_RUN` を指定すると停止",
            "dry": "**投入する。** `DRY=1` で表示のみ。`DRY_RUN=1` は無視され、投入される",
            "dry_run": "**投入する。** `DRY_RUN=1` で表示のみ。`DRY=1` は無視され、投入される",
            "argument": "**投入する。** 引数 `--dry-run` で表示のみ",
            "none": "**投入する。** 表示のみにする方法なし",
        },
        "all": "{n} ファイル",
    },
}

# (English, Japanese, files): the few entries most people are looking for.
START = [
    ("Train one BERT run", "BERT を 1 本学習", "workflows/bert-grid.sbatch"),
    (
        "Train one GPT-2 run: compounds, rna, protein",
        "GPT-2 を 1 本学習: compounds・rna・protein",
        "workflows/compounds-gpt2-grid.sbatch workflows/rna-gpt2-grid.sbatch workflows/protein-gpt2-grid.sbatch",
    ),
    (
        "Train one GPT-2 run: molnl (learning-rate grid, batch-size grid)",
        "GPT-2 を 1 本学習: molnl（学習率の Grid・バッチサイズ Grid）",
        "workflows/molnl-gpt2-grid.sbatch workflows/molnl-batch-sweep-gpt2.sbatch",
    ),
    (
        "Train one genome run (BERT, GPT-2)",
        "genome を 1 本学習（BERT・GPT-2）",
        "workflows/genome-bert-train.sbatch workflows/genome-gpt2-train.sbatch",
    ),
    (
        "Submit a batch-size grid",
        "バッチサイズ Grid を投入",
        "workflows/submit-compounds-batch-sweep.sh workflows/submit-molnl-batch-sweep.sh "
        "workflows/submit-protein-batch-sweep.sh workflows/submit-rna-batch-sweep.sh",
    ),
    (
        "Submit any job and have a failure recorded",
        "任意のジョブを投入し、失敗を記録",
        "workflows/sbatch-watched.sh",
    ),
    ("See how submitted jobs ended", "投入したジョブの結果を確認", "scripts/check_job_outcomes.py"),
    ("List every training run", "学習 run を一覧化", "scripts/run_inventory_scan.py"),
    ("Find which config was launched when", "どの config をいつ投入したかを確認", "scripts/pretrain_config_index.py"),
    ("Check the seeds before a launch", "投入前に seed を検査", "scripts/check_seed_declarations.py"),
    ("Run the unit tests", "単体テストを実行", "workflows/unit-tests.sbatch"),
]


def expand(pattern: str) -> list[str]:
    """Expand ``{a,b}`` the way a shell does."""
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    return [x for part in m[1].split(",") for x in expand(pattern[: m.start()] + part + pattern[m.end() :])]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def scripts_on_disk() -> set[str]:
    """Tracked files, and new ones not yet added, that still exist."""
    names = git("ls-files", "-co", "--exclude-standard", "--", *DIRS).splitlines()
    return {n for n in names if Path(n).suffix in SUFFIXES and (ROOT / n).exists()}


def added_dates() -> dict[str, str]:
    dates: dict[str, str] = {}
    day = ""
    # Newest first, so the last write for a name is its first appearance.
    for line in git("log", "--diff-filter=AR", "--name-only", "--format=@%ad", "--date=short", "--", *DIRS).splitlines():
        if line.startswith("@"):
            day = line[1:]
        elif line:
            dates[line] = day
    return dates


def read_source() -> list[tuple[str, str, str, list[tuple[list[str], str, str]]]]:
    sections: list = []
    for i, line in enumerate(SOURCE.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 3 or not all(p.strip() for p in parts):
            sys.exit(f"{SOURCE.name}:{i}: expected 3 non-empty tab-separated fields")
        if line.startswith("# "):
            sections.append((parts[0][2:], parts[1], parts[2], []))
        else:
            sections[-1][3].append((parts[0].split(), parts[1], parts[2]))
    return sections


def problems(sections: list, files: set[str]) -> list[str]:
    seen = collections.Counter(f for s in sections for pats, _, _ in s[3] for p in pats for f in expand(p))
    out = [f"not in the catalogue: {f}" for f in sorted(files - set(seen))]
    out += [f"in the catalogue but not on disk: {f}" for f in sorted(set(seen) - files)]
    out += [f"listed {n} times: {f}" for f, n in sorted(seen.items()) if n > 1]
    return out


@functools.lru_cache(maxsize=None)
def source_text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8", errors="replace")


def uses_old_path(name: str) -> bool:
    lines = source_text(name).splitlines()
    return any(OLD_MACHINE_PATH in ln for ln in lines if not ln.lstrip().startswith("#") or ln.startswith("#SBATCH"))


def cell(pattern: str, lang: dict) -> str:
    names = expand(pattern)
    mark = " †" if any(uses_old_path(n) for n in names) else ""
    short = pattern.split("/", 1)[1] if pattern.startswith("scripts/") else pattern
    if len(names) == 1:
        href = short if pattern.startswith("scripts/") else f"../{pattern}"
        return f"[`{short}`]({href}){mark}"
    return f"`{short}` ({lang['all'].format(n=len(names))}){mark}"


def submit_mode(text: str) -> str | None:
    """How a shell script that calls sbatch behaves, read from its code; None if it submits nothing."""
    code = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    if not re.search(r"(?<![.\w])sbatch\b(?!-)", code) and "sbatch-watched.sh" not in code:
        return None
    if re.search(r'"\$\{SUBMIT(:-0)?\}" = "1"', code):
        return "submit"
    if '"${DRY_RUN:-yes}"' in code:
        return "dry_no"
    if '"--dry-run"' in code:
        return "argument"
    if re.search(r"\$\{DRY_RUN\b", code):
        return "dry_run"
    if re.search(r"\$\{DRY\b", code):
        # These list every variable whose name starts with DRY, and stop on one they do not read.
        return "dry_guarded" if "compgen -v" in code else "dry"
    return "none"


def submitters(files: set[str], lang: dict) -> list[str]:
    modes = collections.defaultdict(list)
    for name in sorted(files):
        if name.endswith(".sh") and name not in WRAPPERS:
            mode = submit_mode(source_text(name))
            if mode:
                modes[mode].append(name)
    return [f"| {text} | {'<br>'.join(cell(n, lang) for n in modes[m])} |" for m, text in lang["modes"].items() if modes[m]]


def render(code: str, sections: list, files: set[str], dates: dict[str, str]) -> str:
    lang = TEXT[code]
    pick = 0 if code == "en" else 1
    today = dt.date.today().isoformat()
    out = [lang["head"].format(n=len(files), rows=sum(len(s[3]) for s in sections))]
    out += [lang["start"], "", lang["start_cols"]]
    out += [f"| {row[pick]} | {'<br>'.join(cell(f, lang) for f in row[2].split())} |" for row in START]
    out += ["", lang["terms"], lang["toc"], ""]
    for sid, *titles, rows in sections:
        n = sum(len(expand(p)) for pats, _, _ in rows for p in pats)
        out.append(f"- [{titles[pick]}](#{sid}) ({lang['all'].format(n=n)})")
    out += ["", lang["submit"], lang["submit_cols"], *submitters(files, lang), ""]
    for sid, *titles, rows in sections:
        out += [f'<a id="{sid}"></a>', "", f"## {titles[pick]}", "", lang["cols"]]
        for pats, *texts in rows:
            day = min(dates.get(f, today) for p in pats for f in expand(p))
            out.append(f"| {'<br>'.join(cell(p, lang) for p in pats)} | {texts[pick]} | {day} |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="write nothing; fail if incomplete or stale")
    args = ap.parse_args()

    files = scripts_on_disk()
    sections = read_source()
    bad = problems(sections, files)
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 1
    dates = added_dates()
    # Each read waits on the shared filesystem, so fill the cache in parallel.
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        list(pool.map(source_text, files))
    for code, lang in TEXT.items():
        path = ROOT / "scripts" / lang["out"]
        text = render(code, sections, files, dates)
        if not args.check:
            path.write_text(text, encoding="utf-8")
        elif not path.exists() or path.read_text(encoding="utf-8") != text:
            print(f"stale: {path.relative_to(ROOT)}; rerun scripts/script_catalogue.py", file=sys.stderr)
            return 1
    print(f"{len(files)} scripts, all listed once")
    return 0


if __name__ == "__main__":
    sys.exit(main())
