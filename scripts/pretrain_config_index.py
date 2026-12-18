"""Write the index of pretraining configs: which config was launched on which day, as what.

The configs under ``molcrawl/tasks/pretrain/configs/`` carry no record of whether or when
they were run. That record exists in two places outside the tree, and this script joins
them:

- Slurm accounting (``sacct --json``): one entry per job, with its submit time, its
  run time, its GPU count, its submit command line and the path of its stdout log.
- The job's stdout log: both entry points print ``Overriding config with <path>`` when
  they load a config (``configurator.py`` for GPT-2, ``models/bert/main.py`` for BERT),
  and the BERT grid scripts print ``config: <path>``. That line is what says the job
  actually trained with the config, so it is read first. The submit line is used only
  when the log is gone (a removed worktree) or the job never started.

The description of each config is the first line of its own header comment or
docstring, so the index says what the file says about itself and nothing more.

Output:

- ``--out`` / ``--out-ja``: the Markdown index (``molcrawl/tasks/pretrain/configs/README.md``)
  and its Japanese version (``README.ja.md``), written from the same data in one run. It holds
  dates, job counts and GPU-hours only -- no paths, user or account names.
- ``--jobs-tsv`` (optional): one row per job x config, with job IDs and names, for
  tracing a row of the index back to its jobs. Write it outside the checkout.

Run it on a compute node, not the login node; see ``workflows/pretrain-config-index.sbatch``.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR_REL = "molcrawl/tasks/pretrain/configs"
MODALITIES = ["compounds", "genome_sequence", "molecule_nat_lang", "protein_sequence", "rna"]
JST = dt.timezone(dt.timedelta(hours=9))

# Job scripts that load a config without training on it: re-evaluation, floors and
# baselines, audits and checks. Their jobs are counted under "Other uses", not as
# launches. Jobs run through ``sbatch --wrap`` and jobs that name more than one config
# (formatting and audit passes over the tree) are counted there as well.
NOT_TRAINING_SCRIPTS = {
    "bert-eval-only.sbatch",
    "bert-prepare-tokenizer.sbatch",
    "check-tokenizer-save-race.sbatch",
    "eval-subset-head-vs-random.sbatch",
    "genome-sepaudit.sbatch",
    "launcher_pathcheck.sbatch",
    "lr-schedule-end-table.sbatch",
    "mlm-baselines-by-config.sbatch",
    "mlm-baselines.sbatch",
    "molnl-floor-provenance.sbatch",
    "rna-revalidate-gpt2.sbatch",
    "run-unit-tests.sbatch",
    "scan-packing-boundary.sbatch",
}
SCRIPT = re.compile(r"([\w./-]+\.(?:sbatch|sh))\b")

_MOD = "|".join(MODALITIES)
# A config named anywhere: submit line fallback.
CONFIG_ANY = re.compile(r"configs/(" + _MOD + r")/([A-Za-z0-9_.\-]+?\.py)")
# A config the job actually loaded: the entry points' own lines.
CONFIG_LOADED = re.compile(
    rb"(?:Overriding config with|config:)\s+\S*?configs/(" + _MOD.encode() + rb")/([A-Za-z0-9_.\-]+?\.py)"
)


def describe(path: Path) -> str:
    """First line of the header comment or module docstring, '' if there is none."""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#!") or s.startswith("# -*-"):
            continue
        if s.startswith("#"):
            return s.lstrip("#").strip()
        for q in ('"""', "'''"):
            if s.startswith(q):
                body = s[3:].split(q)[0].strip()
                return body
        return ""
    return ""


def git_added_dates(repo: Path) -> dict[str, str]:
    """Date each config path first appeared in history (renames count as a new file)."""
    out = subprocess.run(
        ["git", "log", "--no-renames", "--diff-filter=A", "--format=@%ad", "--date=short", "--name-only", "--", CONFIG_DIR_REL],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    added: dict[str, str] = {}
    date = ""
    for line in out.splitlines():
        if line.startswith("@"):
            date = line[1:]
        elif line.strip():
            added[line.strip()] = date  # log is newest first, so the oldest wins
    return added


def gpu_count(job: dict) -> int:
    for t in job.get("tres", {}).get("allocated", []) or []:
        if t.get("type") == "gres" and t.get("name") == "gpu":
            return int(t.get("count") or 0)
    return 0


def configs_of(job: dict) -> tuple[set[tuple[str, str]], str]:
    log = job.get("stdout_expanded") or ""
    if log and os.path.isfile(log):
        try:
            data = Path(log).read_bytes()
        except OSError:
            data = b""
        found = {(m.decode(), n.decode()) for m, n in CONFIG_LOADED.findall(data)}
        if found:
            return found, "log"
    found = set(CONFIG_ANY.findall(job.get("submit_line") or ""))
    return found, "submit_line" if found else ""


def is_training(job: dict, n_configs: int) -> bool:
    line = job.get("submit_line") or ""
    if n_configs != 1 or "--wrap" in line:
        return False
    scripts = SCRIPT.findall(line)
    return bool(scripts) and scripts[-1].rsplit("/", 1)[-1] not in NOT_TRAINING_SCRIPTS


def jst(epoch: int) -> dt.datetime:
    return dt.datetime.fromtimestamp(epoch, JST)


def fmt_dates(dates: list[dt.date], days_fmt: str = "{n} days") -> str:
    days = sorted(set(dates))
    if not days:
        return ""
    if len(days) <= 3:
        return ", ".join(d.isoformat() for d in days)
    return f"{days[0].isoformat()} … {days[-1].isoformat()} ({days_fmt.format(n=len(days))})"


TEXT = {
    "en": {
        "lang_link": "[日本語](README.ja.md)",
        "title": "Pretraining config index",
        "intro": [
            "Which config under this directory was launched on which day, and what it is.",
            "",
            "**Generated** by `scripts/pretrain_config_index.py` (run through",
            "`workflows/pretrain-config-index.sbatch`); do not edit by hand -- rerun it.",
            "",
            "How each column is obtained:",
            "",
            "- **Description**: the first line of the config's own header comment or docstring.",
            "- **Added**: the date the file first appeared in git history (a renamed file counts from its rename).",
            "- **Launched on**: the Slurm submit dates (JST) of the jobs that loaded the config. A job counts",
            "  when its stdout log has the entry point's `Overriding config with <config>` (or the grid",
            "  scripts' `config: <config>`) line; when the log no longer exists, the config path in the",
            "  job's submit line is used instead. Resubmitted segments of one run each count, so one run",
            "  can span several dates. Four dates or more are written as first … last (number of days).",
            "- **Jobs**: training jobs that ran / training jobs submitted (a job cancelled while pending did not run).",
            "- **GPU-h**: elapsed time x allocated GPUs, summed over the training jobs.",
            "- **Other uses**: jobs that loaded the config without training on it -- re-evaluation, loss floors",
            "  and baselines, audits, formatting passes. They are not counted in the three columns before it.",
            "",
            "One row is one file, not one run. Runs that share a config and differ only by what the job",
            "script passes on top of it (genome's species subsets and seeds, for example) are counted",
            "together in that row; the job names in the per-job TSV tell them apart.",
            "",
            "**How a config gets added.** A config of a sweep is not written by hand and not copied from",
            "its neighbour. The script that owns the sweep derives it from the rule the directive fixes:",
            "for the rna batch-size grid that is `scripts/rna_batch_sweep_configs.py`, whose",
            "`--only-missing` writes only the files that are absent and leaves every file that already",
            "exists exactly as it is, so an arm in flight cannot have its config rewritten underneath it.",
            "One file is one arm, and the file name carries the batch and the learning rate it was derived",
            "for. A config added that way shows up here the next time this index is rebuilt: its **Added**",
            "date comes from git, and **Launched on** stays empty until a job loads it. Nine such files",
            "entered the rna grid on 2026-12-16 and were submitted the same day.",
        ],
        "covered": "Accounting covered: jobs submitted {a} to {b} by the account that ran this project's production. "
        "Runs launched from other accounts or before that period are not here; a config with an empty "
        "**Launched on** has no job in that record, which does not prove it was never run.",
        "snapshot": "Snapshot: {d}. Training jobs matched: {log} from the log, {sub} from the submit line only; {oth} other jobs.",
        "summary": "Summary",
        "summary_head": "| Modality | Configs | Trained on | No training job in the record | GPU-h |",
        "order": "Ordered by first launch; configs with no training job in the record come last.",
        "table_head": "| Config | Description | Added | Launched on | Jobs | GPU-h | Other uses |",
        "gone": "Launched configs no longer in the tree",
        "gone_note": "Loaded by a job in the record but since renamed or removed.",
        "gone_head": "| Config | Launched on | Jobs | GPU-h |",
        "days": "{n} days",
    },
    "ja": {
        "lang_link": "[English](README.md)",
        "title": "事前学習 config の索引",
        "intro": [
            "このディレクトリの config を、いつ投入したか・何の config か の一覧。",
            "",
            "`scripts/pretrain_config_index.py` が書き出したもの(`workflows/pretrain-config-index.sbatch` 経由で実行)。",
            "手で編集せず、作り直す。英語版 [README.md](README.md) と同じ実行で同時に書き出す。",
            "",
            "各列の出どころ:",
            "",
            "- **説明**: config 自身の先頭のコメントまたは docstring の 1 行目(原文のまま英語)。",
            "- **追加日**: そのファイルが git の履歴に初めて現れた日(改名したファイルは改名した日)。",
            "- **投入日**: その config を読み込んだジョブの Slurm 投入日(日本時間)。ジョブの stdout ログに",
            "  エントリポイントの `Overriding config with <config>` 行(格子スクリプトでは `config: <config>` 行)が",
            "  あれば数える。ログが残っていないジョブは、投入コマンドに書かれた config パスで代える。",
            "  1 本の run を区間に分けて投入し直した場合はその区間ごとに数えるので、1 本の run が複数の日にまたがる。",
            "  4 日以上にまたがるものは「最初の日 … 最後の日(日数)」と書く。",
            "- **ジョブ数**: 走った学習ジョブ数 / 投入した学習ジョブ数(待機中に取り消したジョブは走っていない)。",
            "- **GPU-h**: 学習ジョブの経過時間 × 割り当て GPU 数 の合計。",
            "- **他の用途**: config を読み込んだが学習はしていないジョブの数(再評価、損失の床・基準値の計測、",
            "  監査、整形)。左の 3 列には含めない。",
            "",
            "1 行は 1 ファイルであり、1 本の run ではない。同じ config を使い、ジョブスクリプトが上から渡す値",
            "(genome の生物種 subset や seed など)だけが違う run は、同じ行にまとめて数える。",
            "run ごとの内訳はジョブ単位の TSV のジョブ名で見分ける。",
            "",
            "**config の足し方。** 走査の config は手で書かず、隣のファイルを写しもしない。その走査を持つ",
            "スクリプトが、指示書の決めた規則から導いて書き出す。rna のバッチサイズ Grid では",
            "`scripts/rna_batch_sweep_configs.py` がそれにあたる。`--only-missing` を付けると、無いファイルだけを",
            "書き、既にあるファイルには一切触れない。走行中の arm の config が足元で書き換わらないようにするため",
            "である。1 ファイルが 1 arm で、ファイル名はその arm のバッチサイズと学習率を持つ。この手順で足した",
            "config は、次にこの索引を作り直したときに現れる。**追加日** は git から取り、**投入日** は",
            "ジョブがその config を読み込むまで空欄のままである。rna の Grid には 2026-12-16 にこの形で 9 ファイルが",
            "入り、同じ日に投入された。",
        ],
        "covered": "対象の記録: 本プロジェクトの本番を走らせたアカウントが {a} から {b} までに投入したジョブ。"
        "他のアカウントから投入した run と、この期間より前の run は含まない。"
        "**投入日** が空欄の config はこの記録にジョブが無いだけで、一度も走っていないことの証明ではない。",
        "snapshot": "作成日: {d}。学習ジョブの判定元: ログ {log} 本、投入コマンドのみ {sub} 本。学習以外のジョブ {oth} 本。",
        "summary": "概要",
        "summary_head": "| モダリティ | config 数 | 学習の記録あり | 学習の記録なし | GPU-h |",
        "order": "最初の投入日の順。学習の記録が無い config は末尾。",
        "table_head": "| config | 説明 | 追加日 | 投入日 | ジョブ数 | GPU-h | 他の用途 |",
        "gone": "改名・削除された config",
        "gone_note": "記録上は学習ジョブが読み込んだが、その後に改名または削除されて今のツリーに無い config。",
        "gone_head": "| config | 投入日 | ジョブ数 | GPU-h |",
        "days": "{n} 日",
    },
}


def render(t: dict, tree, per, other, added, sources, period, gone) -> str:
    lines = [f"# {t['title']}", "", t["lang_link"], "", *t["intro"], ""]
    if period:
        lines += [
            t["covered"].format(a=period[0].isoformat(), b=period[1].isoformat()),
            "",
            t["snapshot"].format(
                d=dt.datetime.now(JST).strftime("%Y-%m-%d"),
                log=sources["log"],
                sub=sources["submit_line"],
                oth=sources["other"],
            ),
            "",
        ]

    lines += [f"## {t['summary']}", "", t["summary_head"], "|---|---:|---:|---:|---:|"]
    for m in MODALITIES:
        keys = [k for k in tree if k[0] == m]
        launched = [k for k in keys if per.get(k)]
        gh = sum(r["gpu_h"] for k in keys for r in per.get(k, []))
        lines.append(f"| [{m}](#{m}) | {len(keys)} | {len(launched)} | {len(keys) - len(launched)} | {gh:,.0f} |")
    lines.append("")

    def order(k):
        rows = per.get(k)
        first = min(r["submit"] for r in rows) if rows else dt.datetime.max.replace(tzinfo=JST)
        return (not rows, first, k[1])

    for m in MODALITIES:
        keys = [k for k in tree if k[0] == m]
        lines += [f"## {m}", "", t["order"], "", t["table_head"], "|---|---|---|---|---:|---:|---:|"]
        for k in sorted(keys, key=order):
            rows = per.get(k, [])
            rel = f"{m}/{k[1]}"
            desc = describe(tree[k]).replace("|", "\\|")
            jobs_col = f"{sum(r['ran'] for r in rows)} / {len(rows)}" if rows else ""
            gh_col = f"{sum(r['gpu_h'] for r in rows):,.1f}" if rows else ""
            lines.append(
                f"| [`{k[1]}`]({rel}) | {desc} | {added.get(f'{CONFIG_DIR_REL}/{rel}', '')} | "
                f"{fmt_dates([r['submit'].date() for r in rows], t['days'])} | {jobs_col} | {gh_col} | {other.get(k, '') or ''} |"
            )
        lines.append("")

    if gone:
        lines += [f"## {t['gone']}", "", t["gone_note"], "", t["gone_head"], "|---|---|---:|---:|"]
        for k in gone:
            rows = per[k]
            lines.append(
                f"| `{k[0]}/{k[1]}` | {fmt_dates([r['submit'].date() for r in rows], t['days'])} | "
                f"{sum(r['ran'] for r in rows)} / {len(rows)} | {sum(r['gpu_h'] for r in rows):,.1f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sacct-json", required=True, help="output of sacct -X --json over the period to index")
    ap.add_argument("--out", default=str(REPO_ROOT / CONFIG_DIR_REL / "README.md"))
    ap.add_argument("--out-ja", default=str(REPO_ROOT / CONFIG_DIR_REL / "README.ja.md"), help="Japanese version; '' to skip")
    ap.add_argument("--jobs-tsv", default="", help="per-job rows; write outside the checkout")
    args = ap.parse_args()

    jobs = json.load(open(args.sacct_json))["jobs"]
    cfg_root = REPO_ROOT / CONFIG_DIR_REL
    tree = {
        (p.parent.name, p.name): p for m in MODALITIES for p in sorted((cfg_root / m).glob("*.py")) if p.name != "__init__.py"
    }
    added = git_added_dates(REPO_ROOT)

    per = collections.defaultdict(list)  # (modality, name) -> [row], training jobs
    other = collections.Counter()  # (modality, name) -> jobs that loaded it without training
    sources = collections.Counter()
    tsv_rows = []
    for j in jobs:
        found, src = configs_of(j)
        if not found:
            continue
        training = is_training(j, len(found))
        sources[src if training else "other"] += 1
        t = j["time"]
        ran = bool(t.get("start")) and int(t.get("elapsed") or 0) > 0
        gpu_h = int(t.get("elapsed") or 0) * gpu_count(j) / 3600.0
        state = ",".join(j["state"]["current"])
        sub = jst(int(t["submission"]))
        for key in sorted(found):
            if training:
                per[key].append({"submit": sub, "ran": ran, "gpu_h": gpu_h, "state": state})
            else:
                other[key] += 1
            tsv_rows.append(
                [
                    key[0],
                    key[1],
                    str(j["job_id"]),
                    j["name"],
                    sub.strftime("%Y-%m-%d %H:%M"),
                    state,
                    str(int(t.get("elapsed") or 0)),
                    str(gpu_count(j)),
                    src,
                    "training" if training else "other",
                ]
            )
    dates_of_jobs = [jst(int(j["time"]["submission"])).date() for j in jobs]
    period = (min(dates_of_jobs), max(dates_of_jobs)) if dates_of_jobs else None
    gone = sorted(k for k in per if per[k] and k not in tree)
    for lang, out in (("en", args.out), ("ja", args.out_ja)):
        if not out:
            continue
        text = render(TEXT[lang], tree, per, other, added, sources, period, gone)
        Path(out).write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    print(f"{len(tree)} configs, {sum(1 for k in tree if per.get(k))} trained on, {len(gone)} gone")

    if args.jobs_tsv:
        with open(args.jobs_tsv, "w", encoding="utf-8") as f:
            f.write("modality\tconfig\tjob_id\tjob_name\tsubmit_jst\tstate\telapsed_s\tgpus\tmatched_by\tuse\n")
            for r in sorted(tsv_rows, key=lambda r: (r[0], r[1], r[4])):
                f.write("\t".join(r) + "\n")
        print(f"wrote {args.jobs_tsv}: {len(tsv_rows)} rows")


if __name__ == "__main__":
    main()
