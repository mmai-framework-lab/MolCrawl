# Coding Conventions

How code in this repository is written. Each rule is marked as one of:

- **Enforced** — a CI job or pre-commit hook fails when it is broken.
- **Convention** — followed in the code, not checked by any tool.

When this page and the code disagree, the code is what runs. Fix one or the other in
the same pull request rather than leaving the two apart.

## 1. Formatting and lint

**Enforced.** Ruff, configured in `pyproject.toml`:

| Setting | Value |
|---|---|
| Target | Python 3.9 (`target-version = "py39"`) |
| Line length | 128 |
| Rules | `E`, `F`, `W`, `B` |
| Ignored | `E501` (line length), `E721`, `B905` |

- CI (`.github/workflows/ruff.yml`) runs `ruff check .` and then
  `ruff check . --select F,E9`. Neither step is allowed to fail, so **any finding fails
  the job**. Run `ruff check .` before committing.
  (`.github/RUFF_SETUP.md` describes the first step as warning-only; it is not.)
- Unused variables, loop variables included, start with `_` (`B007`). The pattern is
  `lint.dummy-variable-rgx` in `pyproject.toml`.
- pre-commit (`.pre-commit-config.yaml`; install with `pre-commit install`) runs
  `ruff --fix`, `ruff-format`, trailing-whitespace / end-of-file / LF fixes, a 10 MB
  limit on added files, and private-key detection.
- `.editorconfig`: UTF-8, LF, 4-space indent for Python, 2 for JS / YAML / JSON / TOML.

## 2. Language

**Convention.**

- Code, comments, docstrings, commit messages and documentation are in English.
- A Japanese version of a document sits next to it with `.ja` before the extension:
  `README_bert.md` and `README_bert.ja.md`. The English file is the primary one; when
  its content changes, update the `.ja.md` in the same commit.

## 3. Module and package names

**Convention.** Follow PEP 8 for names (Ruff's `N` rules are not enabled, so nothing
checks this).

### A leading underscore means "internal to this package"

A module or directory whose name starts with `_` is imported only from inside the
package that contains it. Nothing outside builds on it.

| Form | Meaning | Examples |
|---|---|---|
| `_name.py` | Helper for its package's entry point or sibling modules | `molcrawl/models/bert/_early_stopping.py`, `_save_on_improve.py`, `_checkpoint_retention.py` — imported only by `bert/main.py` |
| `_dir/` | A directory of internal modules; the files inside need no underscore of their own | `molcrawl/models/_collators/`, `molcrawl/tasks/evaluation/_adapters/`, `_base/`, `_snapshot/` |
| no underscore | Entry points that are run directly, and modules that other packages or `scripts/` import | `bert/main.py`, `gpt2/train.py`, `configurator.py`; `molcrawl/core/*`, `gpt2/model.py` |

- "Package" means the directory: `molcrawl/models/_provenance.py` is shared by
  `models/bert/` and `models/gpt2/`, both inside `models/`, so it is internal.
- Tests may import internal modules. That does not make them public.
- When a module gains an importer outside its package, drop the underscore in the same
  change and update the imports.

Known exceptions, as of 2026-12-02 (not yet renamed):

| Module | Why it does not fit |
|---|---|
| `molcrawl/models/bert/_mlm_diagnostics.py` | Imported by 4 files in `scripts/` (`eval_mlm_checkpoint.py`, `eval_mlm_checkpoint_protein.py`, `mlm_lookup_baselines.py`, `score_genome_bert_final.py`) |
| `molcrawl/models/_representations.py` | Imported by 3 files in `scripts/` (`clinvar_linear_probe.py`, `compounds_downstream_eval.py`, `score_genome_gpt2_final.py`) |
| `molcrawl/tasks/evaluation/proteingym/masked_marginals.py` | Used only by `evaluator.py` in the same package, but has no underscore |

### Underscored globals in training entry points

In `bert/main.py` and `gpt2/train.py`, `config_keys` collects the module-level names
that do **not** start with `_` and hold an `int`, `float`, `bool` or `str`. Those
make up `config`, which the run logs and records. A global starting with `_` is a
working variable: it is left out of `config` and is not recorded.

## 4. Training entry points and configs

**Convention**, except where marked.

- A config file is Python that `configurator.py` executes into the entry point's
  globals. **Enforced at launch:** a `--key=value` override must name a key that the
  entry point already defines, or the run stops with `Unknown config key`. The type
  must match the default, except that a `None` default accepts any type.
- A new option is therefore declared in the entry point with a default and a comment
  saying what it does. Give it a non-`None` `int` / `float` / `bool` / `str` default
  if it should be recorded (see `config_keys` above); for "not set", use `""` rather
  than `None`.
- The default of a new option is the value that leaves every existing run's behaviour
  unchanged. A change in what a run does is turned on per config, not by moving a
  default under runs that are already in flight.
- Seeds: a new config gets `seed = 42`, written in the config and not on the command
  line. Exceptions and grid continuations are covered in
  [`.claude/skills/config-seed-policy`](../../.claude/skills/config-seed-policy/SKILL.md).
- Paths: no absolute server path in tracked source. Read roots from environment
  variables and fail loudly when one is unset. Details and the incidents behind them
  are in
  [`.claude/skills/portable-run-paths`](../../.claude/skills/portable-run-paths/SKILL.md).

### Comments and docstrings

**Convention.** A comment says *why*, not what the next line does. A value or
behaviour that is not obvious names the measurement behind it: a job ID, a date, the
run it was measured on. See the module docstrings in `molcrawl/models/bert/` for the
form.

## 5. Tests

- Unit tests live in `tests/unit/test_<topic>.py` and run under pytest.
  **Enforced:** CI (`.github/workflows/ci-tests.yml`) runs `pytest tests/unit`.
- **Convention.** A test that reads repository files locates them from its own path,
  e.g. `Path(__file__).resolve().parents[2]`, not from the working directory or
  `git rev-parse --git-common-dir`. In a worktree, the common dir points into the
  main checkout, so a test resolved that way reads the unmodified files there.
- **Convention.** Check and verification scripts are committed (`tests/` or
  `scripts/`) rather than left in a scratch directory. They contain no absolute
  paths, user names or account names.

## 6. Commit messages

**Convention.**

```
type(scope): summary in English, lower case
```

- `type`: `feat`, `fix`, `docs`, `test`, `style`, `chore`, `perf`, `ci`, `refactor`.
- `scope`: a modality (`compounds`, `genome`, `molnl`, `protein`, `rna`) or a
  component (`bert`, `gpt2`, `workflows`, `scripts`, `tests`, ...).
- The summary says what changes in behaviour, for example
  `fix(bert): decide early stopping when eval_loss_mask is logged`.
