"""The config-key reference lists exactly the keys each entry point accepts.

``docs/03-training/README_config_keys.md`` and its Japanese version are written by
hand, so nothing else keeps them in step with the entry points. These tests parse the
entry points with ``scripts/list_config_keys.py`` and compare the key set, per entry
point, with the tables on both pages. A key added to or removed from an entry point
fails here until both pages follow.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = [ROOT / "docs/03-training/README_config_keys.md", ROOT / "docs/03-training/README_config_keys.ja.md"]

# Column headers of the "other entry points" table, in both languages.
MATRIX_COLUMNS = {"Llama": "llama", "RoBERTa": "roberta", "DNABERT-2": "dnabert2", "ESM-2": "esm2", "ChemBERTa-2": "chemberta2"}
SECTIONS = {"## GPT-2": "gpt2", "## BERT": "bert"}
KEY_CELL = re.compile(r"^\|\s*`([A-Za-z_][A-Za-z0-9_]*)`\s*\|")


def _load_scanner():
    path = ROOT / "scripts/list_config_keys.py"
    spec = importlib.util.spec_from_file_location("list_config_keys", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["list_config_keys"] = mod
    spec.loader.exec_module(mod)
    return mod


def _doc_keys(text: str) -> dict[str, set[str]]:
    keys: dict[str, set[str]] = {ep: set() for ep in [*SECTIONS.values(), *MATRIX_COLUMNS.values()]}
    section = None
    matrix_cols: list[str | None] | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            section = SECTIONS.get(line.strip())
            matrix_cols = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else []
        if cells and cells[0] in ("Key", "キー") and any(c in MATRIX_COLUMNS for c in cells[1:]):
            matrix_cols = [MATRIX_COLUMNS.get(c) for c in cells[1:]]
            continue
        m = KEY_CELL.match(line)
        if not m:
            continue
        if matrix_cols is not None:
            for ep, cell in zip(matrix_cols, cells[1:]):
                if ep and cell != "—":
                    keys[ep].add(m.group(1))
        elif section:
            keys[section].add(m.group(1))
    return keys


SCANNER = _load_scanner()
SCANNED = {ep: set(SCANNER.scan(ROOT / src)) for ep, src in SCANNER.ENTRY_POINTS.items()}


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
@pytest.mark.parametrize("entry_point", list(SCANNER.ENTRY_POINTS))
def test_doc_lists_every_key_of_the_entry_point(doc: Path, entry_point: str):
    listed = _doc_keys(doc.read_text(encoding="utf-8"))[entry_point]
    missing = sorted(SCANNED[entry_point] - listed)
    extra = sorted(listed - SCANNED[entry_point])
    assert not missing and not extra, f"{doc.name} / {entry_point}: missing {missing}, not a key {extra}"


def test_scanner_finds_both_kinds_of_key():
    """Guard the scanner itself: a declared key and a config-only key it must see."""
    bert = SCANNER.scan(ROOT / SCANNER.ENTRY_POINTS["bert"])
    assert bert["learning_rate"]["how"] == "declared"
    assert bert["max_grad_norm"]["how"] == "config-only"
    assert bert["early_stopping"]["how"] == "config-only"
