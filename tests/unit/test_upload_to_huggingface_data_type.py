"""detect_data_type() in workflows/upload_to_huggingface.py labels each modality.

The function matches substrings in order; molecule_nat_lang paths also contain
"molecule", so the Molecule-NL test has to come before the compound test.
"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("huggingface_hub")

SCRIPT = Path(__file__).resolve().parents[2] / "workflows" / "upload_to_huggingface.py"


def _load():
    spec = importlib.util.spec_from_file_location("upload_to_huggingface", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "path, expected",
    [
        ("learning_source/molecule_nat_lang/bert-output/molnl-medium", "Molecule-NL"),
        ("learning_source/molecule_nat_lang/gpt2-output/molnl-small", "Molecule-NL"),
        ("learning_source/compounds/bert-output/compounds-large", "Molecule/Compound"),
        ("learning_source/smiles/gpt2-output/small", "Molecule/Compound"),
        ("learning_source/protein_sequence/bert-output/small", "Protein"),
        ("learning_source/genome_sequence/gpt2-output/small", "DNA/Genome"),
        ("learning_source/rna/bert-output/small", "RNA"),
    ],
)
def test_detect_data_type(path, expected):
    assert _load().detect_data_type(Path(path)) == expected
