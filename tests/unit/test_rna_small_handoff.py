"""The rna small handoff ships a gene-to-token table that downstream code will
tokenize with. Three things it rests on are pinned here.

The mapping itself is the Geneformer ``token_dictionary.pkl`` in this repo, which
is byte-identical at the two commits the ladder runs recorded (BERT b2238a1,
GPT-2 16b0828) and at HEAD. The two architectures size their embedding from it by
different rules, and ``create_bert_rna_tokenizer()`` builds a third mapping that
is not the one either model trained in -- that last one is a discrepancy, so it is
pinned rather than asserted away: a change to it should fail here and send whoever
made it to the table that was already distributed.

rna-order-2026-12-10 item 3.
"""

import pickle
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOKEN_DICT = REPO / "molcrawl/data/rna/dataset/geneformer/token_dictionary.pkl"


@pytest.fixture(scope="module")
def gene_tokens():
    with TOKEN_DICT.open("rb") as f:
        return dict(pickle.load(f))


def test_the_token_space_is_contiguous_and_starts_with_its_two_specials(gene_tokens):
    assert gene_tokens["<pad>"] == 0
    assert gene_tokens["<mask>"] == 1
    ids = sorted(int(v) for v in gene_tokens.values())
    assert ids == list(range(len(ids))), "ids must be 0..N-1 with no gap"
    genes = [k for k in gene_tokens if str(k).startswith("ENSG")]
    assert len(genes) + 2 == len(gene_tokens), "only <pad> and <mask> are not genes"


def test_gpt2_is_built_at_the_table_length_and_bert_rounds_up_to_eight(gene_tokens):
    n = len(gene_tokens)

    # GPT-2 takes len(TranscriptomeTokenizer()) straight through.
    assert n == 25426

    # models/bert/main.py: meta_vocab_size = (len(tokenizer) // 8 + 1) * 8, where
    # len(tokenizer) counts the added special tokens the HF wrapper appends. The
    # BERT small checkpoint carries vocab_size 25432, which this has to produce
    # for every added-token count the wrapper can end a run with (2 saved to
    # disk, 4 live once [SEP] and [CLS] have been asked for).
    for added in (2, 3, 4):
        assert ((n + added) // 8 + 1) * 8 == 25432


def test_create_bert_rna_tokenizer_is_not_the_mapping_the_models_trained_in(gene_tokens):
    """Pinned discrepancy -- do not "fix" this test, fix the distributed table too.

    ``BertRnaTokenizer`` offsets a gene id by 5 only when ``isinstance(id, int)``.
    The pickle stores numpy integers for the genes, so the offset does not reach
    them, and the ids it hands back agree with training by accident. It does
    reach ``<pad>`` and ``<mask>``, and it then puts five of its own special
    tokens on ids 0 to 4 -- which in the training mapping are the document
    separator, the mask token, and three real genes.
    """
    sys.path.insert(0, str(REPO))
    from molcrawl.data.rna.utils.bert_tokenizer import create_bert_rna_tokenizer

    factory = create_bert_rna_tokenizer().get_vocab()

    assert factory != gene_tokens

    # The two entries the offset reaches.
    assert factory["<pad>"] == gene_tokens["<pad>"] + 5
    assert factory["<mask>"] == gene_tokens["<mask>"] + 5

    # Ids 0..4 are claimed by tokens that the corpus does not contain, while the
    # training mapping has real content there.
    for token, tid in (("[PAD]", 0), ("[UNK]", 1), ("[CLS]", 2), ("[SEP]", 3), ("[MASK]", 4)):
        assert factory[token] == tid
        assert token not in gene_tokens

    by_id = {int(v): k for k, v in gene_tokens.items()}
    assert [by_id[i] for i in (0, 1)] == ["<pad>", "<mask>"]
    assert all(str(by_id[i]).startswith("ENSG") for i in (2, 3, 4))
