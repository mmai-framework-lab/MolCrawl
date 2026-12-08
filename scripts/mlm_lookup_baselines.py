"""Recompute the MLM judgement baselines, from the data alone.

The compounds BERT work is judged against four yardsticks at `[MASK]` positions -
unigram, left-neighbour look-up, both-neighbour look-up, and the degenerate blended
loss. They were derived ad hoc in August and no script survived, so what slice they
were measured on, and whether the neighbours used were the corrupted or the original
tokens, could not be checked. Both matter now that the eval slice is drawn at random
and the endpoints have been re-measured.

Nothing here needs a model: every baseline is a count table fitted on train and scored
on the eval slice, at exactly the positions the collator masks.

Two readings of "look-up" are reported, because the earlier derivation does not say
which it used:

* ``observed``  - condition on what is in the model's input. This is the reading
                  the reported baselines use (2026-12-07 directive).
* ``oracle``    - condition on the original tokens. An upper bound on look-up, and
                  where the published 2.1752 and 1.0170 came from. Left exactly as
                  it was so those stay reproducible from this script.

A neighbour is usable under ``observed`` only when all three hold, and the two
answers that settled them:

1. it is not itself ``[MASK]`` -- the tables never saw that token, so looking it up
   returns an empty counter and the smoothing weight alone, which is a broken
   predictor rather than a weak one (2026-12-07);
2. it belongs to the same packed document -- ``main.py`` confines attention to one
   document, so a neighbour past a boundary is not in this position's input. The
   separator that ends this position's own document is in it and stays usable; the
   one before the document does not (2026-12-08, item 2);
3. it exists at all -- the block edge.

With a side unusable the two-character baseline falls back to the character that is
left, and only to the unigram when neither side survives (2026-12-08, item 1,
reading B). A right-conditional table is fitted for this, so the two sides are
treated alike.

The count tables themselves are fitted over raw training rows without the document
rule. Scoring is where the answers apply; changing the fit would move the oracle
columns too, and nothing has asked for that.

Usage:
    LEARNING_SOURCE_DIR=<dir> python scripts/mlm_lookup_baselines.py \
        --dataset-dir <training_ready_bert> --label packed
"""
from __future__ import annotations

import json
import logging
import math
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("mlm_baselines")

SMOOTHING = 1e-4  # backoff weight on the unigram, so an unseen context is not -inf


def fit_tables(rows, vocab_size, special_ids, unigram_only=False):
    """Unigram, left-conditional and both-conditional counts over the training rows.

    With ``unigram_only`` the two conditional tables are left empty: the callers
    that only need the unigram entropy and the degenerate threshold then run at a
    fit size the context tables could not be held at.
    """
    uni = np.zeros(vocab_size, dtype=np.float64)
    left = defaultdict(Counter)
    right = defaultdict(Counter)
    both = defaultdict(Counter)
    for ids in rows:
        ids = list(ids)
        for i, t in enumerate(ids):
            if t in special_ids:
                continue
            uni[t] += 1
            if unigram_only:
                continue
            if i:
                left[ids[i - 1]][t] += 1
            if i + 1 < len(ids):
                right[ids[i + 1]][t] += 1
            if i and i + 1 < len(ids):
                both[(ids[i - 1], ids[i + 1])][t] += 1
    uni /= max(uni.sum(), 1)
    return uni, left, right, both


def tokenizer_from_config(config_path):
    """Run a pretrain config and hand back the tokenizer it builds.

    The configs are executed, not parsed: each one builds its tokenizer in a
    different way (rna wraps a WordLevel gene dictionary, molnl loads a
    pretrained one, compounds reads a vocab file), and the only thing that is
    the same across them is the name the trainer reads it under. Running the
    file is what the trainer does too, so the baseline cannot drift from the
    run by picking the tokenizer up a second way.

    Returns the tokenizer and the config's namespace, so dataset_dir,
    max_length and mlm_probability come from the same place.
    """
    import runpy

    ns = runpy.run_path(str(config_path))
    tokenizer = ns.get("tokenizer")
    if tokenizer is None:
        raise SystemExit(f"{config_path} defines no `tokenizer`")
    return tokenizer, ns


def _score(counter, token, uni):
    """-log p(token | context), backing off to the unigram."""
    total = sum(counter.values()) if counter else 0
    p_ctx = counter.get(token, 0) / total if total else 0.0
    p = (1 - SMOOTHING) * p_ctx + SMOOTHING * uni[token]
    return -math.log(max(p, 1e-12))


def main() -> int:
    parser = ArgumentParser(description="MLM look-up baselines at [MASK] positions")
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "a pretrain BERT config. Its tokenizer, dataset_dir, max_length and "
            "mlm_probability are taken as the run used them, so the baseline is "
            "fitted and scored exactly where the model was. Without it the "
            "compounds tokenizer and --dataset-dir are used, as before."
        ),
    )
    parser.add_argument("--split", default=None)
    parser.add_argument("--fit-rows", type=int, default=200000, help="training rows the tables are fitted on")
    parser.add_argument(
        "--unigram-only",
        action="store_true",
        help=(
            "fit the unigram alone and skip the neighbour tables. The two "
            "conditional tables key on one and two neighbouring token ids, so on a "
            "25k or 50k vocabulary they grow with the number of distinct contexts "
            "seen and not with the vocabulary -- hundreds of millions of keys at "
            "the default fit size. The unigram entropy and the degenerate "
            "threshold do not use them, so this fits those two on many more rows "
            "than the full run can hold."
        ),
    )
    parser.add_argument(
        "--eval-rows",
        type=int,
        default=None,
        help=(
            "how many rows of the scored split to score, in place of the run's own "
            "evaluation cap. The cap is what a run can afford at every eval point; a "
            "baseline is measured once, so it can afford more. Two molnl train-split "
            "numbers have been quoted against each other -- 3.8638 on 8,000 rows "
            "(job 22503, 2026-08-12) and 3.8562 on the 10,000-row cap (2026-11-06) -- "
            "and without this the larger sample that tells them apart cannot be taken. "
            "The sample is drawn with the same seed, so a larger one contains the "
            "smaller only when the helper's draw is nested; it is reported either way."
        ),
    )
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--mlm-probability", type=float, default=0.2)
    parser.add_argument("--vocab", default="assets/molecules/vocab.txt")
    parser.add_argument("--label", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if not (args.config or args.dataset_dir):
        parser.error("give --config (preferred) or --dataset-dir")

    import torch
    from datasets import load_from_disk

    from molcrawl.models._collators import make_mlm_collator
    # -100, the value HF's MLM collator fills unscored label positions with. Not the
    # IGNORE_INDEX in _collators.ambiguity_aware_collator, which is -1 and belongs to
    # the CLM path: comparing MLM labels against that makes every position look scored,
    # so the neighbour look-ups read -100 as their context and miss ~80% of the time.
    from molcrawl.models.bert._mlm_diagnostics import IGNORE_INDEX
    from molcrawl.models.bert.main import resolve_eval_split, subsample_eval_split

    if args.config:
        tokenizer, cfg = tokenizer_from_config(args.config)
        dataset_dir = args.dataset_dir or cfg.get("dataset_dir")
        if not dataset_dir:
            parser.error(f"{args.config} declares no dataset_dir; pass --dataset-dir")
        # main.py pins mlm_probability_effective to 0.2 for every modality and no
        # config overrides it today, so this reads 0.2 everywhere. Taken from the
        # config anyway, so that a modality which starts declaring its own rate is
        # scored at that rate instead of silently at 0.2.
        mlm_probability = cfg.get("mlm_probability", args.mlm_probability)
        # main.py does not read ambiguous_tokens from the config either: it infers
        # the modality from dataset_dir and looks the list up. Taken the same way
        # here, so the positions this scores are the positions the run scored.
        from molcrawl.models._collators import (
            ambiguous_tokens_for_modality,
            infer_modality_from_path,
        )

        modality = infer_modality_from_path(dataset_dir) or infer_modality_from_path(
            cfg.get("model_path")
        )
        ambiguous = ambiguous_tokens_for_modality(modality) if modality else []
        logger.info("modality %r, ambiguous_tokens %s", modality, ambiguous)
    else:
        from molcrawl.data.compounds.utils.tokenizer import CompoundsTokenizer

        tokenizer = CompoundsTokenizer(args.vocab, args.max_length)
        dataset_dir = args.dataset_dir
        mlm_probability = args.mlm_probability
        ambiguous = []

    dataset = load_from_disk(dataset_dir)
    split = args.split or resolve_eval_split(dataset.keys())
    if args.eval_rows:
        eval_rows = subsample_eval_split(dataset[split], random_sample=True,
                                         rows=args.eval_rows)
    else:
        eval_rows = subsample_eval_split(dataset[split], random_sample=True)

    actual = getattr(tokenizer, "tokenizer", tokenizer)
    vocab_size = len(actual)
    special_ids = set(actual.all_special_ids)
    logger.info(
        "%s: vocab %d, mlm_probability %g, specials %s",
        args.label or dataset_dir, vocab_size, mlm_probability, sorted(special_ids),
    )

    # 2026-12-08, the answer's item 2: the baseline may only condition on what the
    # model receives. main.py confines attention to one packed document, so a
    # neighbour across a document boundary is not in the masked position's input.
    # The boundary id is resolved exactly as main.py resolves it, and the rule is
    # applied only when the config turns document masking on -- a run without it
    # really does let the model see across, and the baseline should match the run.
    doc_masking = bool(cfg.get("document_masking", False)) if args.config else False
    boundary_id = None
    if doc_masking:
        boundary_id = cfg.get("boundary_token_id")
        boundary_from = "config.boundary_token_id"
        if boundary_id is None:
            boundary_id = getattr(actual, "sep_token_id", None)
            boundary_from = "tokenizer.sep_token_id"
        if boundary_id is None:
            raise SystemExit("document_masking is on but no boundary id can be resolved")
        boundary_id = int(boundary_id)
        logger.info("document masking on: boundary id %d (from %s)", boundary_id, boundary_from)
    else:
        logger.info("document masking off for this config: neighbours are not cut at a boundary")

    train = dataset["train"]
    n_fit = min(args.fit_rows, len(train))
    logger.info("fitting count tables on %d train rows", n_fit)
    uni, left, right, both = fit_tables(
        train[:n_fit]["input_ids"], vocab_size, special_ids, unigram_only=args.unigram_only
    )

    # Mask exactly where the collator would, with the seed the endpoint re-scores used.
    collator = make_mlm_collator(actual, ambiguous_tokens=ambiguous, mlm_probability=mlm_probability)
    torch.manual_seed(0)
    mask_id = actual.mask_token_id

    sums = {k: 0.0 for k in ("unigram", "left_observed", "both_observed", "left_oracle", "both_oracle")}
    count = 0
    blended_sum, blended_count = 0.0, 0
    # 2026-12-08: how often each neighbour is unusable, and why. Counted over the
    # scored [MASK] positions, so the shares are of the same 264,956 the baselines
    # are averaged over. "cross" is a neighbour that exists in the block but belongs
    # to another packed document; "edge" is a neighbour that does not exist at all.
    tally = {k: 0 for k in ("left_mask", "right_mask", "one_mask", "both_mask",
                            "left_cross", "right_cross", "any_cross",
                            "left_edge", "right_edge", "any_edge",
                            "left_usable", "right_usable", "both_usable", "none_usable")}
    step = 64
    for start in range(0, len(eval_rows), step):
        chunk = [eval_rows[i] for i in range(start, min(start + step, len(eval_rows)))]
        batch = collator(chunk)
        corrupted = batch["input_ids"].numpy()
        labels = batch["labels"].numpy()
        if boundary_id is not None:
            # Same numbering as _collators.document_masking.document_ids: a separator
            # terminates its own document, so the next position starts the following
            # one. Special tokens are never masked by the collator, so the separators
            # survive in the corrupted ids and the numbering is the run's own.
            is_sep = (corrupted == boundary_id)
            started = np.zeros_like(is_sep, dtype=np.int64)
            started[:, 1:] = is_sep[:, :-1]
            doc_ids = started.cumsum(axis=1)
        else:
            doc_ids = None
        for r in range(corrupted.shape[0]):
            row_c, row_l = corrupted[r], labels[r]
            row_doc = doc_ids[r] if doc_ids is not None else None
            original = np.where(row_l != IGNORE_INDEX, row_l, row_c)
            for i in np.flatnonzero(row_l != IGNORE_INDEX):
                truth = int(row_l[i])
                # The blended baseline is the degenerate solution: unigram everywhere
                # except the copy positions, which are free.
                blended_sum += 0.0 if row_c[i] == truth else -math.log(max(uni[truth], 1e-12))
                blended_count += 1
                if row_c[i] != mask_id:
                    continue  # [MASK] positions only, matching the endpoint metric
                count += 1
                sums["unigram"] += -math.log(max(uni[truth], 1e-12))
                # A position with no neighbour to condition on falls back to the
                # unigram for that token - the same thing a look-up table would do.
                unigram_here = -math.log(max(uni[truth], 1e-12))

                # --- the oracle reading, unchanged ---------------------------------
                # Kept exactly as it was so the published 2.1752 and 1.0170 stay
                # reproducible from this script. It conditions on the original
                # tokens, which is not what the model receives, so the two rules
                # below do not apply to it.
                o_lft = int(original[i - 1]) if i else None
                o_rgt = int(original[i + 1]) if i + 1 < len(original) else None
                sums["left_oracle"] += (
                    _score(left.get(o_lft, Counter()), truth, uni)
                    if o_lft is not None else unigram_here
                )
                o_ctx = (o_lft, o_rgt) if o_lft is not None and o_rgt is not None else None
                sums["both_oracle"] += (
                    _score(both.get(o_ctx, Counter()), truth, uni) if o_ctx else unigram_here
                )

                # --- the observed reading, the one the baselines are read off ------
                # Why each side can be unusable:
                #
                # [MASK]  (2026-12-07 answer) a neighbour that is itself [MASK]
                #   carries no character. The tables are fitted on raw training rows
                #   where the mask token never occurs, so asking them for that
                #   context returns an empty counter and _score falls through to
                #   SMOOTHING * unigram -- the unigram shifted by -log(1e-4), about
                #   +9.2 nats. That is a broken predictor, not a weak one, and it is
                #   what put both_observed at 5.1724, worse than the unigram itself.
                #   Only [MASK] is dropped: the collator's 10% random replacement and
                #   10% left-unchanged both leave a real token in the input.
                #
                # across a document (2026-12-08 answer item 2) main.py confines
                #   attention to one packed document, so a neighbour belonging to
                #   another document is not in this position's input. The separator
                #   that terminates this position's own document carries that
                #   document's id, so it stays usable; the separator before the
                #   document does not, and neither does anything beyond it.
                #
                # no position at all  the block edge. Nothing is hidden there.
                l_at, r_at = (i - 1 if i else None), (i + 1 if i + 1 < len(row_c) else None)
                l_edge, r_edge = l_at is None, r_at is None
                l_cross = (not l_edge and row_doc is not None
                           and row_doc[l_at] != row_doc[i])
                r_cross = (not r_edge and row_doc is not None
                           and row_doc[r_at] != row_doc[i])
                l_mask = not l_edge and not l_cross and int(row_c[l_at]) == mask_id
                r_mask = not r_edge and not r_cross and int(row_c[r_at]) == mask_id
                lft = int(row_c[l_at]) if not (l_edge or l_cross or l_mask) else None
                rgt = int(row_c[r_at]) if not (r_edge or r_cross or r_mask) else None

                # bool() on each: numpy comparisons give np.bool_, which sums to
                # np.int64 and is not JSON serialisable.
                l_mask, r_mask = bool(l_mask), bool(r_mask)
                l_cross, r_cross = bool(l_cross), bool(r_cross)
                tally["left_mask"] += l_mask
                tally["right_mask"] += r_mask
                tally["one_mask"] += (l_mask != r_mask)
                tally["both_mask"] += (l_mask and r_mask)
                tally["left_cross"] += l_cross
                tally["right_cross"] += r_cross
                tally["any_cross"] += (l_cross or r_cross)
                tally["left_edge"] += l_edge
                tally["right_edge"] += r_edge
                tally["any_edge"] += (l_edge or r_edge)
                tally["left_usable"] += lft is not None
                tally["right_usable"] += rgt is not None
                tally["both_usable"] += (lft is not None and rgt is not None)
                tally["none_usable"] += (lft is None and rgt is None)

                # One character: the one before, when it is usable.
                sums["left_observed"] += (
                    _score(left.get(lft, Counter()), truth, uni)
                    if lft is not None else unigram_here
                )
                # Two characters, reading B of the 2026-12-08 answer: with both
                # sides usable the two-character table; with one side gone, the
                # character that is left rather than nothing. The right-conditional
                # table exists for this -- without it the two sides would not be
                # treated alike, which is what the answer rules out.
                if lft is not None and rgt is not None:
                    sums["both_observed"] += _score(both.get((lft, rgt), Counter()), truth, uni)
                elif lft is not None:
                    sums["both_observed"] += _score(left.get(lft, Counter()), truth, uni)
                elif rgt is not None:
                    sums["both_observed"] += _score(right.get(rgt, Counter()), truth, uni)
                else:
                    sums["both_observed"] += unigram_here
        if start and start % (step * 40) == 0:
            logger.info("    %d/%d rows, unigram %.4f", start, len(eval_rows), sums["unigram"] / count)

    result = {
        "label": args.label,
        "config": args.config,
        "dataset_dir": dataset_dir,
        "vocab_size": vocab_size,
        "mlm_probability": mlm_probability,
        "unigram_only": bool(args.unigram_only),
        "ambiguous_tokens": list(ambiguous),
        "split": split,
        "eval_rows": len(eval_rows),
        "eval_rows_asked_for": args.eval_rows,
        "split_rows": len(dataset[split]),
        "fit_rows": n_fit,
        "masked_positions": count,
        "scored_positions": blended_count,
        "degenerate_blended": blended_sum / blended_count,
        "document_masking": doc_masking,
        "boundary_id": boundary_id,
        **{k: v / count for k, v in sums.items() if not (args.unigram_only and k != "unigram")},
        "neighbour_counts": dict(tally),
        "neighbour_shares": {k: v / count for k, v in tally.items()},
    }

    print(f"\n=== {args.label or dataset_dir} — [MASK] 位置の基準線 ===")
    print(f"  unigram              {result['unigram']:.4f}")
    if args.unigram_only:
        # The conditional tables were never fitted, so the look-up columns would
        # be the unigram seen through the backoff weight -- not a baseline.
        print("  left/both-neighbour  （--unigram-only のため未測定）")
    else:
        print(f"  left-neighbour  観測 {result['left_observed']:.4f}   oracle {result['left_oracle']:.4f}")
        print(f"  both-neighbour  観測 {result['both_observed']:.4f}   oracle {result['both_oracle']:.4f}")
    print(f"  degenerate (混合 loss) {result['degenerate_blended']:.4f}")
    if not args.unigram_only:
        sh = result["neighbour_shares"]
        print("\n  --- 採点した [MASK] 位置から見た隣の様子 ---")
        print(f"  片側だけが [MASK]            {sh['one_mask'] * 100:6.2f} %  ({tally['one_mask']:,})")
        print(f"  左右とも [MASK]              {sh['both_mask'] * 100:6.2f} %  ({tally['both_mask']:,})")
        print(f"  区切りの向こうが隣           {sh['any_cross'] * 100:6.2f} %  ({tally['any_cross']:,})")
        print(f"  ブロックの端で隣が無い       {sh['any_edge'] * 100:6.2f} %  ({tally['any_edge']:,})")
        print(f"  左右とも使える               {sh['both_usable'] * 100:6.2f} %  ({tally['both_usable']:,})")
        print(f"  どちらも使えない（頻度表へ） {sh['none_usable'] * 100:6.2f} %  ({tally['none_usable']:,})")
    print(f"  非コピー比 {result['degenerate_blended'] / result['unigram']:.4f}")
    print(f"  masked positions {count:,}   scored positions {blended_count:,}   eval rows {len(eval_rows):,}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2))
        logger.info("wrote %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
