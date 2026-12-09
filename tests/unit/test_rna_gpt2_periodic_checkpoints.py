"""The rna GPT-2 grid arms run in four-day segments, and a segment resumes from
the newest checkpoint on disk. Two things in train.py hang off
``save_checkpoint_steps``: a checkpoint written whether or not the validation loss
improved, and the per-rank RNG files. Without it, the arms that stop improving
rewind to the same place every handover and every rank resumes on rank 0's stream.

Measured on 2026-12-08: GPT-2 xl b256 ran 322,560 to 641,240 in one segment and
the next segment started at 322,560 again, because that segment never improved and
so wrote nothing.
"""

import ast
from pathlib import Path

CONFIGS = Path(__file__).parents[2] / "molcrawl/tasks/pretrain/configs/rna"

#: The arms of the batch-size grid that run GPT-2 xl, one per batch.
XL_ARMS = [
    "gpt2_xl_b256_lr1p9e4.py",
    "gpt2_xl_b512_lr2p68e4.py",
    "gpt2_xl_b1024_lr3p79e4.py",
    "gpt2_xl_b2048_lr5p37e4.py",
    "gpt2_xl_b4096_lr7p59e4.py",
]


def _assignments(path):
    """Top-level `name = <literal>` pairs of a config, without importing it."""
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    out[target.id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return out


def test_every_xl_arm_saves_on_a_schedule_as_well_as_on_improvement():
    missing = [name for name in XL_ARMS
               if "save_checkpoint_steps" not in _assignments(CONFIGS / name)]
    assert missing == [], missing


def test_the_save_interval_is_a_multiple_of_the_evaluation_interval():
    # train.py only considers saving at an evaluation, so an interval that is not
    # a multiple of eval_interval never fires and reads as if it were unset.
    for name in XL_ARMS:
        values = _assignments(CONFIGS / name)
        save = values["save_checkpoint_steps"]
        evaluate = values["eval_interval"]
        assert save % evaluate == 0, (name, save, evaluate)
        assert 0 < save < values["max_iters"], (name, save, values["max_iters"])


def test_the_save_interval_is_short_against_one_segment():
    # A handover redoes at most one save interval. One segment covers roughly a
    # third of the shortest arm here, so an interval above that buys nothing.
    for name in XL_ARMS:
        values = _assignments(CONFIGS / name)
        assert values["save_checkpoint_steps"] <= values["max_iters"] // 10, name
