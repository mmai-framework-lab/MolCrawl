"""mol_nl BERT xl continued from 24,000 to 36,000 steps, with the optimizer's moments kept.

launch: workflows/molnl-bert-ladder.sbatch with EXTEND=1, SEGMENT=2 and
        PREV_JOB=199817, from a copy of bert_xl_24k_lr6e5/checkpoint-24000 whose
        scheduler.pt has been re-pointed at this config
        (scripts/extension_scheduler_rewrite.py, staged by
        workflows/molnl-extend-prepare.sbatch with SUFFIX=_extm36k). The launcher's
        gate checks the file's contents and refuses an unprepared copy.

Why this arm. Of the four xl conditions that reached 24,000 steps, this one -- peak
6e-5 -- ended lowest, at eval_loss_mask 2.8575654531452286, and that value is its own
minimum: the curve was still falling at the step the schedule ran out. 12,000 more
steps are what the 2026-12-23 order asks for, to see whether the fall steepens.
2.8575654531452286 is what the extension is read against.

Everything that defines the model and the data is bert_xl_24k_lr6e5.py's, imported
rather than copied: the size, the corpus, the fixed evaluation mask, the global batch
of 2,560, the seed and the peak this arm was chosen at.

The rate past the original schedule is a constant tenth of that peak, 6e-6, with a
500-step ramp -- the shape matsubara chose for the compounds extensions on 2026-10-20
and the one bert_large_24k_lr1p7e4_extm.py runs. The ramp is needed because the
original schedule ends at exactly 0.0.

Why scheduler.pt is re-pointed rather than removed. transformers 4.45.1 guards the
optimizer load and the scheduler load with one condition on that file, so a copy with
the file deleted restores the weights and starts Adam from zero -- which is what
happened to the 2026-11-16 extensions, whose checkpoints carry an Adam step counted
from the resume. Re-pointing keeps the rate this config asks for AND the moments.

max_steps is a stop, not a ceiling early stopping may come in under: the order ends
this run at 36,000 steps. early_stopping is stated here rather than left to the import
because it is a condition of the order, not an inherited default.
"""

from molcrawl.tasks.pretrain.configs.molecule_nat_lang.bert_xl_24k_lr6e5 import *  # noqa: F401,F403

max_steps = 36000            # 24,000 already run plus the 12,000 this adds
warmup_steps = 500           # the ramp at the resume point, not a fraction of max_steps
learning_rate = 6e-6         # a tenth of this arm's peak 6e-5
lr_scheduler_type = "constant_with_warmup"
early_stopping = False       # the order fixes the end at 36,000 steps
