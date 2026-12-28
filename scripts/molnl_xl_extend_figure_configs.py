"""Write the two figure configs for the molecule_nat_lang BERT xl extension.

Both are drawn from the curve TSV rather than from the run directory, so the
figure and the table reported under it cannot disagree.

Two figures rather than one panel holding both, because a log axis over the
whole run cannot resolve the extension: the original falls from 6.72 to 2.858
and the extension moves 0.023 inside that. The second figure is the window where
the order's question lives, and it is linear for the same reason.

Paths come from the environment because a config naming a run path does not
belong in this repository, which is public.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

PF_DAY = 8.64e19  # 1 petaflop/s-day = 1e15 operations/s x 86,400 s
TOKENS_PER_STEP = 2_560 * 1_024  # global batch 2,560 sequences, sequence length 1,024
TRAIN_ROWS = 318_118
EVAL_ROWS = 1_631

# The model-free values for this modality, per metric. They are not one number:
# the split and the scored positions both change it, and quoting the wrong one
# has put a curve on the wrong side of its own floor before.
FLOOR_VALID_MASK = 4.6449
FLOOR_TRAIN_MASK = 3.8582


def param_count(checkpoint: Path) -> int:
    """Sum the parameters from the safetensors header, without loading weights."""
    total = 0
    shards = sorted(checkpoint.glob("model*.safetensors"))
    if not shards:
        raise SystemExit(f"no safetensors under {checkpoint}")
    for shard in shards:
        with open(shard, "rb") as fh:
            (length,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(length))
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            n = 1
            for d in meta["shape"]:
                n *= d
            total += n
    return total


def non_embedding(params: int, conf: dict) -> int:
    """Parameters that enter the matrix multiplies -- what 6ND counts.

    molnl's 50,264-token vocabulary puts tens of millions into embeddings that
    barely add work, so a total-parameter N would overstate this run's compute.
    """
    h = conf["hidden_size"]
    return params - (conf["vocab_size"] * h
                     + conf.get("max_position_embeddings", 0) * h + 2 * h)


def main() -> int:
    run = Path(os.environ["RUN_DIR"])
    out = Path(os.environ["OUT_DIR"])
    ckpt = Path(os.environ["CKPT"])
    tsv = os.environ["TSV"]
    stamp = os.environ["STAMP"]
    resumed_at = int(os.environ["RESUMED_AT"])
    agg_at = int(os.environ.get("AGG_CHANGED_AT", "0"))

    conf = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    state = json.loads((ckpt / "trainer_state.json").read_text(encoding="utf-8"))
    total = param_count(ckpt)
    n = non_embedding(total, conf)
    last = state["global_step"]
    epochs = state["epoch"]
    tokens = last * TOKENS_PER_STEP

    def pf(step: int) -> float:
        return 6 * n * step * TOKENS_PER_STEP / PF_DAY

    print(f"  run            {run.name}")
    print(f"  parameters     total {total:,}  non-embedding {n:,}")
    print(f"  last step      {last:,}  epochs {epochs:.1f}")
    print(f"  tokens seen    {tokens:,}")
    print(f"  PF-days        {pf(last):.1f}  (resume point {pf(resumed_at):.1f})")

    common = (
        f"max_steps {last:,}、{epochs:.1f} エポック。"
        f"訓練データセットは {TRAIN_ROWS:,} 系列 = {TRAIN_ROWS * 1024:,} トークン、"
        f"検証は {EVAL_ROWS:,} 系列。グローバルバッチ 2,560 系列 = "
        f"{TOKENS_PER_STEP:,} トークン/step。"
        f"到達時の学習トークン数 {tokens:,}。"
        f"1 PF-day = 10^15 FLOP/s × 86,400 s = 8.64e19。"
        f"N は checkpoint の safetensors ヘッダから数えた非埋め込み {n:,}"
        f"（全パラメータ {total:,}）。"
        f"C = 6ND は系列長 1,024 で 13〜18 % を占める注意機構の項を含まない。"
        f"縦軸は nats/token、行は系列。seed 42 の 1 本のみで、"
        f"この arm の seed 変動は測っていない。"
    )

    whole = {
        "kind": "lines_tsv",
        "tsv": tsv,
        "file": f"molnl-xl-36k-whole-{stamp}.png",
        "width": 11.0, "height": 5.0,
        "x_tokens_per_step": TOKENS_PER_STEP,
        "mark_params": n,
        "yscale": "log",
        "series": [
            {"label": "valid（eval_loss_mask、固定マスク）", "params": n,
             "where": {"split": "valid", "metric": "eval_loss_mask"},
             "offset": [-58, 13]},
            {"label": "train（loss、ランダムマスクの移動平均）", "params": n,
             "where": {"split": "train", "metric": "loss"},
             "linestyle": "--", "offset": [-58, 10]},
        ],
        "marks": (
            ([{"step": agg_at,
               "label": f"step {agg_at:,}：評価の集計が変わった",
               "ha": "right", "dx": -4, "y": 0.70}] if agg_at else [])
            + [{"step": resumed_at,
                "label": f"step {resumed_at:,}：延長の起点", "dx": 4, "y": 0.30}]
        ),
        "floors": [["valid の床", FLOOR_VALID_MASK], ["train の床", FLOOR_TRAIN_MASK]],
        "floor_side": "left",
        "ylabel": "損失（nats/token、マスク位置）",
        "legend_loc": "upper right",
        "title": (f"molecule_nat_lang BERT xl 6e-5 は {last:,} step まで下がり続けた"
                  f"（横軸 PF-days、縦軸 損失、対数）"),
        "caption": (
            f"1 本の run を step 100 から {last:,} まで。"
            f"step {resumed_at:,} までが元の日程、その先が 2026-12-23 の指示による延長で、"
            f"同じ run の log_history が両方を保持している。"
            f"色は split（実線 valid、破線 train）で、サイズではない。"
            f"train は 100 step ごとのランダムマスクの移動平均、"
            f"valid は seed 42 で固定したマスクの全数評価なので、"
            f"2 本は同じ量の 2 つの推定であって同じ測り方ではない。"
            f"床は metric ごとに別で、valid {FLOOR_VALID_MASK}、train {FLOOR_TRAIN_MASK}。"
            + (f"step {agg_at:,} で評価の集計が rank 0 の持ち分から全 4 rank へ変わっており、"
               f"この線の前後は同じ測定ではない。延長の判断は線より後の値だけで読む。"
               if agg_at else "")
            + common
        ),
    }

    lo, hi = pf(resumed_at), pf(last)
    pad = (hi - lo) * 0.04
    ext = {
        "kind": "lines_tsv",
        "tsv": tsv,
        "file": f"molnl-xl-36k-extension-{stamp}.png",
        "width": 11.0, "height": 5.0,
        "x_tokens_per_step": TOKENS_PER_STEP,
        "mark_params": n,
        "xscale": "linear", "yscale": "linear",
        "xlim": [lo - pad, hi + pad],
        # Set, not left to autoscale: the series carries the whole run, so the
        # axis would otherwise stretch to the 6.72 of step 100 and flatten the
        # 0.023 this figure is for.
        "ylim": [2.8315, 2.8635],
        "series": [
            {"label": "valid（eval_loss_mask、固定マスク）", "params": n,
             "where": {"split": "valid", "metric": "eval_loss_mask"},
             "offset": [-96, 15]},
        ],
        "marks": [
            {"step": resumed_at, "label": f"step {resumed_at:,}：延長の起点", "dx": 4,
             "y": 0.97},
            {"step": resumed_at + 500, "label": "warmup 500 step の終わり", "dx": 4,
             "y": 0.55},
        ],
        "ylabel": "検証損失（nats/token、マスク位置）",
        "legend_loc": "upper right",
        "title": (f"延長した 12,000 step で検証損失は 0.0230 下がり、"
                  f"{last:,} step でも下降は続いていた"
                  f"（横軸 PF-days、縦軸 検証損失、どちらも線形）"),
        "caption": (
            f"図 molnl-xl-36k-whole-{stamp}.png の右端 12,000 step を線形軸で。"
            f"起点 step {resumed_at:,} の 2.857565 から "
            f"step {last:,} の 2.835055 まで。"
            f"warmup 500 step のあいだ学習率が 0 から 6e-6 へ立ち上がるため、"
            f"step {resumed_at + 500:,} までは一度わずかに上がる。"
            f"床 {FLOOR_VALID_MASK} はこの窓の外にあるため描いていない。"
            f"曲線は 4 桁目を読めないので、値は同じディレクトリの "
            f"rt1-molnl-xl-extend-36k-curves-{stamp}.tsv で読む。"
            + common
        ),
    }

    # plot_eval_loss_series.py reads a list under "figures", so one file can hold
    # several. One figure per file here, because the two are redrawn separately.
    for cfg, name in ((whole, f"molnl-xl-36k-whole-{stamp}.json"),
                      (ext, f"molnl-xl-36k-extension-{stamp}.json")):
        path = out / name
        path.write_text(json.dumps({"figures": [cfg]}, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        print(f"  wrote {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
