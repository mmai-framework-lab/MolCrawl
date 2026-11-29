"""Draw the collapse boundary against model size, fitted with and without xl.

One panel. For each model size the figure shows the interval between the largest
learning rate that held and the smallest that collapsed, and a point at the
geometric middle of that interval. Two least-squares lines go through those
points: one through the sizes the relationship figures used to draw, and one
through every size in the summary.

The reason for drawing both is that ``SIZES`` in ``plot_grid_analysis.py`` listed
small, medium and large until 2026-11-17, so every xl arm was dropped from the
body figures and from the fit through them without anything being written down.
The boundary that the three remaining sizes extrapolate to at xl's parameter count
is not the boundary that was measured there, and the figure is the statement of
how far apart the two are.

    python scripts/plot_grid_lr_boundary_fits.py --summary <file.tsv>
                                                 --config <file.json>
                                                 --out-dir <dir>

The caption is not drawn into the image; ``finish`` writes it beside the PNG.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import japanize_matplotlib  # noqa: F401  (registers a CJK font)
import matplotlib.pyplot as plt

from plot_eval_loss_series import INK, INK_2, INK_3, SERIES, finish, style
from plot_grid_analysis import MARKERS, SIZES, band, load

# The sizes the body figures drew before 2026-11-17. Kept as a literal rather
# than as "SIZES minus the last entry": what is being reconstructed is one
# specific past state of the script, not a rule about which sizes are newest.
SIZES_BEFORE_FIX = ["small", "medium", "large"]

FIT_ALL = SERIES[0]
FIT_BEFORE = SERIES[1]


def _signed(v):
    return f"{v:+.2f}".replace("-", "\u2212")


def _lr(v):
    """3e-04 reads badly on a slide; 3e-4 with a real minus sign reads."""
    e = int(math.floor(math.log10(v)))
    m = v / 10 ** e
    return f"{m:g}e\u2212{-e}" if e < 0 else f"{m:g}e{e}"


def ticks(axis, values, label):
    axis.set_major_locator(plt.FixedLocator(values))
    axis.set_minor_locator(plt.NullLocator())
    axis.set_major_formatter(plt.FuncFormatter(lambda v, _: label(v)))


def fit(points):
    """Least squares of log10(lr) on log10(N), returned as (slope, mx, my).

    The line is anchored at the centroid, which is where a least-squares line
    passes. ``plot_grid_analysis.fig_lr_vs_size`` draws it through the first
    point instead; on this grid that puts its four-size line 38 % low at the xl
    end, so the two figures do not render the same fit even though they compute
    the same slope.
    """
    xs = [math.log10(n) for n, _ in points]
    ys = [math.log10(v) for _, v in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    return (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den, mx, my)


def at(f, n):
    slope, mx, my = f
    return 10 ** (my + slope * (math.log10(n) - mx))


def boundaries(rows, modality):
    """[(size, N, held, collapsed, middle)] for every size with a known interval.

    A size whose arms all held, or all collapsed, has no interval: it is returned
    with ``middle`` None so the caller can draw it as a bound rather than silently
    leave it out, which is the defect this whole figure is about.
    """
    out = []
    for size in SIZES:
        got = band(rows, modality, size)
        if not got:
            continue
        held, gone, n = got
        mid = math.sqrt(held * gone) if (held and gone) else None
        out.append((size, n, held, gone, mid))
    return out


def draw(rows, cfg, out_dir, modality, caption):
    pts_all, pts_before = [], []
    fig, ax = plt.subplots(figsize=(10.6, 5.2))

    found = boundaries(rows, modality)
    if not found:
        raise SystemExit(f"no size of {modality} in the summary has a parameter count")

    for size, n, held, gone, mid in found:
        if mid is not None:
            ax.plot([n, n], [held, gone], color=INK_3, linewidth=1.6, alpha=.9, zorder=2)
            ax.plot([n], [mid], marker=MARKERS[size], markersize=9, color=INK,
                    markeredgecolor="white", markeredgewidth=1.3, zorder=5)
            pts_all.append((n, mid))
            if size in SIZES_BEFORE_FIX:
                pts_before.append((n, mid))
        else:
            # One-sided: an arrow, never a point. Nothing crossed the boundary, so
            # there is no value to fit and this size enters neither line.
            edge = held or gone
            up = held is not None
            ax.annotate("", xy=(n, edge * (2.2 if up else 0.45)), xytext=(n, edge),
                        arrowprops=dict(arrowstyle="->", color=INK_3, lw=1.5))
            ax.plot([n], [edge], marker=MARKERS[size], markersize=9, markerfacecolor="white",
                    color=INK, markeredgewidth=1.6, zorder=5)

    if len(pts_all) < 2 or len(pts_before) < 2:
        raise SystemExit("a fit needs two sizes with an interval on each side of the fix")

    f_all, f_before = fit(pts_all), fit(pts_before)
    lo = min(n for n, _ in pts_all)
    hi = max(n for n, _ in pts_all)
    hi_before = max(n for n, _ in pts_before)

    # The old line over the sizes it was fitted on, then dotted where it leaves them:
    # the part that matters is an extrapolation and is drawn as one.
    ax.plot([lo, hi_before], [at(f_before, lo), at(f_before, hi_before)],
            color=FIT_BEFORE, linewidth=1.8, linestyle=(0, (5, 3)), zorder=3,
            label="small〜large の 3 点（傾き %s）" % _signed(f_before[0]))
    ax.plot([hi_before, hi], [at(f_before, hi_before), at(f_before, hi)],
            color=FIT_BEFORE, linewidth=1.5, linestyle=(0, (1, 2.2)), zorder=3,
            label="その外挿")
    ax.plot([lo, hi], [at(f_all, lo), at(f_all, hi)],
            color=FIT_ALL, linewidth=1.8, linestyle=(0, (5, 3)), zorder=3,
            label="xl を含む 4 点（傾き %s）" % _signed(f_all[0]))

    pred, meas = at(f_before, hi), dict((n, m) for n, m in pts_all)[hi]
    ax.annotate("", xy=(hi, meas), xytext=(hi, pred),
                arrowprops=dict(arrowstyle="-|>", color=FIT_BEFORE, lw=1.6,
                                shrinkA=2, shrinkB=4))
    ax.annotate(f"{pred / meas:.1f} 倍", (hi, math.sqrt(pred * meas)),
                textcoords="offset points", xytext=(9, -3), ha="left",
                fontsize=10.5, color=FIT_BEFORE, fontweight="bold")

    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax, "パラメータ数 N（埋め込みを含む全パラメータ）", "学習率")
    # A log axis left to itself labels one decade here and nothing in between, and
    # every value this figure is about sits between the decades.
    ticks(ax.yaxis, [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4], _lr)
    ticks(ax.xaxis, [1e8, 2e8, 5e8, 1e9, 2e9], lambda v: f"{v / 1e6:,.0f}M")

    fits, sizes = ax.get_legend_handles_labels()
    for size, n, *_ in found:
        h, = ax.plot([], [], marker=MARKERS[size], color=INK, linestyle="none")
        fits.append(h)
        sizes.append(f"{size}  N={n / 1e6:,.0f}M")
    # The legend fills column by column, so the two groups only stay in their own
    # columns while they are the same length: a blank entry pads the shorter one,
    # or a size slides up under the fits.
    n_sizes = len(found)
    left, left_lab = fits[:-n_sizes], sizes[:-n_sizes]
    right, right_lab = fits[-n_sizes:], sizes[-n_sizes:]
    def blank():
        return ax.plot([], [], linestyle="none", label="")[0]

    while len(left) < len(right):
        left, left_lab = left + [blank()], left_lab + [" "]
    while len(right) < len(left):
        right, right_lab = right + [blank()], right_lab + [" "]
    ax.legend(left + right, left_lab + right_lab,
              frameon=False, fontsize=9.5, labelcolor=INK_2, loc="lower left",
              ncol=2, columnspacing=2.4)
    fig.tight_layout(rect=(0, .06, 1, .94))

    names = cfg.get("filenames", {})
    titles = cfg.get("titles", {})
    out = out_dir / names.get("lr_boundary_fits", f"{modality}-bert-grid-lr-boundary-fits.png")
    finish(fig, titles.get("lr_boundary_fits", ""), caption, out)
    return {"slope_before": f_before[0], "slope_all": f_all[0],
            "predicted": pred, "measured": meas, "ratio": pred / meas}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--modality", default=None,
                   help="which modality to draw; the config's single group by default")
    a = p.parse_args()

    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    rows = load(a.summary)
    modality = a.modality or (cfg["groups"][0]["modality"] if len(cfg["groups"]) == 1 else None)
    if not modality:
        raise SystemExit("--modality is required when the config carries more than one")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    got = draw(rows, cfg, a.out_dir, modality,
               cfg.get("captions", {}).get("lr_boundary_fits", ""))
    for k, v in got.items():
        print(f"  {k}: {v:.6g}")


if __name__ == "__main__":
    main()
