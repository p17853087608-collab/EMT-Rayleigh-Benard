import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PDF_DIR = HERE.parent / "pdf"
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import build_fig34567_1 as B

SERIES = [
    ("fig4", "T1", "R2"),
    ("fig5", "T2", "R3"),
    ("fig6", "T3", "R4"),
    ("fig7", "T4", "R5"),
]


def find_features():
    return HERE.parent / "data" / "all_Ra_features.csv"


def draw_panel(fig, tag, regime):

    theme = B.REGIME[regime][1]


    gs = fig.add_gridspec(1, 4, left=.078, right=.885, wspace=.40)
    a, b = gs[0, :2].get_position(fig), gs[0, 2:].get_position(fig)
    y0, y1 = .34, .90
    ax_rg = fig.add_axes([a.x0, y0, a.width - .005, y1 - y0])
    ax_en = fig.add_axes([b.x0 + .055, y0, b.width - .055, y1 - y0])

    B.draw_rg(ax_rg, tag, theme)
    leg_h, leg_l = ax_rg.get_legend_handles_labels()
    if leg_h:
        leg = ax_rg.legend(leg_h, leg_l, loc="upper center",
                           bbox_to_anchor=(.5, -.42 if tag in ('T2','T4') else -.28), ncol=5,
                           frameon=False, fontsize=8.4, handlelength=.56,
                           labelspacing=.18, columnspacing=.5,
                           borderaxespad=0., handletextpad=.35)
        fig.canvas.draw()
        bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(bb.x0 - .006, .5 * (bb.y0 + bb.y1), {"T1":"$Ra$", "T2":"$Ra/10^4$", "T3":"$Ra/10^6$", "T4":"$Ra/10^8$"}[tag], ha="right",
                 va="center", fontsize=8.4, color=B.INK)
    B.draw_entropy(ax_en, tag, regime, theme)
    B.letter(ax_rg._up, "(a)")
    B.letter(ax_en, "(b)")


def draw_top_row(fig, gs, tag, regime):

    theme = B.REGIME[regime][1]
    a, b = gs[0, :2].get_position(fig), gs[0, 2:].get_position(fig)
    ax_rg = fig.add_axes([a.x0, a.y0, a.width - .005, a.height])
    ax_en = fig.add_axes([b.x0 + .055, a.y0, b.width - .055, a.height])

    B.draw_rg(ax_rg, tag, theme)
    leg_h, leg_l = ax_rg.get_legend_handles_labels()
    if leg_h:
        leg = ax_rg.legend(leg_h, leg_l, loc="upper center",
                           bbox_to_anchor=(.5, -.42 if tag in ('T2','T4') else -.28), ncol=5,
                           frameon=False, fontsize=8.4, handlelength=.56,
                           labelspacing=.18, columnspacing=.5,
                           borderaxespad=0., handletextpad=.35)
        fig.canvas.draw()
        bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(bb.x0 - .006, .5 * (bb.y0 + bb.y1), {"T1":"$Ra$", "T2":"$Ra/10^4$", "T3":"$Ra/10^6$", "T4":"$Ra/10^8$"}[tag], ha="right",
                 va="center", fontsize=8.4, color=B.INK)
    B.draw_entropy(ax_en, tag, regime, theme)
    B.letter(ax_rg._up, "(a)")
    B.letter(ax_en, "(b)")


FIG4_FLOW_ROWS = [
    ("1e1", "5e1", "1e2", "1.28e2"),
    ("1.29e2", "2.5e2", "5.5e2", "1.3275e4"),
]


def build_fig4_figure(tag, regime):

    fig = plt.figure(figsize=(B.FIG_W, 5.95))
    ratios = [1.30, .30, 1., 1.]
    gs = fig.add_gridspec(4, 4, left=.078, right=.885, top=.94,
                          bottom=.09, wspace=.40, hspace=.32,
                          height_ratios=ratios)
    draw_top_row(fig, gs, tag, regime)
    letters = [["(c)", "(d)", "(e)", "(f)"], ["(g)", "(h)", "(i)", "(j)"]]
    for r, row_ras in enumerate(FIG4_FLOW_ROWS):
        row_axes = []
        for j, lb in enumerate(row_ras):
            ax = fig.add_subplot(gs[2 + r, j])
            u, v, _temperature = B.load_mode("fig4", lb, 0)
            B.draw_flow(ax, u, v)
            B.letter(ax, letters[r][j])
            ax.text(.5, -.135, B.fmt_ra(lb), transform=ax.transAxes,
                    ha="center", va="top", fontsize=8.7)
            row_axes.append(ax)
        p = row_axes[0].get_position()
        fig.text(.035, .5 * (p.y0 + p.y1), r"$(u,v)^{(1)}$", rotation=90,
                 ha="center", va="center", fontsize=9)
    return fig


def field_cmap_for(regime):

    acc, neg = B.REGIME[regime][1], B.NEG[regime]
    return LinearSegmentedColormap.from_list(
        "regime_" + regime,
        [B.mix(neg, "#000000", .28), neg, B.mix(neg, B.ZERO, .48), B.ZERO,
         B.mix(acc, B.ZERO, .48), acc, B.mix(acc, "#000000", .28)], N=257)


def build_tall_figure(name, tag, regime):

    cfg = B.CFG[name]
    theme = B.REGIME[regime][1]
    B.FIELD_CMAP = B.thermal_palette()

    mode = 0 if name == "fig6" else cfg["mode"]

    spa = ["2.4e6", "3e6", "2.25e7", "5.8e8"] if name == "fig6" else cfg["spa"]
    sub = "^{(2)}" if mode == 1 else "^{(1)}"
    labels = [rf"$T{sub}$", rf"$u{sub}$", rf"$v{sub}$", rf"$(u,v){sub}$"]
    fields = [B.load_mode(name, lb, mode) for lb in spa]

    with_phase = name == "fig7"
    nrows = 5 if with_phase else 4
    height = 7.23 if with_phase else 6.2
    hspace = .33 if with_phase else .32
    fig = plt.figure(figsize=(B.FIG_W, height))
    ratios = [1.30, .30] + [1.] * (nrows - 2)
    gs = fig.add_gridspec(nrows, 4, left=.078, right=.885, top=.94,
                          bottom=.09, wspace=.40, hspace=hspace,
                          height_ratios=ratios)
    draw_top_row(fig, gs, tag, regime)
    ax_t, ax_f = B.spatial_rows(fig, gs, 2, fields,
                   ["(c)", "(d)", "(e)", "(f)", "(g)", "(h)", "(i)", "(j)"],
                   (labels[0], labels[3]))
    if name in ("fig5", "fig6"):
        for axes in (ax_f,):
            for j, lb in enumerate(spa):
                axes[j].text(.5, -.135, B.fmt_ra(lb), transform=axes[j].transAxes,
                             ha="center", va="top", fontsize=8.7)
    if with_phase:
        phase = [B.phase_with_time(name, lb) for lb in cfg["phase"]]
        ra_labels = [B.fmt_ra(lb) for lb in cfg["phase"]]
        B.phase_row(fig, gs, 4, phase, ra_labels,
                    ["(k)", "(l)", "(m)", "(n)"], regime)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=None,
                        help="Unified feature CSV (default: figures/data/all_Ra_features.csv)")
    parser.add_argument("--outdir", type=Path, default=PDF_DIR)
    parser.add_argument("--dpi", type=int, default=360)
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    data = args.data or find_features()
    if not data.is_file():
        parser.error(f"Data file not found: {data}")
    B.FEATURES_CSV = data
    B.apply_style()
    B.load_tables()
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, tag, regime in SERIES:
        if name == "fig4":
            fig = build_fig4_figure(tag, regime)
        else:
            fig = build_tall_figure(name, tag, regime)
        path = args.outdir / f"{name}.pdf"
        fig.savefig(path, dpi=args.dpi, facecolor="white", bbox_inches="tight", pad_inches=.06)
        plt.close(fig)
        print("Saved", path)


if __name__ == "__main__":
    main()
