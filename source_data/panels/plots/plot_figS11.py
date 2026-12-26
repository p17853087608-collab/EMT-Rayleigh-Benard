import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
ROOT = SRC.parent
sys.path.insert(0, str(HERE))
import build_fig34567_1 as B

DATA = SRC / "fig17" / "data" / "npy" / "figS11"
PDF_DIR = HERE.parent / "pdf"

REGIME = "R4"
RA_LABEL = r"$Ra = 2.55\times10^{6}$"
INITS = [
    ("zero", "Zero field", "#3B6EA5", "double"),
    ("single", "Single roll", "#C0392B", "single"),
    ("double", "Double roll", "#D99A2B", "double"),
]


def load_case(init):
    base = DATA / init / "2.55e6" / "pod_analysis" / "svd_output_rg1"
    s = json.loads((base / "svd_summary.json").read_text(encoding="utf-8"))
    nx, ny, nf = int(s["nx"]), int(s["ny"]), int(s["N_fluid"])
    U = np.load(base / "svd_results" / "U.npy")
    u1 = U[:nf, 0].reshape(ny, nx).astype(float)
    v1 = U[nf:2 * nf, 0].reshape(ny, nx).astype(float)
    T1 = U[2 * nf:3 * nf, 0].reshape(ny, nx).astype(float)
    tc = np.load(base / "svd_results" / "time_coefficients.npy").astype(float)
    import pandas as pd
    data = Path(__file__).resolve().parents[2]
    ra = 2550000
    table = pd.read_csv(data / ("baseline_EMT.csv" if init == "zero" else "paired_EMT.csv"))
    row = table[table.Ra == ra]
    if init != "zero":
        row = row[row.start == init]
    if len(row) != 1:
        raise ValueError((ra, init))
    ef = row[["W1", "W2"]].to_numpy()[0]
    ps = np.load(base / "phase1_stats.npz", allow_pickle=True)
    su, sv = float(ps["global_rms_u"]), float(ps["global_rms_v"])
    n = min(B.NFAST, tc.shape[0])
    v1c, v2c = tc[:n, 0], tc[:n, 1]
    a = (v1c - v1c.mean()) / max(v1c.std(), 1e-12)
    b = (v2c - v2c.mean()) / max(v2c.std(), 1e-12)
    t = np.arange(n, dtype=float) * B.DT
    return dict(u1=u1, v1=v1, T1=T1, su=su, sv=sv, a=a, b=b, t=t,
                W1=float(ef[0]), W2=float(ef[1]))


def main():
    B.apply_style()
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
    _acc, _neg = B.REGIME[REGIME][1], B.NEG[REGIME]
    B.FIELD_CMAP = LinearSegmentedColormap.from_list(
        "regime_" + REGIME,
        [B.mix(_neg, "#000000", .28), _neg, B.mix(_neg, B.ZERO, .48), B.ZERO,
         B.mix(_acc, B.ZERO, .48), _acc, B.mix(_acc, "#000000", .28)], N=257)

    cases = {init: load_case(init) for init, _, _, _ in INITS}
    cm = B.time_cmap(REGIME)
    tmax = 500.
    norm_t = Normalize(0., tmax if tmax > 0 else B.DT)

    fig = plt.figure(figsize=(B.FIG_W, 7.50))
    gs = fig.add_gridspec(3, 3, left=.075, right=.905, top=.885, bottom=.045,
                          wspace=.10, hspace=.20)
    grid = [[None] * 3 for _ in range(3)]
    temp_im = None

    for j, (init, label, color, ct) in enumerate(INITS):
        c = cases[init]

        ax0 = fig.add_subplot(gs[0, j])
        B.FIELD_CMAP = B.thermal_palette()
        temp_im = B.draw_field(ax0, c["T1"])
        B.letter(ax0, f"({chr(97 + j)})")
        w2 = c["W2"]
        if 0 < w2 < 0.005:
            exp = int(np.floor(np.log10(w2)))
            w2_tex = f"{w2 / 10**exp:.2f}\\times10^{{{exp}}}"
        else:
            w2_tex = f"{w2:.2f}"
        ax0.set_title(f"{label} → {ct} roll\n" + rf"$W_1={c['W1']:.2f},\ W_2={w2_tex}$",
                      fontsize=8.6, pad=3.5, color=B.INK)
        grid[0][j] = ax0

        ax1 = fig.add_subplot(gs[1, j])
        B.draw_flow(ax1, c["u1"] * c["su"], c["v1"] * c["sv"])
        B.letter(ax1, f"({chr(100 + j)})")
        grid[1][j] = ax1

        ax2 = fig.add_subplot(gs[2, j])
        ax2.scatter(c["a"], c["b"], c=c["t"], norm=norm_t, cmap=cm, s=1.05,
                    alpha=.88, linewidths=0, rasterized=True)
        B.axes_style(ax2)
        ax2.set_box_aspect(1.)
        ax2.margins(.04)
        ax2.locator_params(axis="both", nbins=4)
        ax2.set_xlabel(r"$z(a_1)$", labelpad=1.5)
        if j == 0:
            ax2.set_ylabel(r"$z(a_2)$", labelpad=1.5)
        B.letter(ax2, f"({chr(103 + j)})")
        grid[2][j] = ax2

    grid[0][0].set_ylabel(r"$T^{(1)}$", fontsize=9.5, labelpad=4)
    grid[1][0].set_ylabel(r"$(u,v)^{(1)}$", fontsize=9.5, labelpad=4)
    grid[2][0].set_ylabel(r"$z(a_2)$", fontsize=9.5, labelpad=6)

    fig.text(0.5, 0.985, RA_LABEL, ha="center", va="top", fontsize=9.5)


    B.field_colorbar(fig, temp_im, grid[0][2])


    p = grid[2][2].get_position()
    cax = fig.add_axes([p.x1 + .010, p.y0, .008, p.height])
    cb = fig.colorbar(ScalarMappable(norm=norm_t, cmap=cm), cax=cax)
    cb.ax.tick_params(labelsize=8.5, length=2, width=.5, pad=2)
    cb.outline.set_linewidth(.5)
    cb.set_label(r"$\Delta t/t_f$", fontsize=8.8, labelpad=2)

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    out = PDF_DIR / "figS11.pdf"
    fig.savefig(out, dpi=360, facecolor="white")
    plt.close(fig)
    print("->", out)


if __name__ == "__main__":
    main()
