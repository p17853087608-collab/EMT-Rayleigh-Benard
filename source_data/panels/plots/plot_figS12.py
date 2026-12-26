import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
ROOT = SRC.parent
sys.path.insert(0, str(HERE))
import build_fig34567_1 as B

DATA = SRC / "fig17" / "data" / "npy" / "fig9"
PDF_DIR = HERE.parent / "pdf"

REGIME = "R4"
RA_LABEL = r"$Ra = 3.0\times10^{6}$"
INITS = [
    ("zero", "Zero field"),
    ("single", "Single roll"),
    ("double", "Double roll"),
]


def load_case(init):
    base = DATA / init / "3e6" / "pod_analysis" / "svd_output_rg1"
    s = json.loads((base / "svd_summary.json").read_text(encoding="utf-8"))
    nx, ny, nf = int(s["nx"]), int(s["ny"]), int(s["N_fluid"])
    U = np.load(base / "svd_results" / "U.npy")
    u2 = U[:nf, 1].reshape(ny, nx).astype(float)
    v2 = U[nf:2 * nf, 1].reshape(ny, nx).astype(float)
    T2 = U[2 * nf:3 * nf, 1].reshape(ny, nx).astype(float)
    import pandas as pd
    data = Path(__file__).resolve().parents[2]
    ra = 3000000
    table = pd.read_csv(data / ("baseline_EMT.csv" if init == "zero" else "paired_EMT.csv"))
    row = table[table.Ra == ra]
    if init != "zero":
        row = row[row.start == init]
    if len(row) != 1:
        raise ValueError((ra, init))
    ef = row[["W1", "W2"]].to_numpy()[0]
    ps = np.load(base / "phase1_stats.npz", allow_pickle=True)
    su, sv = float(ps["global_rms_u"]), float(ps["global_rms_v"])
    return dict(u2=u2, v2=v2, T2=T2, su=su, sv=sv, W2=float(ef[1]))


def main():
    B.apply_style()
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
    _acc, _neg = B.REGIME[REGIME][1], B.NEG[REGIME]
    B.FIELD_CMAP = LinearSegmentedColormap.from_list(
        "regime_" + REGIME,
        [B.mix(_neg, "#000000", .28), _neg, B.mix(_neg, B.ZERO, .48), B.ZERO,
         B.mix(_acc, B.ZERO, .48), _acc, B.mix(_acc, "#000000", .28)], N=257)

    cases = {init: load_case(init) for init, _ in INITS}

    fig = plt.figure(figsize=(B.FIG_W, 5.00))
    gs = fig.add_gridspec(2, 3, left=.075, right=.905, top=.870, bottom=.055,
                          wspace=.10, hspace=.22)
    grid = [[None] * 3 for _ in range(2)]
    temp_im = None

    for j, (init, label) in enumerate(INITS):
        c = cases[init]

        ax0 = fig.add_subplot(gs[0, j])
        B.FIELD_CMAP = B.thermal_palette()
        temp_im = B.draw_field(ax0, c["T2"])
        B.letter(ax0, f"({chr(97 + j)})")
        ax0.set_title(f"{label}\n" + rf"$W_2={c['W2']:.2f}$",
                      fontsize=8.6, pad=3.5, color=B.INK)
        grid[0][j] = ax0

        ax1 = fig.add_subplot(gs[1, j])
        B.draw_flow(ax1, c["u2"] * c["su"], c["v2"] * c["sv"])
        B.letter(ax1, f"({chr(100 + j)})")
        grid[1][j] = ax1

    grid[0][0].set_ylabel(r"$T^{(2)}$", fontsize=9.5, labelpad=4)
    grid[1][0].set_ylabel(r"$(u,v)^{(2)}$", fontsize=9.5, labelpad=4)

    fig.text(0.5, 0.975, RA_LABEL, ha="center", va="top", fontsize=9.5)


    B.field_colorbar(fig, temp_im, grid[0][2])

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    out = PDF_DIR / "figS12.pdf"
    fig.savefig(out, dpi=360, facecolor="white")
    plt.close(fig)
    print("->", out)


if __name__ == "__main__":
    main()
