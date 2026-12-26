from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]/"src/fig17/code"
SRC = HERE.parent.parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC / "fig4567"))
import build_fig34567_1 as B

DATA9 = HERE.parent / "data" / "npy" / "fig9"
DATAS = HERE.parent / "data" / "npy" / "figS11"
PDF_DIR = Path(__file__).resolve().parents[1]/"pdf"

ROWS = [
    ("3e6", DATA9, r"$Ra=3.0\times10^{6}$"),
    ("2.55e6", DATAS, r"$Ra=2.55\times10^{6}$"),
]
INITS = [("zero", "Zero field", "#3B6EA5"), ("single", "Single roll", "#C0392B"),
         ("double", "Double roll", "#ae6e0f")]


def load_a2(base, ra, init):
    p = base / init / ra / "pod_analysis" / "svd_output_rg1" / "svd_results" / "time_coefficients.npy"
    tc = np.load(p).astype(float)
    return tc[:, 1]


def main():
    B.apply_style()
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(2, 3, figsize=(8.1, 4.85), sharex=True)
    fig.subplots_adjust(left=.128, right=.962, top=.87, bottom=.115, wspace=.40, hspace=.55)
    for i, (ra, base, ra_lab) in enumerate(ROWS):
        for j, (init, lab, color) in enumerate(INITS):
            ax = axes[i, j]
            a2 = load_a2(base, ra, init)
            t = np.arange(len(a2)) * 0.05
            ax.axvspan(0.0, 500.0, color="#888888", alpha=.16, lw=0)
            ax.axvline(500.0, color="#777777", ls="--", lw=.6)
            ax.axhline(0.0, color="#999999", lw=.4)
            ax.plot(t, a2, color=color, lw=.65, rasterized=True)
            ax.set_xlim(0,5000)
            ax.set_xticks([0,2500,5000])
            pad=.10*np.ptp(a2)
            ax.set_ylim(a2.min()-pad,a2.max()+pad)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.tick_params(axis="both", labelsize=10.1, length=2, pad=1.5)
            ax.grid(alpha=.15, lw=.3)
            ax.set_title(f"({chr(97+3*i+j)})  {lab}",fontsize=10,pad=20,color=B.INK)
            if j == 0:
                ax.set_ylabel(ra_lab + "\n" + r"$a_2(t)$", fontsize=10.3)
            if i == 1:
                ax.set_xlabel(r"$\Delta t/t_f$", fontsize=10.1)

            s_first = a2[:10000].std()
            s_last = a2[-10000:].std()
            s_full = a2.std()
            ax.text(.5,1.025,rf"$\sigma_2$   {s_first:.3g}  /  {s_last:.3g}  /  {s_full:.3g}",
                    transform=ax.transAxes, va="bottom", ha="center", fontsize=10.1, color="#35485a")
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    out = PDF_DIR / "figS13.pdf"
    fig.savefig(out, dpi=350, facecolor="white")
    plt.close(fig)
    print("->", out)


if __name__ == "__main__":
    main()
