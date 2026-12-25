import os, sys, csv, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator
from matplotlib.lines import Line2D

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = _HERE
PDF_DIR = os.path.abspath(os.path.join(ROOT, "..", "figures"))
os.makedirs(PDF_DIR, exist_ok=True)
sys.path.insert(0, _HERE)
import plot_style as _ps
_ps.apply(); _ps.ALSO_PDF = False

INK = "#171717"
T = [1.3325e4, 2.25e6, 6.2e8]

SEG = [("R3", T[0], T[1], "#D6A54C"), ("R4", T[1], T[2], "#D97E73")]
XLIM = (T[0], T[2])


def seg_of(ra):
    for name, lo, hi, c in SEG:
        if lo <= ra < hi:
            return name, c
    return "R4", SEG[-1][3]


def load(path, ct_col):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        ct = r[ct_col].strip()
        ct = {"单胞": "single", "双胞": "double"}.get(ct, ct)
        rows.append(dict(ra=float(r["Ra"]), W1=float(r["W1"]), W2=float(r["W2"]),
                         S=float(r["W1+W2"]), ct=ct))
    rows.sort(key=lambda x: x["ra"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ct", default="W1_celltype")
    a = ap.parse_args()

    csv_path = a.csv if os.path.isabs(a.csv) else os.path.join(ROOT, a.csv)
    rows = load(csv_path, a.ct)
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 6.1), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.910, bottom=0.085, top=0.945, hspace=0.16)

    for ax, key, ylab, tag, ymax in (
            (axes[0], "W1", r"$W_1$", "(a)", 1.05),
            (axes[1], "W2", r"$W_2$", "(b)", 0.42),
            (axes[2], "S", r"$W_1+W_2$", "(c)", 1.05)):
        ax.set_xscale("log")
        ax.set_xlim(*XLIM)
        for name, lo, hi, c in SEG:
            ax.axvspan(lo, hi, color=c, alpha=0.105, lw=0, zorder=0)
        for t in T:
            ax.axvline(t, color=INK, ls=(0, (3.2, 2.8)), lw=0.65, alpha=0.70, zorder=1)

        for name, lo, hi, c in SEG:
            sub = [r for r in rows if (lo <= r["ra"] < hi) or
                   (name == "R4" and abs(r["ra"] - hi) <= 1e-9 * hi)]
            if not sub:
                continue
            xs = [r["ra"] for r in sub]
            ys = [r[key] for r in sub]
            if tag == "(a)":
                for ct, mk in (("single", "o"), ("double", "s")):
                    s2 = [r for r in sub if r["ct"] == ct]
                    if s2:
                        ax.scatter([r["ra"] for r in s2], [r[key] for r in s2],
                                   s=9, marker=mk, c=c, lw=0, alpha=0.9, zorder=4)
            else:
                ax.scatter(xs, ys, s=9, marker="o", c=c, lw=0, alpha=0.9, zorder=4)

        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=12))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylab, fontsize=9.8, labelpad=6)
        for sp in ax.spines.values():
            sp.set_color(INK); sp.set_linewidth(0.7)
        ax.tick_params(which="major", direction="in", top=True, right=True,
                       length=3.0, width=0.65, labelsize=8.3)
        ax.tick_params(which="minor", direction="in", top=True, right=True,
                       length=1.6, width=0.45)
        ax.grid(False)

        box = dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=1.0)
        for name, lo, hi, c in SEG:
            xm = np.sqrt(lo * hi)
            ax.text(xm, ymax * 0.93, name, ha="center", va="center",
                    fontsize=8.1, color=c, bbox=box, zorder=6)
        for t, lab, dx, ha in ((T[0], r"$T_{\mathrm{on}}$", 1.16, "left"),
                               (T[1], r"$T_{\mathrm{re}}$", 1.03, "center"),
                               (T[2], r"$T_{\mathrm{dis}}$", 0.84, "right")):
            ax.text(t * dx, ymax * 0.94, lab, ha=ha, va="center",
                    fontsize=8.2, color=INK, bbox=box, zorder=6)
        ax.text(-0.085, 1.015, tag, transform=ax.transAxes,
                fontsize=10, fontweight="bold", ha="left", va="bottom")

    axes[2].set_xlabel(r"$Ra$", fontsize=10.2, labelpad=5)

    h = [Line2D([], [], marker="o", ls="none", ms=4.0, mfc="#777777", mec="none", label="single"),
         Line2D([], [], marker="s", ls="none", ms=4.0, mfc="#777777", mec="none", label="double")]
    axes[0].legend(handles=h, frameon=False, fontsize=8.2, loc="center right",
                   bbox_to_anchor=(0.995, 0.30))

    out = os.path.join(PDF_DIR, a.out)
    if not out.lower().endswith(".pdf"):
        out += ".pdf"
    _ps.save(fig, out, dpi=600)
    print("->", out, len(rows))


if __name__ == "__main__":
    main()
