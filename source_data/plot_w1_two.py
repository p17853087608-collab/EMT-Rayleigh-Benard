import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter
from matplotlib.lines import Line2D

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = _HERE
PDF_DIR = os.path.abspath(os.path.join(ROOT, "..", "figures"))
os.makedirs(PDF_DIR, exist_ok=True)
sys.path.insert(0, _HERE)
import plot_style as _ps
_ps.apply(); _ps.ALSO_PDF = False

INK = "#171717"
T_ON, T_RE, T_DIS = 1.3325e4, 2.25e6, 6.2e8
DS = [("0 init", "#3B6EA5", "R3R4_W1W2_celltype.csv", "W1_celltype"),
      ("single init", "#C0392B", "table_W1W2_A_dT_celltype.csv", "W1_celltype"),
      ("double init", "#D99A2B", "Ra_W1W2_A_dT_celltype.csv", "celltype_W1")]


def load():
    out = []
    for name, c, path, col in DS:
        with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                ct = {"单胞": "single", "双胞": "double"}.get(r[col].strip(), r[col].strip())
                out.append(dict(name=name, c=c, ra=float(r["Ra"]), W1=float(r["W1"]), ct=ct))
    tgt = [r["ra"] for r in out if r["name"] == "single init"]
    z = [r for r in out if r["name"] == "0 init"]
    pr = sorted((abs(np.log10(r["ra"] / t)), t, r["ra"], r) for t in tgt for r in z)
    tn, on, keep = set(), set(), set()
    for d, t, ora, r in pr:
        if t in tn or ora in on:
            continue
        keep.add(ora); tn.add(t); on.add(ora)
    return [r for r in out if r["name"] != "0 init" or r["ra"] in keep]


def main():
    rows = load()
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 4.35), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.905, bottom=0.145, top=0.930, hspace=0.10)

    for ax, tag, names in ((axes[0], "(a)", ["0 init"]),
                           (axes[1], "(b)", ["single init", "double init"])):
        ax.set_xscale("log"); ax.set_xlim(1.3e6, 7.0e6); ax.set_ylim(0, 1.05)
        ax.axvspan(1.3e6, T_RE, color="#D6A54C", alpha=0.06, lw=0, zorder=0)
        ax.axvspan(T_RE, 7.0e6, color="#D97E73", alpha=0.06, lw=0, zorder=0)
        ax.axvline(T_RE, color=INK, ls=(0, (3.2, 2.8)), lw=0.55, alpha=0.55, zorder=1)
        ax.text(T_RE * 1.04, 0.96, r"$T_{\mathrm{re}}$", fontsize=8.6,
                color=INK, ha="left", va="top", zorder=7)
        if tag == "(b)":
            vals={name:{r["ra"]:r["W1"] for r in rows if r["name"]==name and 1.3e6<=r["ra"]<=7e6} for name in names}
            left,right=vals.values()
            assert len(left)==33 and left.keys()==right.keys()
            ax.vlines(list(left),list(left.values()),[right[k] for k in left],lw=.55,color="#aaa196",zorder=2)
            ax.annotate(r"$5.6\times10^6$",xy=(5.6e6,left[5.6e6]),xytext=(5.6e6,.27),ha="center",fontsize=8,arrowprops=dict(arrowstyle="-",lw=.6,color=INK))
        for name, c, _, _ in DS:
            if name not in names:
                continue
            for ct, mk, s in (("double", "s", 14), ("single", "o", 10)):
                sub = [r for r in rows if r["name"] == name and r["ct"] == ct]
                if sub:
                    ax.scatter([r["ra"] for r in sub], [r["W1"] for r in sub], s=34 if name=="double init" else s,
                               marker=mk, facecolor="none" if name=="double init" else c,
                               edgecolor=c,lw=.95 if name=="double init" else 0,alpha=1,zorder=4)
        ax.set_ylabel(r"$W_1$", fontsize=9.8, labelpad=6)
        for sp in ax.spines.values():
            sp.set_color(INK); sp.set_linewidth(0.7)
        ax.tick_params(which="major", direction="in", top=False, right=False,
                       length=3.0, width=0.65, labelsize=8.3)
        ax.tick_params(which="minor", direction="in", top=False, right=False,
                       length=1.6, width=0.45)
        ax.xaxis.set_major_locator(FixedLocator([1.5e6, 2e6, 3e6, 4e6, 5e6, 6e6, 7e6]))
        ax.xaxis.set_major_formatter(FixedFormatter(
            [r"$1.5\times10^6$", r"$2\times10^6$", r"$3\times10^6$",
             r"$4\times10^6$", r"$5\times10^6$", r"$6\times10^6$", r"$7\times10^6$"]))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.grid(False)
        ax.text(-0.075, 1.015, tag, transform=ax.transAxes, fontsize=10,
                fontweight="bold", ha="left", va="bottom")

    axes[1].set_xlabel(r"$Ra$", fontsize=10.2, labelpad=5)
    h = [Line2D([], [], marker="s" if n=="double init" else "o", ls="none", ms=4.2, mfc="none" if n=="double init" else c, mec=c, label=n)
         for n, c, _, _ in DS]
    h += [Line2D([], [], marker="o", ls="none", ms=4.2, mfc="#777777", mec="none", label="single"),
          Line2D([], [], marker="s", ls="none", ms=4.4, mfc="#777777", mec="none", label="double")]
    fig.legend(handles=h, frameon=False, fontsize=7.4, ncol=5,
               loc="upper center", bbox_to_anchor=(0.50, 0.998))

    out = os.path.join(PDF_DIR, "fig8.pdf")
    _ps.save(fig, out, dpi=600)
    n0 = sum(1 for r in rows if r["name"] == "0 init")
    n1 = sum(1 for r in rows if r["name"] == "single init")
    n2 = sum(1 for r in rows if r["name"] == "double init")
    print("->", out, f"| 0init={n0}, single={n1}, double={n2}")


if __name__ == "__main__":
    main()
