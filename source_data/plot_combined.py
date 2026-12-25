import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
from matplotlib.lines import Line2D

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = _HERE
PDF_DIR = os.path.abspath(os.path.join(ROOT, "..", "figures"))
os.makedirs(PDF_DIR, exist_ok=True)
sys.path.insert(0, _HERE)
import plot_style as _ps
_ps.apply(); _ps.ALSO_PDF = False
matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                             "mathtext.fontset": "stix"})

INK = "#171717"
T_ON, T_RE, T_DIS = 1.3325e4, 2.25e6, 6.2e8
BAND = [("R3", T_ON, T_RE, "#D6A54C"), ("R4", T_RE, T_DIS, "#D97E73")]
DS = [("0 init", "#3B6EA5", "R3R4_W1W2_celltype.csv", "W1_celltype"),
      ("single init", "#C0392B", "table_W1W2_A_dT_celltype.csv", "W1_celltype"),
      ("double init", "#D99A2B", "Ra_W1W2_A_dT_celltype.csv", "celltype_W1")]


def load():
    out = []
    for name, c, path, col in DS:
        for r in csv.DictReader(open(os.path.join(ROOT, path), encoding="utf-8-sig")):
            ct = {"单胞": "single", "双胞": "double"}.get(r[col].strip(), r[col].strip())
            out.append(dict(name=name, color=c, ra=float(r["Ra"]),
                            W1=float(r["W1"]), W2=float(r["W2"]),
                            S=float(r["W1+W2"]), ct=ct))
    return out


def match_0init(rows, targets):
    zero = [r for r in rows if r["name"] == "0 init"]
    pairs = []
    for t in targets:
        for r in zero:
            pairs.append((abs(np.log10(r["ra"] / t)), t, r["ra"], r))
    pairs.sort()
    tn, on, keep = set(), set(), []
    for d, t, ora, r in pairs:
        if t in tn or ora in on:
            continue
        keep.append((t, ora, r)); tn.add(t); on.add(ora)
    keep.sort(key=lambda x: x[0])
    with open(os.path.join(ROOT, "paired_0init45.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Ra_target", "Ra_0init", "dist_pct", "W1", "W2", "celltype"])
        for t, ora, r in keep:
            w.writerow([f"{t:.6g}", f"{ora:.6g}", f"{100 * abs(ora - t) / t:.2f}",
                        f"{r['W1']:.6f}", f"{r['W2']:.6f}", r["ct"]])
    return {ora for _, ora, _ in keep}


def main():
    rows = load()
    targets = [r["ra"] for r in rows if r["name"] == "single init"]
    keep0 = match_0init(rows, targets)
    rows = [r for r in rows if r["name"] != "0 init" or r["ra"] in keep0]
    fig, axes = plt.subplots(4, 1, figsize=(8.0, 8.05), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.910, bottom=0.080, top=0.940, hspace=0.16)

    for ax, key, ylab, tag, ylim in (
            (axes[0], "W1", r"$W_1$", "(a)", (0, 1.05)),
            (axes[1], "W2", r"$W_2$", "(b)", (0, 0.42)),
            (axes[2], "S", r"$W_1+W_2$", "(c)", (0, 1.05))):
        ax.set_xscale("log"); ax.set_xlim(T_ON, T_DIS)
        for _, lo, hi, c in BAND:
            ax.axvspan(lo, hi, color=c, alpha=0.105, lw=0, zorder=0)
        for t in (T_ON, T_RE, T_DIS):
            ax.axvline(t, color=INK, ls=(0, (3.2, 2.8)), lw=0.65, alpha=0.70, zorder=1)

        for name, c, _, _ in DS:
            for ct, mk, s, mew in (("double", "s", 16, 0.35), ("single", "o", 9, 0)):
                sub = [r for r in rows if r["name"] == name and r["ct"] == ct]
                if sub:
                    ax.scatter([r["ra"] for r in sub], [r[key] for r in sub],
                               s=s, marker=mk, c=c, lw=mew,
                               edgecolors="white" if mew else "none",
                               alpha=0.9, zorder=4 if ct == "double" else 5)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab, fontsize=9.8, labelpad=6)
        _deco(ax, ylim[1], tag)


    axd = axes[3]
    axd.set_xscale("log"); axd.set_xlim(T_ON, T_DIS)
    for _, lo, hi, c in BAND:
        axd.axvspan(lo, hi, color=c, alpha=0.105, lw=0, zorder=0)
    for t in (T_ON, T_RE, T_DIS):
        axd.axvline(t, color=INK, ls=(0, (3.2, 2.8)), lw=0.65, alpha=0.70, zorder=1)
    off = {"0 init": 0.08, "single init": 0.0, "double init": -0.08}
    for name, c, _, _ in DS:
        for ct, mk in (("single", "o"), ("double", "s")):
            sub = [r for r in rows if r["name"] == name and r["ct"] == ct]
            if sub:
                y = (1 if ct == "double" else 0) + off[name]
                axd.scatter([r["ra"] for r in sub], [y] * len(sub), s=14 if ct == "double" else 10,
                            marker=mk, c=c, lw=0, alpha=0.9, zorder=4)
    axd.axhline(0.5, color="#999999", lw=0.5, ls="-", alpha=0.6, zorder=1)
    axd.set_ylim(-0.25, 1.25)
    axd.set_yticks([0, 1]); axd.set_yticklabels(["single", "double"])
    axd.set_ylabel("state", fontsize=9.8, labelpad=6)
    _deco(axd, 1.25, "(d)")
    axd.set_xlabel(r"$Ra$", fontsize=10.2, labelpad=5)

    h = [Line2D([], [], marker="o", ls="none", ms=4.2, mfc=c, mec="none", label=n) for n, c, _, _ in DS]
    h += [Line2D([], [], marker="o", ls="none", ms=4.2, mfc="#777777", mec="none", label="single"),
          Line2D([], [], marker="s", ls="none", ms=4.4, mfc="#777777", mec="none", label="double")]
    axes[0].legend(handles=h, frameon=False, fontsize=7.4, loc="center right",
                   bbox_to_anchor=(0.995, 0.30))

    out = os.path.join(PDF_DIR, "figS10.pdf")
    _ps.save(fig, out, dpi=600)
    print("->", out, len(rows))


def _deco(ax, ytop, tag):
    for sp in ax.spines.values():
        sp.set_color(INK); sp.set_linewidth(0.7)
    ax.tick_params(which="major", direction="in", top=True, right=True,
                   length=3.0, width=0.65, labelsize=8.3)
    ax.tick_params(which="minor", direction="in", top=True, right=True,
                   length=1.6, width=0.45)
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(False)
    box = dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=1.0)
    for name, lo, hi, c in BAND:
        ax.text(np.sqrt(lo * hi), ytop * 0.93, name, ha="center", va="center",
                fontsize=8.1, color=c, bbox=box, zorder=6)
    for t, lab, dx, ha in ((T_ON, r"$T_{\mathrm{on}}$", 1.16, "left"),
                           (T_RE, r"$T_{\mathrm{re}}$", 1.03, "center"),
                           (T_DIS, r"$T_{\mathrm{dis}}$", 0.84, "right")):
        ax.text(t * dx, ytop * 0.94, lab, ha=ha, va="center",
                fontsize=8.2, color=INK, bbox=box, zorder=6)
    ax.text(-0.085, 1.015, tag, transform=ax.transAxes, fontsize=10,
            fontweight="bold", ha="left", va="bottom")


if __name__ == "__main__":
    main()
