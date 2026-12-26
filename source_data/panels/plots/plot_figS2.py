import csv
import io
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pypdf import PdfReader, PdfWriter, Transformation

_HERE = Path(__file__).resolve().parents[1]/"src/figS2"
DAT = _HERE / "data"
PDF_DIR = Path(__file__).resolve().parents[1]/"pdf"
sys.path.insert(0, str(_HERE))
import plot_style as _ps
_ps.apply()
plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","pdf.fonttype":42})
_ps.ALSO_PDF = False


VERDICT_COL = {"稳态": "#2F5D8C", "基本稳": "#E67E22", "不稳": "#C0392B"}
EN = {"稳态": "≤1%", "基本稳": "1–5%", "不稳": ">5%"}
BOUNDS = [1.28e2, 1.3325e4, 2.25e6, 6.2e8]
INFTY = 3e10
GAP_PT = 4.0
CASE_DIR = _HERE.parent / "fig2" / "cases"
ALL_RAS = ["1e1", "1e2", "1e3", "1e4", "1e5", "1e6", "1e7", "1e8", "1e9", "1e10"]
NSTEP_PER_TF = 17753.0
U_FF = 0.1 / np.sqrt(3.0)
_CACHE = {}


def load_case_arrays(ra):

    if ra in _CACHE:
        return _CACHE[ra]
    with np.load(CASE_DIR.parent / (ra + '.npz')) as fields:
        t = fields['step'] / NSTEP_PER_TF
        msk = (t >= 1000.0) & (t <= 6000.0)
        nu, u = fields['nu'][msk], fields['u'][msk]
    with np.load(CASE_DIR.parent / ('wall_' + ra + '.npz')) as fields:
        wall, L = fields['wall'], fields['L']
    _CACHE[ra] = dict(t=t[msk], nu=nu, u=u, wall=wall, L=L)
    return _CACHE[ra]


def _seg_max_relative(x, n=8):
    k = len(x) // n
    seg = np.array([x[i * k:(i + 1) * k].mean() for i in range(n)])
    return float(np.max(np.abs(100.0 * (seg - x.mean()) / abs(x.mean()))))


def load_summary():
    rows = []
    for ra in ALL_RAS:
        a = load_case_arrays(ra)
        nu, u, wall, L = a["nu"], a["u"], a["wall"], a["L"]
        k = len(nu) // 8
        dnu = _seg_max_relative(nu)
        seg_u = np.array([u[i * k:(i + 1) * k].mean() for i in range(8)])
        duff = float(100.0 * np.max(np.abs(seg_u - u.mean())) / U_FF)
        first = float(abs(100.0 * (nu[:k].mean() - nu.mean()) / abs(nu.mean())))
        mx = max(dnu, duff)
        verdict = "稳态" if mx <= 1.0 else ("基本稳" if mx <= 5.0 else "不稳")
        rows.append(dict(Ra=float(ra.replace("e", "E")), label=ra, verdict=verdict,
                         Nu_bulk=float(nu.mean()), Nu_wall=float(wall.mean()),
                         U_rms=float(u.mean()), L_mean=float(L.mean()),
                         L_abs=float(abs(L.mean())),
                         dNu_pct=dnu, dU_over_Uff_pct=duff,
                         dNu_first_pct=first))
    rows.sort(key=lambda r: r["Ra"])
    return rows


def style_summary(ax, ylab, title):
    ax.set_xscale("log")
    ax.set_xlim(6, INFTY)
    ax.set_xticks([1e2,1e5,1e8])
    for b in BOUNDS:
        ax.axvline(b, color="#999999", ls=(0, (3, 2)), lw=0.52, alpha=0.45, zorder=1)
    ax.grid(alpha=0.18, lw=0.525)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=8.3)
    ax.set_ylabel(ylab, fontsize=8.2)
    ax.set_title(title, fontsize=8.6, loc="left")


def build_summary_figure():
    rows = load_summary()
    ra = np.array([r["Ra"] for r in rows])
    verdict = np.array([r["verdict"] for r in rows])

    def col(k):
        return np.array([r[k] for r in rows], float)

    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.65))
    ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axes.ravel()


    nu_b, nu_w = col("Nu_bulk"), col("Nu_wall")
    ax_a.plot(ra, nu_b, "-o", color="#2F5D8C", lw=1.0, ms=3.6,
              mfc="#2F5D8C", mec="white", mew=0.3, label="bulk")
    ax_a.plot(ra, nu_w, "--s", color="#E67E22", lw=0.9, ms=4.0,
              mfc="none", mec="#E67E22", mew=0.9, label="wall")
    ax_a.axhline(1.0, color="#666666", ls=":", lw=0.7)
    ax_a.set_yscale("log")
    ax_a.legend(frameon=False, fontsize=8.15, loc="upper left")
    style_summary(ax_a, "Nu", "(a) Nusselt number")


    U = col("U_rms")
    ax_b.plot(ra, U, "-", color="#777777", lw=0.9, zorder=1)
    for v, c in VERDICT_COL.items():
        s = verdict == v
        if s.any():
            ax_b.plot(ra[s], U[s], "o", ms=3.6, mfc=c, mec="white", mew=0.3, zorder=3)
    ax_b.set_yscale("log")
    style_summary(ax_b, r"$\overline{U}_{\rm rms}^{\rm raw}$  (lattice units)", "(b) Mean RMS speed")


    Labs = col("L_abs")
    ax_c.plot(ra, Labs, "-", color="#777777", lw=0.9, zorder=1)
    for v, c in VERDICT_COL.items():
        for sgn, mk in ((1, "^"), (-1, "v")):
            s = (verdict == v) & (np.sign(col("L_mean")) == sgn) & (Labs > 0)
            if s.any():
                ax_c.plot(ra[s], Labs[s], mk, ms=3.6, mfc=c, mec="white", mew=0.3, zorder=3)
    ax_c.set_yscale("log")
    style_summary(ax_c, r"$|\overline{L}_{\rm avg}|/H_{\rm lat}$", "(c) Angular momentum")


    for ax, key, ylab, tag in (
            (ax_d, "dNu_pct", "Deviation (%)", "(d) Max. flux deviation"),
            (ax_e, "dU_over_Uff_pct", r"$\Delta U/U_f^{\rm lat}$ (%)",
             r"(e) Max. speed deviation"),
            (ax_f, "dNu_first_pct", "|First-segment deviation| (%)",
             "(f) First segment")):
        y = col(key)
        ax.plot(ra, y, "-", color="#999999", lw=0.9, zorder=1)
        for v, c in VERDICT_COL.items():
            s = verdict == v
            if s.any():
                ax.plot(ra[s], y[s], "o", ms=3.6, mfc=c, mec="white", mew=0.3, zorder=3)
        for th, cl in ((1, "#2F5D8C"), (5, "#C0392B")):
            ax.axhline(th, color=cl, ls="--" if th == 1 else ":", lw=0.8, alpha=0.85)
        ax.set_ylim(0, max(2.0, float(np.nanmax(y)) * 1.15))
        style_summary(ax, ylab, tag)
        ax.set_xlabel("Ra", fontsize=8.2)

    handles = [Line2D([], [], marker="o", linestyle="none", ms=3.2,
                      mfc=c, mec="white", mew=0.3,
                      label=f"{EN[v]} ({int((verdict == v).sum())})")
               for v, c in VERDICT_COL.items() if int((verdict == v).sum())]
    ax_f.legend(handles=handles, frameon=False, fontsize=8.15, loc="upper left")

    fig.tight_layout(pad=.42,h_pad=.7)
    return fig


RAS = ["1e5", "1e6", "1e7", "1e8", "1e9", "1e10"]
T0, T1 = 1000.0, 6000.0
NSEG_STD = 8
SEG_COUNTS = (4, 6, 8, 10, 12, 16, 20)
T_STARTS = np.arange(1000, 3001, 250)


def load_timeseries(ra):
    a = load_case_arrays(ra)
    return a["t"], a["nu"], a["u"]


def seg_means(x, n):
    k = len(x) // n
    return np.array([x[i * k:(i + 1) * k].mean() for i in range(n)])


def seg_dev(x, n):
    s = seg_means(x, n)
    return 100 * (s - x.mean()) / abs(x.mean())


def maxdev(x, n):
    d = seg_dev(x, n)
    return float(np.max(np.abs(d)))


def style_sens(ax, xlab, ylab, title):
    ax.grid(alpha=0.16, lw=0.525)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=8.3)
    ax.set_xlabel(xlab, fontsize=8.2)
    ax.set_ylabel(ylab, fontsize=8.2)
    ax.set_title(title, fontsize=8.5, loc="left")


def build_sensitivity_figure(label_offset=6):
    def L(k):
        return f"({chr(ord('a') + label_offset + k)})"

    cmap = plt.get_cmap("viridis")
    colors = dict(zip(RAS, ["#653476","#3856a0","#097b98","#19a278","#d08919","#c54224"]))

    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.85))
    ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axes.ravel()


    for ax, idx, name, title in ((ax_a, 1, "Nu", f"{L(0)} Flux by segment"),
                                 (ax_b, 2, "U", rf"{L(1)} Speed by segment")):
        for ra in RAS:
            t, nu, u = load_timeseries(ra)
            x = nu if idx == 1 else u
            d = seg_dev(x, NSEG_STD)
            ax.plot(np.arange(1, NSEG_STD + 1), d, "-o", ms=3.2, lw=0.9,
                    color=colors[ra], label=ra, mfc=colors[ra], mec="white", mew=0.3)
        for th, cl, ls in ((1, "#2F5D8C", "--"), (5, "#C0392B", ":")):
            ax.axhline(th, color=cl, ls=ls, lw=0.8, alpha=0.85)
            ax.axhline(-th, color=cl, ls=ls, lw=0.8, alpha=0.85)
        ax.axhspan(-1, 1, color="#2F5D8C", alpha=0.06, lw=0)
        ax.set_xlim(0.5, NSEG_STD + 0.5)
        ax.set_xticks(range(1, NSEG_STD + 1))
        ax.set_ylim(-5.5, 5.5)
        style_sens(ax, "Segment index", "Deviation (%)", title)


    for ax, idx, title in ((ax_c, 1, rf"{L(2)} Flux vs. count"),
                           (ax_d, 2, rf"{L(3)} Speed vs. count")):
        for ra in RAS:
            t, nu, u = load_timeseries(ra)
            x = nu if idx == 1 else u
            y = [maxdev(x, n) for n in SEG_COUNTS]
            ax.plot(SEG_COUNTS, y, "-o", ms=3.2, lw=0.9, color=colors[ra])
        for th, cl, ls in ((1, "#2F5D8C", "--"), (5, "#C0392B", ":")):
            ax.axhline(th, color=cl, ls=ls, lw=0.8, alpha=0.85)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([4,8,12,20])
        ax.set_xticklabels([str(n) for n in [4,8,12,20]], fontsize=8.2)
        _, top = ax.get_ylim()
        ax.set_ylim(0, max(5.4, top * 1.06))
        style_sens(ax, "Segment count", "Max. deviation (%)", title)


    for ax, idx, title in ((ax_e, 1, rf"{L(4)} Flux vs. start"),
                           (ax_f, 2, rf"{L(5)} Speed vs. start")):
        for ra in RAS:
            t, nu, u = load_timeseries(ra)
            x = nu if idx == 1 else u
            y = [maxdev(x[(t >= t0) & (t <= T1)], NSEG_STD) for t0 in T_STARTS]
            ax.plot(T_STARTS, y, "-o", ms=3.0, lw=0.9, color=colors[ra])
        for th, cl, ls in ((1, "#2F5D8C", "--"), (5, "#C0392B", ":")):
            ax.axhline(th, color=cl, ls=ls, lw=0.8, alpha=0.85)
        _, top = ax.get_ylim()
        ax.set_ylim(0, max(5.4, top * 1.06))
        ax.set_xticks([1000,2000,3000])
        style_sens(ax, r"Start time $t_0/t_f$",
                   "Max. deviation (%)", title)

    handles = [Line2D([], [], color=colors[ra], marker="o", ms=3.2, lw=0.9,
                      label=rf"$Ra=10^{{{int(ra[2:])}}}$") for ra in RAS]
    fig.legend(handles=handles, frameon=False, fontsize=8.4, ncol=6, columnspacing=1.05,handlelength=1.2,handletextpad=.35, loc="upper center")

    fig.tight_layout(pad=0.5,rect=(0,0,1,.909))
    return fig


def _figure_pdf_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def merge_vertical(top_buf, bottom_buf, gap_pt=GAP_PT):
    top = PdfReader(top_buf).pages[0]
    bottom = PdfReader(bottom_buf).pages[0]
    w1, h1 = float(top.mediabox.width), float(top.mediabox.height)
    w2, h2 = float(bottom.mediabox.width), float(bottom.mediabox.height)
    width = max(w1, w2)
    height = h1 + h2 + gap_pt
    writer = PdfWriter()
    page = writer.add_blank_page(width=width, height=height)
    page.merge_transformed_page(bottom, Transformation().translate((width - w2) / 2.0, 0.0))
    page.merge_transformed_page(top, Transformation().translate((width - w1) / 2.0, h2 + gap_pt))
    out = io.BytesIO()
    writer.write(out)
    out.seek(0)
    return out


def main():
    top_buf = _figure_pdf_bytes(build_summary_figure())
    bottom_buf = _figure_pdf_bytes(build_sensitivity_figure(label_offset=6))
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PDF_DIR / "figS2.pdf"
    with out_path.open("wb") as fh:
        fh.write(merge_vertical(top_buf, bottom_buf).getvalue())
    print("->", out_path)


if __name__ == "__main__":
    main()
