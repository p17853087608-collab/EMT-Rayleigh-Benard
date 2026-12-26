from pathlib import Path
import argparse
import csv
import io
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJ = HERE.parent
OUT = ROOT
SRC_FIG = PROJ / "src" / "fig4567" / "data" / "npy"
RG_DIR = ROOT / "data" / "rg"
ENT_CSV = ROOT / "data" / "fig2" / "fig2_dual_classical.csv"
FEATURES_CSV = PROJ / "data" / "all_Ra_features.csv"

DT, W, NFAST = 0.05, 5000, 10000
CLIP, ASINH_W = 3.0, 0.5
FIG_W = 7.087
INK, FRAME, FLOW_INK = "#27323A", "#727D84", "#405C6C"
COMP = {"R1": "#C97B4A", "R2": "#C4653F", "R3": "#3F6FA8",
        "R4": "#3E7E8C", "R5": "#7F9B4A"}
FIELD_CMAP = LinearSegmentedColormap.from_list(
    "shared_no_warm_red", ["#6680A6", "#F6F7F9", "#66877F"], N=257)

RG_BINS = (1, 2, 4, 8, 16, 32)
RG_FIT_MAX_B = 4

RG_SERIES = {
    "T1": ("W2", [(1, 110.0, "1.10e2"), (2, 160.0, "1.6e2"),
                  (3, 122.0, "1.22e2"), (4, 123.0, "1.23e2"),
                  (5, 128.0, "1.28e2")]),
    "T2": ("W1", [(1, 12800.0, "1.28e4"), (2, 12000.0, "1.2e4"),
                  (3, 13275.0, "1.3275e4"), (4, 10000.0, "1e4"),
                  (5, 13325.0, "1.3325e4")]),

    "T3": ("W1", [(1, 2200000.0, "2.2e6"), (2, 2250000.0, "2.25e6"),
                  (3, 2300000.0, "2.3e6"), (4, 2500000.0, "2.5e6"),
                  (5, 3125000.0, "3.125e6")]),
    "T4": ("W1", [(1, 617500000.0, "6.175e8"), (2, 620000000.0, "6.2e8"),
                  (3, 652500000.0, "6.525e8"), (4, 682500000.0, "6.825e8"),
                  (5, 850000000.0, "8.5e8")]),
}
RG_PTS, RG_FITS = {}, {}
ENT_RA, ENT_SEG, ENT_S = np.array([]), np.array([]), np.array([])
_OMAP = {"R1": "S1", "R2": "S2", "R3": "S3", "R4": "S4", "R5": "S5"}
OPTIONS = argparse.Namespace(gamma=1., nx=None, ny=None, density=.72,
    seeds=8, arrows=9, linewidth=.65, dpi=360, preview=False)


POS = {"R1": "#6F91B8", "R2": "#74AD90", "R3": "#D6A54C", "R4": "#D97E73", "R5": "#8E7EB5"}
NEG = {"R1": "#C99475", "R2": "#B58070", "R3": "#6F91B8", "R4": "#5F9B9A", "R5": "#94A777"}
ZERO = "#D8DEDA"

REGIME = {
    "R1": ("conduction", POS["R1"]),
    "R2": ("multimode", POS["R2"]),
    "R3": ("single-mode dominated", POS["R3"]),
    "R4": ("transitional", POS["R4"]),
    "R5": ("high-Ra regime", POS["R5"]),
}

CFG = {
    "fig3": dict(spa=["5e1"], mode=0, phase=["1.84e1", "1e2", "1.23e2", "1.28e2"],
                 theme="R1", row1=None),
    "fig4": dict(spa=["5.5e2"], mode=0, phase=["2.5e2", "3.87e2", "1.5e3", "7e3"],
                 theme="R2", row1=("T1", "R2")),
    "fig5": dict(spa=["1.4e4", "1e5", "1.72e5", "1e6"], mode=0,
                 phase=["1.4e4", "1e5", "1.72e5", "1e6"], theme="R3", row1=("T2", "R3")),
    "fig6": dict(spa=["3.125e6", "7.25e6", "2.25e7", "5.8e8"], mode=1,
                 phase=["3.125e6", "7.25e6", "2.25e7", "5.8e8"], theme="R4", row1=("T3", "R4")),
    "fig7": dict(spa=["7.5e8", "1e9", "5e9", "1e10"], mode=1,
                 phase=["7.5e8", "1e9", "5e9", "1e10"], theme="R5", row1=("T4", "R5")),
}


def apply_style():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
        "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": FRAME,
        "axes.linewidth": .65, "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 8.6, "ytick.labelsize": 8.6,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "axes.grid": False, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.unicode_minus": True,
    })


def mix(c1, c2, t):
    a = np.array(matplotlib.colors.to_rgb(c1))
    b = np.array(matplotlib.colors.to_rgb(c2))
    return tuple(a + (b - a) * t)


def shades(base, k):

    cm = LinearSegmentedColormap.from_list("rg_shades", [
        mix(base, "#FFFFFF", .38), base, mix(base, "#000000", .24)])
    return cm(np.linspace(.08, 1., k)) if k > 1 else [base]


def axes_style(ax):
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color(FRAME)
        spine.set_linewidth(.65)
    ax.tick_params(colors=INK, top=False, right=False, length=2.5, width=.65)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def letter(ax, text):
    ax.text(-.085, 1.045, text, transform=ax.transAxes, ha="left",
            va="bottom", fontsize=9.5, fontweight="bold", color=INK)


def load_mode(fig, lb, k):


    b = Path(pod(fig, lb))
    with (b / "svd_summary.json").open(encoding="utf-8") as f:
        summary = json.load(f)
    n_fluid = int(summary["N_fluid"])
    if OPTIONS.nx is not None:
        nx, ny = OPTIONS.nx, OPTIONS.ny
    else:


        nx = ny = int(round(np.sqrt(n_fluid)))
        if nx * ny != n_fluid:
            raise ValueError("Non-square N_fluid: supply --nx and --ny explicitly.")
    if nx * ny != n_fluid:
        raise ValueError(f"nx*ny={nx*ny} does not match N_fluid={n_fluid} in {b}")
    u_matrix = np.load(b / "svd_results" / "U.npy", mmap_mode="r")
    if u_matrix.ndim != 2 or u_matrix.shape[0] != 3 * n_fluid:
        raise ValueError(f"Expected U shape [3*N_fluid, modes], found {u_matrix.shape}")
    if not 0 <= k < u_matrix.shape[1]:
        raise ValueError(f"Mode index {k} is absent in {b}")
    mode = np.array(u_matrix[:, k], dtype=float)
    del u_matrix
    comps = [mode[i*n_fluid:(i+1)*n_fluid].reshape(ny, nx) for i in range(3)]
    try:
        target = float(lb)
        scales = None
        with open(FEATURES_CSV, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    if abs(float(r["Ra"]) - target) <= 1e-9 * max(1.0, abs(target)):
                        scales = (float(r["urms"]), float(r["vrms"]), float(r["Trms"]))
                        break
                except (KeyError, ValueError):
                    continue
        if scales is not None:
            comps = [comps[i] * scales[i] for i in range(3)]
    except (OSError, ValueError):
        pass
    return comps


def phase_with_time(fig, lb):
    a, b = phase_series(fig, lb)

    return a, b, np.arange(len(a), dtype=float) * DT


def draw_field(ax, field):

    rms = np.sqrt(np.mean(field ** 2)) or 1.0
    shown = asinh_show(field / rms)
    im = ax.imshow(shown, origin="lower", extent=(0., OPTIONS.gamma, 0., 1.),
        cmap=FIELD_CMAP, vmin=-1, vmax=1, aspect="equal", interpolation="nearest")
    ax.set(xticks=[], yticks=[])
    axes_style(ax)
    return im


def draw_flow(ax, u, v):


    y = np.linspace(0., 1., u.shape[0])
    x = np.linspace(0., OPTIONS.gamma, u.shape[1])
    x, y, u, v = _check(x, y, u, v)
    axes_style(ax)
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal",
           xticks=[], yticks=[])
    speed = np.ma.hypot(u, v)
    if speed.count() == 0:
        raise ValueError("Velocity field has no finite data.")
    scale = float(speed.max())
    if scale == 0:
        ax.text(.5, .5, "zero vector field", transform=ax.transAxes,
                ha="center", va="center", fontsize=7)
        return {"stream": None, "arrows": []}
    old_ids = {id(p) for p in ax.patches}

    stream = ax.streamplot(x, y, u/scale, v/scale, color=FLOW_INK,
        density=OPTIONS.density, start_points=regular_seeds(x, y, (OPTIONS.seeds, OPTIONS.seeds)),
        linewidth=OPTIONS.linewidth, arrowsize=.6, minlength=.16, maxlength=3.5,
        integration_direction="both", broken_streamlines=True, zorder=2)
    added = [p for p in ax.patches if id(p) not in old_ids]
    heads = _replace_heads(ax, stream, added, x, y, FLOW_INK, budget=OPTIONS.arrows)
    return {"stream": stream, "arrows": heads}


def field_colorbar(fig, im, ax):
    p = ax.get_position()
    cax = fig.add_axes([p.x1 + .007, p.y0, .007, p.height])
    values = np.array([-3., -1.5, 0., 1.5, 3.])
    cb = fig.colorbar(im, cax=cax, ticks=asinh_show(values))
    cb.ax.set_yticklabels(["−3", "−1.5", "0", "1.5", "3"])
    cb.ax.tick_params(labelsize=8.5, length=1.8, width=.5, pad=1.5)
    cb.outline.set_linewidth(.5)
    return cb


def _rg_fit(x, y, mask):

    a, c = np.polyfit(x[mask], y[mask], 1)
    resid = y[mask] - (a * x[mask] + c)
    ss_tot = float(np.sum((y[mask] - y[mask].mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 1.0
    return float(a), float(c), r2


def draw_rg(ax, tag, theme):


    rows = RG_PTS[tag]
    obs = r"$W_2$" if rows[0]["序参量"].strip() in ("W₂", "W2") else r"$W_1$"
    orders = sorted({int(r["绘制序(1=最弯)"]) for r in rows})
    curves = []
    for od in orders:
        group = sorted([r for r in rows if int(r["绘制序(1=最弯)"]) == od],
                       key=lambda r: int(r["b"]))
        x = np.array([float(r["ln_b"]) for r in group])
        y = np.array([float(r["ln_W"]) for r in group])
        fitm = np.zeros(len(x), dtype=bool)
        fitm[:3] = True
        a, c, r2 = _rg_fit(x, y, fitm)
        curves.append(dict(od=od, group=group, x=x, y=y, fitm=fitm,
                           a=a, c=c, r2=r2))

    by_ra = sorted(range(len(curves)), key=lambda i: float(curves[i]["group"][0]["Ra标签"]))
    palette = ['#81acc7','#457fa5','#6599ba','#30678e','#91b9ce']
    scale = {'T1':1,'T2':1e4,'T3':1e6,'T4':1e8}[tag]
    for rank,i in enumerate(by_ra):
        cv=curves[i]
        cv["focus"]=float(cv["group"][0]["Ra标签"])==TRANS_RA[tag]
        cv["symbol"]=['o','s','^','D','v'][rank]
        if cv["focus"]:
            palette[rank]='#062d50'
    assert sum(c['focus'] for c in curves)==1
    for rank, i in enumerate(by_ra):
        curves[i]["color"] = palette[rank]
    split=tag in ('T2','T4')
    if split:
        pos=ax.get_position()
        ax.set_position([pos.x0,pos.y0,pos.width,.68*pos.height])
        top=ax.figure.add_axes([pos.x0,pos.y0+.755*pos.height,pos.width,.245*pos.height])
        top.spines['bottom'].set_visible(False)
        ax.spines['top'].set_visible(False)
        top.set_xticks([])
        for panel,y0 in ((top,0),(ax,1)):
            for x0 in (0,1):
                panel.plot([x0-.013,x0+.013],[y0-.016*pos.height/panel.get_position().height,y0+.016*pos.height/panel.get_position().height],
                           transform=panel.transAxes,clip_on=False,lw=.75,color=INK)
        if tag=='T2':
            top.set_ylim(-.004,.004)
            top.set_yticks([0])
            ax.set_ylim(-.413,-.376)
        else:
            top.set_ylim(-.039,-.006)
            top.set_yticks([-.03,-.01])
            ax.set_ylim(-.54,-.35)
    for i in by_ra:
        cv=curves[i]
        x,y,col=cv['x'],cv['y'],cv['color']
        hot=cv['focus']
        target=top if split and y[0]>-.1 else ax
        label='%g'%(float(cv['group'][0]['Ra标签'])/scale)
        marker=cv['symbol']
        ax.plot([],[],color=col,marker=marker,ms=4,lw=1.2,label=label)
        for l,h,ls in [(0,2,'-'),(2,5,(0,(3,2)))]:
            xx=x[[l,h]]
            target.plot(xx,cv['a']*xx+cv['c'],ls=ls,lw=1.45 if hot else .83,color=col,zorder=5 if hot else 2)
        for sel,fill in [(slice(3),col),(slice(3,None),'white')]:
            target.plot(x[sel],y[sel],ls='none',marker=marker,mec=col,mfc=fill,mew=.8,ms=4 if hot else 3.2,zorder=7 if hot else 4)
        if split:
            assert y.min()>target.get_ylim()[0] and y.max()<target.get_ylim()[1]
    for panel in ([ax,top] if split else [ax]):
        panel.set_xlim(-.08,3.55)
        panel.tick_params(labelsize=8.1)
    ax.set_xlabel(r'$\ln b$',labelpad=1)
    ax.set_ylabel(r'$\ln W_2$' if tag=='T1' else r'$\ln W_1$',labelpad=2)
    (top if split else ax).set_title(rf'Coarse-graining near $T_{tag[1]}$')
    ax._up=top if split else ax


TRANS_RA = {"T1": 128.0, "T2": 1.3325e4, "T3": 2.25e6, "T4": 6.2e8}
TRANS_SEG = {"T1": ("S1", "S2"), "T2": ("S2", "S3"),
             "T3": ("S3", "S4"), "T4": ("S4", "S5")}


def draw_entropy(ax, tag, rk, theme):

    rc = TRANS_RA[tag]
    m = (ENT_RA >= rc / 10 ** 0.3) & (ENT_RA <= rc * 10 ** 0.3)
    x, y, seg = ENT_RA[m], ENT_S[m], ENT_SEG[m]
    if len(x) < 6:
        raise ValueError(f"Too few entropy rows around {tag} for {rk}")
    order = np.argsort(x)
    x, y, seg = x[order], y[order], seg[order]


    d = min(np.log10(rc / x[0]), np.log10(x[-1] / rc))
    keep = (x >= rc / 10 ** d) & (x <= rc * 10 ** d)
    x, y, seg = x[keep], y[keep], seg[keep]
    lo, hi = float(x[0]), float(x[-1])

    if tag=='T4':
        v=x/1e8
        ax.vlines(v,0,y,lw=.8,color='#90b3c9')
        ax.scatter(v,y,s=10,color='#457fa5',zorder=3)
        ax.scatter([6.2],y[x==rc],s=27,color='#062d50',zorder=4,marker='D')
        ax.set(xlim=(4.94,7.68),ylim=(0,2.19),xticks=[5,5.6,6.2,7,7.6],
               xlabel=r'$Ra/10^8$',ylabel=r'$S_{\rm EM}$ (nat)',title='Entropy at each sampled $Ra$')
        ax.annotate(r'$T_4$',xy=(6.2,y[x==rc][0]),xytext=(5.71,1.83),arrowprops=dict(arrowstyle='-',color=INK,lw=.7))
        ax.grid(axis='y',color='#dfebf1',lw=.5)
        ax.set_axisbelow(True)
        return
    pre_seg = TRANS_SEG[tag][0]
    prev = [k for k, v in _OMAP.items() if v == pre_seg]
    pre_col = REGIME[prev[0]][1] if prev else "#8A949C"

    before = seg == pre_seg

    ax.plot(x[before], y[before], "o-", color="#126286", lw=1.0,
            ms=2.6, mec="white", mew=.3, zorder=3, label="before")
    ax.plot(x[~before], y[~before], "o-", color="#126286", lw=1.1,
            ms=2.6, mec="white", mew=.3, zorder=4, label="after")


    ax.axvline(rc, color="#22303A", lw=1.0, ls=(0, (4, 2)), zorder=5)
    ytop = np.nanmax(y)
    ybot = np.nanmin(y)

    ax2 = ax.twinx()
    ax2.plot(x, dS_dlnx(x, y), "-", color="#a1492f", lw=.78, zorder=2, alpha=.80)


    h_t = Line2D([], [], color="#22303A", lw=1.0, ls=(0, (4, 2)))
    h_s = Line2D([], [], color="#126286", lw=1.1, marker="o", ms=2.6,
                 mec="white", mew=.3)
    h_d = Line2D([], [], color="#a1492f", lw=.9)
    ax.legend([h_t, h_s, h_d],
              [rf"$T_{tag[1]}$", r"$S_{\rm EM}$", r"$\Delta S_{\rm EM}/\Delta\ln Ra$"],
              loc="upper center", bbox_to_anchor=(.5, -.285), ncol=3,
              frameon=False, fontsize=8.5, handlelength=1.5,
              columnspacing=.9, handletextpad=.35, borderaxespad=0.)

    log_lo, log_hi = np.log10(lo), np.log10(hi)
    log_pad = 0.02 * (log_hi - log_lo)
    ax.set(xscale="log", xlim=(10 ** (log_lo - log_pad), 10 ** (log_hi + log_pad)),
           xlabel=r"$Ra$",
           ylabel=r"$S_{\rm EM}$ (nat)", title=rf"Spectral entropy near $T_{tag[1]}$")
    ax.set_ylim(ybot - .08 * (ytop - ybot or 1), ytop + .22 * (ytop - ybot or 1))
    ax.xaxis.set_major_locator(mticker.FixedLocator([lo, rc, hi]))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: r"$%g\times10^{%d}$"
        % (v / 10.0 ** int(np.floor(np.log10(v))), int(np.floor(np.log10(v))))))
    ax2.set_ylabel(r"$\Delta S_{\rm EM}/\Delta\ln Ra$", labelpad=3)
    axes_style(ax)
    axes_style(ax2)
    ax.tick_params(axis="y", right=False, colors="#126286")
    ax.yaxis.label.set_color("#126286")
    ax2.yaxis.label.set_color("#a1492f")
    ax2.tick_params(axis="y", left=False, right=False, colors="#a1492f")
    return ax2


def spatial_quad(fig, gs, row, fields, labels, ra_label, letters):

    axs = [fig.add_subplot(gs[row, j]) for j in range(4)]
    u, v, temperature = fields
    for ax, f, lab, lt in zip(axs[:3], [temperature, u, v], labels[:3], letters[:3]):
        im = draw_field(ax, f)
        ax.text(.5, -.075, lab, transform=ax.transAxes, ha="center", va="top", fontsize=8.5)
        letter(ax, lt)
    draw_flow(axs[3], u, v)
    axs[3].text(.5, -.075, labels[3], transform=axs[3].transAxes, ha="center", va="top", fontsize=8.5)
    letter(axs[3], letters[3])
    axs[0].set_title(ra_label, fontsize=8.7, pad=4)
    field_colorbar(fig, im, axs[2])
    return axs


def spatial_rows(fig, gs, row, all_fields, letters, mode_labels):
    ax_t = [fig.add_subplot(gs[row, j]) for j in range(4)]
    ax_f = [fig.add_subplot(gs[row+1, j]) for j in range(4)]
    for j, fields in enumerate(all_fields):
        u, v, temperature = fields
        im = draw_field(ax_t[j], temperature)
        draw_flow(ax_f[j], u, v)
        letter(ax_t[j], letters[j])
        letter(ax_f[j], letters[4+j])
    field_colorbar(fig, im, ax_t[3])
    for axes, label in [(ax_t, mode_labels[0]), (ax_f, mode_labels[1])]:
        p = axes[0].get_position()
        fig.text(.035, .5*(p.y0+p.y1), label, rotation=90, ha="center", va="center", fontsize=9)
    return ax_t, ax_f


def phase_row(fig, gs, row, phase, ra_labels, letters, regime):
    axs = [fig.add_subplot(gs[row, j]) for j in range(4)]
    cm = time_cmap(regime)
    tmax = 500.
    norm = Normalize(0., tmax if tmax > 0 else DT)
    for j, (ax, (a, b, time)) in enumerate(zip(axs, phase)):
        ax.scatter(a, b, c=time, norm=norm, cmap=cm, s=.60,
                   alpha=.88, linewidths=0, rasterized=True)
        axes_style(ax)
        ax.set_box_aspect(1.)
        ax.margins(.04)
        ax.locator_params(axis="both", nbins=4)
        ax.set_xlabel(r"$z(a_1)$", labelpad=1.5)
        if j == 0:
            ax.set_ylabel(r"$z(a_2)$", labelpad=1.5)
        letter(ax, letters[j])
        ax.text(.5, -.34, ra_labels[j], transform=ax.transAxes, ha="center", va="top", fontsize=8.7)
    p = axs[-1].get_position()
    cax = fig.add_axes([p.x1+.010, p.y0, .008, p.height])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cm), cax=cax)
    cb.ax.tick_params(labelsize=8.5, length=2, width=.5, pad=2)
    cb.outline.set_linewidth(.5)
    cb.set_label(r"$\Delta t/t_f$", fontsize=8.8, labelpad=2)
    return axs


def save_figure(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for ext in ["png"]:
        buffer = io.BytesIO()
        fig.savefig(buffer, format=ext, dpi=OPTIONS.dpi, facecolor="white")
        dest = OUT / f"{name}.{ext}"
        temporary = dest.with_name(dest.name + ".tmp")
        with temporary.open("wb") as f:
            f.write(buffer.getvalue())
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, dest)
    plt.close(fig)
    print("Saved", OUT / f"{name}.png")


def build(fig_name):
    config = CFG[fig_name]
    regime = config["theme"]
    theme = REGIME[regime][1]


    global FIELD_CMAP, FLOW_INK
    _acc, _neg = theme, NEG[regime]
    FIELD_CMAP = LinearSegmentedColormap.from_list(
        "regime_" + regime,
        [mix(_neg, "#000000", .28), _neg, mix(_neg, ZERO, .48), ZERO,
         mix(_acc, ZERO, .48), _acc, mix(_acc, "#000000", .28)], N=257)
    sub = "_2" if config["mode"] == 1 else ""
    labels = [rf"$T{sub}$", rf"$u{sub}$", rf"$v{sub}$", rf"$(u{sub},v{sub})$"]
    fields = [load_mode(fig_name, lb, config["mode"]) for lb in config["spa"]]
    phase = [phase_with_time(fig_name, lb) for lb in config["phase"]]
    ra_labels = [fmt_ra(lb) for lb in config["phase"]]

    if fig_name == "fig3":
        fig = plt.figure(figsize=(FIG_W, 3.45))
        gs = fig.add_gridspec(2, 4, left=.078, right=.895, top=.940,
            bottom=.145, wspace=.40, hspace=.52)
        spatial_quad(fig, gs, 0, fields[0], labels, fmt_ra(config["spa"][0]),
                     ["(a)", "(b)", "(c)", "(d)"])
        phase_row(fig, gs, 1, phase, ra_labels, ["(e)", "(f)", "(g)", "(h)"], regime)
    else:
        nrows = 4 if fig_name == "fig4" else 5
        height = 5.91 if fig_name == "fig4" else 7.23
        fig = plt.figure(figsize=(FIG_W, height))
        gs = fig.add_gridspec(nrows, 4, left=.078, right=.885, top=.94,
            bottom=.13, wspace=.40, hspace=.32,
            height_ratios=[1.30, .30] + [1.]*(nrows-2))
        a, b = gs[0, :2].get_position(fig), gs[0, 2:].get_position(fig)
        ax_rg = fig.add_axes([a.x0, a.y0, a.width-.005, a.height])


        ax_en = fig.add_axes([b.x0+.055, b.y0, b.width-.055, b.height])
        draw_rg(ax_rg, config["row1"][0], theme)
        leg_h, leg_l = ax_rg.get_legend_handles_labels()
        if leg_h:
            leg = ax_rg.legend(leg_h, leg_l, loc="upper center",
                               bbox_to_anchor=(.5, -.28), ncol=5,
                               frameon=False, fontsize=8.5, handlelength=.80,
                               labelspacing=.30, columnspacing=.85,
                               borderaxespad=0., handletextpad=.35)

            fig.canvas.draw()
            bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
            fig.text(bb.x0 - .006, .5*(bb.y0 + bb.y1), "Ra", ha="right",
                     va="center", fontsize=8.5, color=INK)
        draw_entropy(ax_en, config["row1"][0], config["row1"][1], theme)
        letter(ax_rg, "(a)")
        letter(ax_en, "(b)")
        if fig_name == "fig4":
            spatial_quad(fig, gs, 2, fields[0], labels, fmt_ra(config["spa"][0]),
                         ["(c)", "(d)", "(e)", "(f)"])
            phase_row(fig, gs, 3, phase, ra_labels, ["(g)", "(h)", "(i)", "(j)"], regime)
        else:
            spatial_rows(fig, gs, 2, fields,
                         ["(c)", "(d)", "(e)", "(f)", "(g)", "(h)", "(i)", "(j)"],
                         (labels[0], labels[3]))
            phase_row(fig, gs, 4, phase, ra_labels, ["(k)", "(l)", "(m)", "(n)"], regime)
    if OPTIONS.preview:
        fig.text(.5, .995, "STYLE PREVIEW — synthetic inputs, not simulation results",
                 ha="center", va="top", fontsize=8.8, color="#59656E")
        fig.text(.5, .023, "Layout check only: no scientific interpretation or fitted results",
                 ha="center", va="bottom", fontsize=8.8, color="#59656E")
    save_figure(fig, fig_name)


def configure(args):
    global OPTIONS, OUT, SRC_FIG, RG_DIR, ENT_CSV, FEATURES_CSV, FIG_W
    OPTIONS = args
    OUT = Path(args.out).expanduser().resolve()
    if args.preview:
        root = Path(args.root).expanduser().resolve()
        SRC_FIG = root / "figures"
        RG_DIR = root / "rg_lnW_vs_lnb_改进版" / "rg_lnW_vs_lnb_v2" / "data"
        ENT_CSV = root / "fig2" / "data" / "fig2_dual_classical.csv"
        FEATURES_CSV = root / "all_Ra_features.csv"
    FIG_W = args.width


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*", help="fig3 ... fig7; default all five")
    parser.add_argument("--root", type=Path, default=ROOT, help="Original project root")
    parser.add_argument("--out", type=Path, default=OUT, help="Output folder")
    parser.add_argument("--gamma", type=float, default=1., help="Physical L/H; supplied parameters give 1")
    parser.add_argument("--nx", type=int, help="Fluid-grid x size, if the array is rectangular")
    parser.add_argument("--ny", type=int, help="Fluid-grid y size, together with --nx")
    parser.add_argument("--density", type=float, default=.72)
    parser.add_argument("--seeds", type=int, default=8, help="Uniform seed grid on each axis")
    parser.add_argument("--arrows", type=int, default=9, help="Maximum arrowheads per velocity panel")
    parser.add_argument("--linewidth", type=float, default=.65, help="Streamline width in points")
    parser.add_argument("--width", type=float, default=7.087, help="Final figure width in inches")
    parser.add_argument("--dpi", type=int, default=360)
    parser.add_argument("--preview", action="store_true", help="Use labelled synthetic fixtures; no real files loaded")
    args = parser.parse_args()
    names = args.figures or list(CFG)
    if any(name not in CFG for name in names):
        parser.error("Figure names must be fig3 ... fig7")
    if (args.nx is None) != (args.ny is None):
        parser.error("--nx and --ny must be supplied together")
    if (args.nx is not None and min(args.nx, args.ny) < 3) or min(args.gamma, args.width, args.density, args.linewidth, args.dpi) <= 0 or args.seeds < 2 or args.arrows < 0:
        parser.error("Use positive sizes/density/linewidth/dpi, seeds>=2, arrows>=0")
    configure(args)
    apply_style()
    if args.preview:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="ema_style_preview_") as folder:
            write_preview_inputs(Path(folder))
            args.root = Path(folder)
            configure(args)
            load_tables()
            for name in names:
                build(name)
    else:
        load_tables()
        for name in names:
            build(name)


def load_tables():
    global RG_PTS, RG_FITS, ENT_RA, ENT_SEG, ENT_S
    try:
        RG_PTS, RG_FITS = load_rg()
        ENT_RA, ENT_SEG, ENT_S = _load_ent()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{exc}\nSet --root to the original project root. --preview is only a labelled style check.") from exc


def fmt_ra(lb):
    mant, exp = lb.split("e")
    mant, exp = float(mant), int(exp)
    if abs(mant - 1.0) < 1e-12:
        return r"$Ra = 10^{%d}$" % exp
    return r"$Ra = %g\times10^{%d}$" % (mant, exp)

def fmt_ra_short(lb):
    mant, exp = lb.split("e")
    mant, exp = float(mant), int(exp)
    if abs(mant - 1.0) < 1e-12:
        return r"$10^{%d}$" % exp
    return r"$%g\times10^{%d}$" % (mant, exp)

def pod(fig, lb):
    return os.path.join(SRC_FIG, fig, lb, "pod_analysis", "svd_output_rg1")

def phase_series(fig, lb):

    b = pod(fig, lb)
    V = np.load(os.path.join(b, "svd_results", "time_coefficients.npy"), mmap_mode="r")
    v = np.array(V[:, :2], dtype=float)
    del V
    v1, v2 = v[:, 0], v[:, 1]
    n = min(NFAST, len(v1))
    a = (v1[:n] - v1[:n].mean()) / max(v1[:n].std(), 1e-12)
    b2 = (v2[:n] - v2[:n].mean()) / max(v2[:n].std(), 1e-12)
    return a, b2

def asinh_show(f):
    return np.arcsinh(f / ASINH_W) / np.arcsinh(CLIP / ASINH_W)

def _load_rg_features(path):

    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = {float(r["Ra"]): r for r in csv.DictReader(f)}
    pts, fits = {}, {}
    for tag, (obs, anchors) in RG_SERIES.items():
        pts[tag] = []
        fits[tag] = []
        for order, ra, label in anchors:
            key = next((k for k in rows if abs(k - ra) <= 1e-9 * max(1.0, ra)), None)
            if key is None:
                raise ValueError(f"Missing Ra={ra:g} for {tag} in {path}")
            r = rows[key]
            xs, ys = [], []
            for b in RG_BINS:
                col = obs if b == 1 else f"{obs}_rg{b}"
                raw = r.get(col)
                if raw in (None, ""):
                    raise ValueError(f"Missing column {col} for Ra={ra:g} in {path}")
                val = float(raw)
                if not np.isfinite(val) or val <= 0:
                    raise ValueError(f"Non-positive {col} for Ra={ra:g} in {path}")
                xs.append(np.log(float(b)))
                ys.append(np.log(val))
            xs, ys = np.array(xs), np.array(ys)
            fitm = np.array([b <= RG_FIT_MAX_B for b in RG_BINS])
            alpha, intercept = np.polyfit(xs[fitm], ys[fitm], 1)
            resid = ys[fitm] - (alpha * xs[fitm] + intercept)
            ss_tot = float(np.sum((ys[fitm] - ys[fitm].mean()) ** 2))
            r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 1.0
            fits[tag].append({"绘制序(1=最弯)": order,
                              "alpha_fine": alpha, "截距_lnW": intercept,
                              "R2": float(r2)})
            for b, xv, yv, fm in zip(RG_BINS, xs, ys, fitm):
                pts[tag].append({
                    "相变点": tag, "序参量": obs, "Ra标签": label,
                    "绘制序(1=最弯)": order, "b": b,
                    "ln_b": f"{xv:.6f}", "ln_W": yv,
                    "参与拟合": "是" if fm else "否"})
    return pts, fits


def load_rg():
    if FEATURES_CSV.is_file():
        return _load_rg_features(FEATURES_CSV)
    pts, fits = {}, {}
    with open(os.path.join(RG_DIR, "plot_data_long.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pts.setdefault(r["相变点"], []).append(r)
    with open(os.path.join(RG_DIR, "panel_fits.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            fits.setdefault(r["相变点"], []).append(r)
    return pts, fits

def _load_ent():
    ra, seg, s = [], [], []
    if FEATURES_CSV.is_file():
        with open(FEATURES_CSV, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):

                x = float(r["Ra"])
                ra.append(x)
                s.append(float(r["S_EM"]))


                if x < 128.0:
                    seg.append("S1")
                elif x < 1.3325e4:
                    seg.append("S2")
                elif x < 2.25e6:
                    seg.append("S3")
                elif x < 6.2e8:
                    seg.append("S4")
                else:
                    seg.append("S5")
        return np.array(ra), np.array(seg), np.array(s)
    with open(ENT_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ra.append(float(r["Ra"]))
            seg.append(r["segment"])
            s.append(float(r["S_EM"]))
    return np.array(ra), np.array(seg), np.array(s)

def dS_dlnx(x, y):


    lx = np.log(x)
    out = np.zeros_like(y)
    out[1:] = np.diff(y) / np.diff(lx)
    out[0] = out[1]
    return out

def _luminance(rgb):
    rgb=np.asarray(rgb)
    linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    return linear@np.array([.2126,.7152,.0722])

def _tone(hex_color,target):
    base=np.array([int(hex_color[i:i+2],16)/255 for i in (1,3,5)])
    endpoint=np.ones(3) if target>_luminance(base) else np.zeros(3)
    lo,hi=0.,1.
    for _ in range(45):
        m=(lo+hi)/2;candidate=(1-m)*base+m*endpoint
        if (_luminance(candidate)<target)==(_luminance(base)<target):lo=m
        else:hi=m
    return (1-(lo+hi)/2)*base+(lo+hi)/2*endpoint

def thermal_palette():
    return LinearSegmentedColormap.from_list("temperature", ["#154a75", "#5298bf", "#f6f5f0", "#df8564", "#9d3026"], N=257)


def time_cmap(regime):
    return LinearSegmentedColormap.from_list("elapsed", ["#482475", "#235f9f", "#088580", "#c29014"], N=256)


def old_time_cmap(regime):


    if regime not in REGIME:raise ValueError('regime must be R1-R5.')
    color=REGIME[regime][1]
    return LinearSegmentedColormap.from_list(regime+'_time',
        [_tone(color,.28),_tone(color,.17),_tone(color,.08)],N=256)

def _check(x,y,u,v):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if x.ndim!=1 or y.ndim!=1 or min(len(x),len(y))<3:
        raise ValueError('Use 1D x/y coordinate arrays with at least 3 points.')
    for q in [x,y]:
        if not np.all(np.isfinite(q)) or not np.all(np.diff(q)>0):
            raise ValueError('Coordinates must be finite and strictly increasing.')
        if not np.allclose(np.diff(q),np.diff(q)[0],rtol=1e-5,atol=1e-12):
            raise ValueError('Matplotlib streamplot requires a uniform grid; no automatic resampling is performed.')
    u=np.ma.masked_invalid(np.ma.asarray(u,dtype=float))
    v=np.ma.masked_invalid(np.ma.asarray(v,dtype=float))
    if u.shape!=(len(y),len(x)) or v.shape!=u.shape:
        raise ValueError('u and v must have shape [len(y),len(x)].')
    mask=np.ma.getmaskarray(u)|np.ma.getmaskarray(v)
    return x,y,np.ma.array(u,mask=mask),np.ma.array(v,mask=mask)

def regular_seeds(x,y,shape=(8,8),inset=.045):

    sx=np.linspace(x[0]+inset*np.ptp(x),x[-1]-inset*np.ptp(x),shape[0])
    sy=np.linspace(y[0]+inset*np.ptp(y),y[-1]-inset*np.ptp(y),shape[1])
    xx,yy=np.meshgrid(sx,sy)
    return np.column_stack([xx.ravel(),yy.ravel()])

def _paths(collection,scale):

    paths=[]
    for q in collection.get_segments():
        q=np.asarray(q,float)
        if len(q)<2:continue
        if paths and len(q)==2 and np.linalg.norm((paths[-1][-1]-q[0])/scale)<1e-10:
            paths[-1]=np.vstack([paths[-1],q[1:]])
        else:paths.append(q)
    return paths

def _point_at(q,s,fraction):
    d=float(s[-1])*fraction
    i=min(len(s)-2,max(0,int(np.searchsorted(s,d)-1)))
    frac=(d-s[i])/(s[i+1]-s[i]) if s[i+1]>s[i] else 0
    return q[i]*(1-frac)+q[i+1]*frac

def _replace_heads(ax,stream,new_patches,x,y,color,budget=10,spacing=.13,size=6.3):

    for p in new_patches:
        if isinstance(p,FancyArrowPatch):p.remove()
    scale=np.array([np.ptp(x),np.ptp(y)]);origin=np.array([x[0],y[0]])
    candidates=[]
    for q in _paths(stream.lines,scale):
        z=(q-origin)/scale
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(z,axis=0),axis=1))]
        if s[-1]>.12:candidates.append((s[-1],q,s))
    candidates.sort(key=lambda a:a[0],reverse=True)
    used=[];artists=[]
    for length,q,s in candidates:
        if len(used)>=budget:break
        for f in [.45,.68,.27,.82]:
            pos=_point_at(q,s,f);z=(pos-origin)/scale
            if np.any(z<.035) or np.any(z>.965):continue
            if used and min(np.linalg.norm(z-p) for p in used)<spacing:continue
            delta=min(.022/length,.08)
            a=_point_at(q,s,max(0,f-delta));b=_point_at(q,s,min(1,f+delta))
            patch=FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=size,
                 color=color,lw=.55,shrinkA=0,shrinkB=0,zorder=4)
            ax.add_patch(patch);used.append(z);artists.append(patch);break
    return artists


def write_preview_inputs(root):

    rg = root / "rg_lnW_vs_lnb_改进版" / "rg_lnW_vs_lnb_v2" / "data"
    rg.mkdir(parents=True)
    point_rows, fit_rows = [], []
    for tag in ["T1", "T2", "T3", "T4"]:
        for order in range(1, 4):
            for b in [1, 2, 4, 8, 16, 32]:
                point_rows.append({"相变点": tag, "序参量": "W1", "绘制序(1=最弯)": order,
                    "b": b, "Ra标签": "1e3", "ln_b": np.log(b),
                    "ln_W": 1.4-.3*order-.17*np.log(b)+.006*order*np.log(b)**2,
                    "参与拟合": "是" if b <= 4 else "否"})
            fit_rows.append({"相变点": tag, "绘制序(1=最弯)": order, "alpha_fine": -.17,
                             "截距_lnW": 1.4-.3*order})
    for filename, rows in [("plot_data_long.csv", point_rows), ("panel_fits.csv", fit_rows)]:
        with (rg / filename).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    entropy_rows = []
    for i, (key, span) in enumerate(zip(REGIME, [(10, 125), (130, 1.2e4), (1.3e4, 2e6), (2.1e6, 7e8), (7.1e8, 1e10)])):
        for j, ra in enumerate(np.geomspace(*span, 15)):
            entropy_rows.append({"Ra": ra, "segment": _OMAP[key],
                                 "S_EM": .2+.05*i+.08*np.sin(j/4.)+.01*j})
    ent = root / "fig2" / "data"
    ent.mkdir(parents=True)
    with (ent / "fig2_dual_classical.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(entropy_rows[0]))
        writer.writeheader()
        writer.writerows(entropy_rows)

    nx = OPTIONS.nx or 96
    ny = OPTIONS.ny or 96
    x = np.linspace(0, OPTIONS.gamma, nx)
    y = np.linspace(0, 1, ny)
    xx, yy = np.meshgrid(x/OPTIONS.gamma, y)
    p = np.pi
    a, ax = np.sin(p*xx)**2, p*np.sin(2*p*xx)/OPTIONS.gamma
    b, by = np.sin(p*yy)**2, p*np.sin(2*p*yy)
    time = np.arange(W+NFAST)*DT
    for config_name, config in CFG.items():
        labels = list(dict.fromkeys(config["spa"]+config["phase"]))
        for j, ra in enumerate(labels):
            arrays = []
            for mode in range(2):
                q = (j+mode) % 3
                if q == 0:
                    f, fx, fy = np.ones_like(xx), np.zeros_like(xx), np.zeros_like(xx)
                elif q == 1:
                    f, fx, fy = np.cos(p*yy), np.zeros_like(xx), -p*np.sin(p*yy)
                else:
                    f = np.cos(p*xx)*np.cos(p*yy)+.18*np.cos(2*p*xx)
                    fx = (-p*np.sin(p*xx)*np.cos(p*yy)-.36*p*np.sin(2*p*xx))/OPTIONS.gamma
                    fy = -p*np.cos(p*xx)*np.sin(p*yy)
                u = a*(by*f+b*fy)
                v = -(ax*b*f+a*b*fx)
                temperature = np.cos(p*yy)+.8*np.sin((q+1)*p*xx)*np.sin(p*yy)

                arrays.append(np.concatenate([u.ravel(), v.ravel(), temperature.ravel()]))
            folder = root / "figures" / config_name / ra / "pod_analysis" / "svd_output_rg1"
            (folder / "svd_results").mkdir(parents=True)
            (folder / "svd_summary.json").write_text(json.dumps({"N_fluid": nx*ny}), encoding="utf-8")
            np.save(folder / "svd_results" / "U.npy", np.column_stack(arrays))
            coeff = np.column_stack([
                np.sin((.11+.012*j)*time)+.35*np.sin(.013*time),
                np.cos((.17+.009*j)*time+.2*j)+.22*np.sin(.019*time)])
            np.save(folder / "svd_results" / "time_coefficients.npy", coeff)


if __name__ == "__main__":
    main()
