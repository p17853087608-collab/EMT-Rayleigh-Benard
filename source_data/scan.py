import argparse
import csv
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "code" else HERE
SEGS = [
    ("R1", "weak steady motion", "#4477A8", "S1"),
    ("R2", "horizontal fluctuations", "#35978F", "S2"),
    ("R3", "single-mode", "#D6A54C", "S3"),
    ("R4", "transitional", "#D97E73", "S4"),
    ("R5", "hard turbulence", "#8E7EB5", "S5"),
]
SEG_LABELS = ["R1", "R2", "R3", "R4", "R5"]
TRANS = [128, 1.3325e4, 2.25e6, 6.2e8]
TLABELS = [r"$T_1$", r"$T_2$", r"$T_3$", r"$T_4$"]

BISTABLE_END = {"S4": 8.5e6, "S5": 1.0e9}
XLIM = (8.0, 1.6e10)
BLACK = "#171717"
CLASSICAL_ALPHA = 0.86
BACKGROUND_ALPHA = 0.105
FIGSIZE = (8.0, 6.64)


PANELS = [
    ("W1", r"$W_1$", False, (-0.06, 1.14), [0, 0.25, 0.5, 0.75, 1],
     "A", r"$A$", True, (4e-9, 3e-1),
     [1e-7, 1e-5, 1e-3, 1e-1],
     [r"$10^{-7}$", r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$"]),
    ("H", r"$S_{\rm EM}^{(500)}$ (nat)", False, (-0.16, 2.67), [0, 1, 2],
     "dTh", r"$\delta_T/H$", True, (0.017, 0.72),
     [0.02, 0.05, 0.2, 0.5], ["0.02", "0.05", "0.2", "0.5"]),
    ("K90", r"$K_{90}$", True, (0.8, 900.0), [1, 10, 100, 500],
     None, None, False, None, None, None),
    ("W2", r"$W_2$", False, (-0.02, 0.46), [0, 0.1, 0.2, 0.3, 0.4],
     None, None, False, None, None, None),
]


CLASSICAL_LABEL_Y = [0.17, 0.17]
SEG_R2S = {"R1":"S1", "R2":"S2", "R3": "S3", "R4": "S4", "R5": "S5"}


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "font.size": 9,
        "mathtext.fontset": "dejavusans",
        "axes.labelsize": 10,
        "axes.labelcolor": BLACK,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 0.7,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.unicode_minus": True,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def plot_figure(rows_all):
    apply_style()
    ra_all = np.array([d["Ra"] for d in rows_all])
    seg_all = np.array([d["seg"] for d in rows_all])
    edges = [XLIM[0], *TRANS, XLIM[1]]
    fig, axes = plt.subplots(len(PANELS), 1, figsize=FIGSIZE, sharex=True,
                             gridspec_kw={"hspace": 0.16})
    right_axes = []
    for i, (ax, spec) in enumerate(zip(axes, PANELS)):
        key, ylab, logy, ylim, yticks, ckey, cylab, clog, cylim, cyticks, cyticklabels = spec
        ax.patch.set_visible(False)
        ax2 = None
        background_ax = ax
        if ckey is not None:
            ax2 = ax.twinx()
            right_axes.append(ax2)

            ax2.set_zorder(0)
            ax.set_zorder(1)
            background_ax = ax2
        for lo, hi, (_, _, color, _) in zip(edges[:-1], edges[1:], SEGS):
            background_ax.axvspan(lo, hi, facecolor=color, alpha=BACKGROUND_ALPHA,
                                  edgecolor="none", linewidth=0, zorder=0)
        if ckey is not None:

            ax2.plot(ra_all, [d[ckey] for d in rows_all], color=BLACK, lw=1.05,
                     alpha=CLASSICAL_ALPHA, zorder=2, solid_capstyle="round")
            if clog:
                ax2.set_yscale("log")
            ax2.set_ylim(*cylim)
            ax2.set_yticks(cyticks, labels=cyticklabels)
            ax2.tick_params(axis="y", which="major", direction="in",
                            colors=BLACK, labelsize=8.3, length=3.0, width=0.65, pad=4)
            ax2.tick_params(axis="y", which="minor", length=0)

            for side in ("left", "bottom", "top"):
                ax2.spines[side].set_visible(False)
            ax2.spines["right"].set_linewidth(0.7)
            ax2.spines["right"].set_color(BLACK)
            ax.spines["right"].set_visible(False)

        left_rows = rows_all
        ra = np.array([d["Ra"] for d in left_rows])
        seg = np.array([d["seg"] for d in left_rows])
        y = np.array([d[key] for d in left_rows], dtype=float)
        for _, _, color, skey in SEGS:
            mask = seg == skey
            if not mask.any():
                continue
            cut = BISTABLE_END.get(skey)
            if cut is None:
                ax.plot(ra[mask], y[mask], "-o", color=color, lw=1.25, ms=2.6,
                        mfc=color, mec=color, mew=0, zorder=4,
                        solid_capstyle="round")
            else:


                lo_m = mask & (ra < cut)
                hi_m = mask & (ra >= cut)
                ax.plot(ra[lo_m], y[lo_m], "o", color=color, ms=2.6,
                        mfc=color, mec=color, mew=0, zorder=4)
                ax.plot(ra[hi_m], y[hi_m], "-o", color=color, lw=1.25, ms=2.6,
                        mfc=color, mec=color, mew=0, zorder=4,
                        solid_capstyle="round")
        if logy:
            ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        if logy:
            ax.set_yticklabels([str(t) for t in yticks])
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_ylabel(ylab, fontsize=9.8, labelpad=7)
        ax.set_xscale("log")
        ax.set_xlim(*XLIM)
        for rc in TRANS:
            ax.axvline(rc, color=BLACK, ls=(0, (3.2, 2.8)), lw=0.65,
                       alpha=0.70, zorder=2)
        ax.tick_params(which="major", direction="in", top=False,
                       length=3.0, width=0.65, labelsize=8.3)
        ax.tick_params(which="minor", direction="in", top=False,
                       length=1.6, width=0.45)
        if logy:
            ax.tick_params(axis="y", which="minor", length=0)
        ax.text(-0.085, 1.015, f"({chr(97 + i)})", transform=ax.transAxes,
                fontsize=10, fontweight="bold", color=BLACK,
                ha="left", va="bottom", clip_on=False)

        if ckey is not None:
            handle = Line2D([], [], color=BLACK, lw=1.15, alpha=CLASSICAL_ALPHA)
            ax.legend([handle], [cylab], loc="center right",
                      bbox_to_anchor=(0.985, CLASSICAL_LABEL_Y[i]),
                      frameon=False, fontsize=9.3, handlelength=1.8,
                      handletextpad=0.55, borderaxespad=0, labelcolor=BLACK)


    chip = dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=.62)
    for ax in axes:
        for j, (_, _, color, _) in enumerate(SEGS):
            lo, hi = edges[j], edges[j + 1]
            xm = 3.5e9 if j == len(SEGS) - 1 else np.sqrt(lo * hi)
            ax.text(xm, 1.020, SEG_LABELS[j],
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=8.1, fontweight="medium", zorder=6, bbox=chip,
                    color=np.array(mcolors.to_rgb(color)) * 0.70, clip_on=False)
        for j, rc in enumerate(TRANS):
            ax.text(rc, 1.020, TLABELS[j],
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=8.2, color=BLACK, zorder=6, bbox=chip, clip_on=False)
    axes[-1].set_xlabel(r"$\mathrm{Ra}$", fontsize=10.2, labelpad=5)
    axes[-1].set_xticks([1e2, 1e4, 1e6, 1e8, 1e10])
    axes[-1].xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=100))
    axes[-1].xaxis.set_minor_formatter(NullFormatter())
    fig.subplots_adjust(left=0.115, right=0.91, bottom=.095, top=.947, hspace=.23)
    return fig, axes, right_axes


import pandas as pd
df=pd.read_csv(HERE/'normalization_comparison.csv').query('b==1').sort_values('Ra')
df['seg']=df.R.map({1:'S1',2:'S2',3:'S3',4:'S4',5:'S5'})
df['H']=df.S_EM500
df['dTh']=df.delta_T_over_H
fig,_,_=plot_figure(df.to_dict('records'))


base=pd.read_csv(HERE/'baseline_audit.csv').merge(pd.read_csv(HERE/'velocity_variances.csv'),on='Ra',validate='1:1').sort_values('Ra')
assert len(base)==228
np.testing.assert_allclose((base.var_u+base.var_v)/65536/(base.urms**2+base.vrms**2),base.F,rtol=1e-6)
base['Fu']=base.var_u/(65536*base.urms**2)
base['Fv']=base.var_v/(65536*base.vrms**2)
base['A1']=np.hypot(base.urms1,base.vrms1)
fig.savefig(HERE.parent/'figures/scan.pdf')
plt.close(fig)
for name,rows in [('figS5',[('A1','A',r'$A$'),('urms1','urms',r'$s_u$'),('vrms1','vrms',r'$s_v$'),('Trms1','Trms',r'$s_T$')]),('figS6',[('var_u',None,r'$Q_u$'),('var_v',None,r'$Q_v$'),('var_speed',None,r'$Q_s$')])]:
    fig,aa=plt.subplots(len(rows),1,figsize=(8,7.0 if len(rows)==4 else 6.55),sharex=True)
    fig.subplots_adjust(left=.115,right=.965,bottom=.085,top=.95,hspace=.16)
    for j,(a,(key,raw,lab)) in enumerate(zip(aa,rows)):
        a.set(xscale='log',yscale='log',xlim=XLIM,ylabel=lab)
        a.text(-.09,1.02,'('+chr(97+j)+')',transform=a.transAxes,fontweight='bold')
        if raw:
            a.plot(base.Ra,base[raw],lw=1.35,color='#222222')
        edges=[XLIM[0],*TRANS,XLIM[1]]
        for r,z in base.groupby('R'):
            col=SEGS[r-1][2]
            a.axvspan(edges[r-1],edges[r],color=col,alpha=.10,lw=0)
            a.plot(z.Ra,z[key],'-o' if raw and r<4 else 'o',ms=2.6,lw=1,mew=0,color=col)
            if j==0:
                a.text(np.sqrt(edges[r-1]*edges[r]),1.05,'R'+str(r),transform=a.get_xaxis_transform(),ha='center')
        for i,t in enumerate(TRANS):
            a.axvline(t,ls='--',color='.45',lw=.7)
            if j==0:a.text(t,1.05,TLABELS[i],transform=a.get_xaxis_transform(),ha='center')
        a.yaxis.set_major_locator(LogLocator(numticks=5))
        a.tick_params(which='both',direction='in',top=False,right=False)
        a.margins(y=.10)
    aa[-1].set_xlabel(r'$Ra$')
    fig.savefig(HERE.parent/'figures'/(name+'.pdf'))
    plt.close(fig)
