import matplotlib
from matplotlib.figure import Figure


RC = {
    "font.family": "serif",
    "font.serif": ["Source Serif Variable", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 7,
    "figure.titlesize": 11,

    "lines.linewidth": 1.5,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.4,

    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,

    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.6,
    "axes.labelcolor": "#262626",
    "text.color": "#262626",
    "xtick.color": "#262626",
    "ytick.color": "#262626",

    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "figure.dpi": 120,
}

DPI = 600
SINGLE_COL_WIDTH = 4.0
DOUBLE_COL_WIDTH = 8.0
SIDE_BY_SIDE = (3.3, 2.8)
SQUARE = (4.17, 4.17)

ORDERED = ["#64B5F6", "#42A5F5", "#1976D2", "#1565C0", "#0D47A1"]
AMORPH = ["#EF9A9A", "#E57373", "#F44336", "#D32F2F", "#B71C1C"]
ACCENT = "#E64B35"
INK = "#333333"
MARKERS = ["o", "s", "^", "D", "p"]


ALSO_PDF = True

_ORIG_SAVEFIG = Figure.savefig


def _savefig_with_pdf(self, fname, *args, **kwargs):

    _ORIG_SAVEFIG(self, fname, *args, **kwargs)
    p = str(fname)
    if ALSO_PDF and p.lower().endswith(".png"):
        _ORIG_SAVEFIG(self, p[:-4] + ".pdf",
                      bbox_inches=kwargs.get("bbox_inches", "tight"),
                      facecolor=kwargs.get("facecolor", "white"))


Figure.savefig = _savefig_with_pdf


def apply():
    matplotlib.rcParams.update(RC)


def save(fig, path, also_pdf=None, dpi=None):

    dpi = dpi or RC["savefig.dpi"]
    _ORIG_SAVEFIG(fig, path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if ALSO_PDF if also_pdf is None else also_pdf:
        _ORIG_SAVEFIG(fig, str(path)[:-4] + ".pdf", bbox_inches="tight",
                      facecolor="white")
