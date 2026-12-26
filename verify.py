from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import fitz

root = Path(__file__).resolve().parent
data = root / "source_data"
parser = argparse.ArgumentParser()
parser.add_argument("--figures", action="store_true")
opt = parser.parse_args()

def read(name):
    return pd.read_csv(data / (name + ".csv"))

def check(ok, message):
    if not ok:
        raise ValueError(message)
    print("PASS", message)

g = read("normalization_comparison")
check(len(g)==1368 and g.Ra.nunique()==228 and not g.duplicated(["Ra","b"]).any() and set(g.b)=={1,2,4,8,16,32}, "228 cases at six scales")
check(g.query("b==1").groupby("R").size().tolist()==[16,39,59,67,47], "R1 to R5 counts")
for k in ("W1","W2"):
    np.testing.assert_allclose(g[k],g["tilde_"+k]*g.C500, atol=1e-14,rtol=1e-10)
check((g.C500.between(.90,1.00001)).all(), "full-ensemble weights and retained coverage")
q = read("quarters").set_index("Ra")
for ra, ranks in [(2250000,[8,1,1,1]),(2255000,[1,1,1,5]),(3000000,[11]*4)]:
    np.testing.assert_array_equal(q.loc[ra,["K99rec"+str(i) for i in range(1,5)]],ranks)
print("PASS quarter ranks")
h = read("paired_EMT")
check(len(h)==90 and h.groupby("Ra").start.nunique().eq(2).all(), "45 paired starts")
np.testing.assert_allclose(h.query("Ra==2250000").sort_values("start").W1,[.99999,.99994],atol=.000005)
a = read("paired_moments_full")
check(len(a)==45000 and not a.duplicated(["Ra","start","mode"]).any(), "90 x 500 mode statistics")
np.testing.assert_allclose(a.W,a.M+a.F,atol=1e-12)
np.testing.assert_allclose(a.groupby(["Ra","start"]).W.sum(),h.set_index(["Ra","start"]).sort_index().C500,atol=1e-12)
v = read("order_transport").query("1.45e6 <= Ra <= 6.3e6")
check(v.Ra.nunique()==33 and {3450000,5116400,5600000}<=set(v.Ra) and (v.delta_Q_mean>0).sum()==14,"33 transport pairs including all three restored cases")
t = read("truncation_sweep").set_index("K").loc[26]
np.testing.assert_allclose([t.fluct_within,t.heat_I],[20.6,56.2],atol=.05)
print("PASS 26-state within-orientation percentages", t.fluct_within,t.heat_I)
if opt.figures:
    refs = sorted((root/"figures").glob("*.pdf"))
    check(len(refs)==28,"reference asset count")
    for ref in refs:
        with fitz.open(ref) as x, fitz.open(root/"rebuilt"/ref.name) as y:
            a,b=x[0],y[0]
            check(a.rect==b.rect and a.get_text()==b.get_text() and a.get_pixmap(dpi=144).samples==b.get_pixmap(dpi=144).samples, ref.name)
