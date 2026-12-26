import os
import argparse
import csv
import json
import math
import re
import struct
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("EMT_GRID", Path(__file__).resolve().parents[1])).expanduser().resolve()
RUN = ROOT / "runs/1e10_g2048"
BASE = ROOT.parent / "15_原始数据重跑/cases/1e10"
POD = ROOT.parents[1] / "1e10/pod_analysis/svd_output_rg1"
NAMES = ("Nu_bulk", "Nu_wall", "U_rms", "mean_inst_rms", "L_avg", "Nu_h", "Nu_c")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def monitor(case, length):
    p = case / "Flow/monitor.dat"
    with p.open() as f:
        check(f.readline().split()[:7] == "step U_avg T_avg L_avg Nu_h Nu_c Nu_bulk".split(), str(p))

        a = np.loadtxt((line for line in f if line.endswith("\n")), ndmin=2)
    if length == 2049:
        tf = 20490*math.sqrt(3)
        check(a[0,0]==354 and np.isfinite(a[:,0]).all(), "invalid monitor clock")
        bad = np.flatnonzero(~np.isfinite(a).all(axis=1))
        if len(bad):
            print("first nonfinite step, tf:", a[bad[0],0], a[bad[0],0]/tf)
            check(a[bad[0],0]>=700*tf, "nonfinite monitor before cutoff")
        a = a[a[:,0]<700*tf]
        check(a[-1,0]+354>=700*tf,"short monitor")
    check(len(a) > 1 and a.shape[1] == 11 and np.isfinite(a).all(), f"bad monitor: {p}")
    step = a[0, 0]
    check(step > 0 and np.all(np.diff(a[:, 0]) == step), f"missing/repeated steps: {p}")
    t = a[:, 0] / (length * math.sqrt(3) / .1)
    x = np.column_stack((a[:, 6], (a[:, 4]+a[:, 5])/2, a[:, 1]**2,
                         a[:, 1], a[:, 3], a[:, 4], a[:, 5]))
    return t, x


def means(x):
    m = x.mean(axis=0)
    m[2] = math.sqrt(m[2])
    return m


def window(record, name, lo, hi):
    t, x = record

    check(t[-1] + t[0] + hi/35489 >= hi, f"incomplete window {name}: last t={t[-1]}")
    i, j = np.searchsorted(t, [lo, hi])
    check(j-i >= 16, name)
    blocks = np.array([means(b) for b in np.array_split(x[i:j], 8)])
    m = means(x[i:j])
    se = blocks.std(axis=0, ddof=1)/np.sqrt(8)
    row = dict(window=name, lo=lo, hi=hi, n=int(j-i), first=t[i], last=t[j-1])
    row.update(zip(NAMES, m))
    row.update(zip((k+"_se" for k in NAMES), se))
    return row


def frames(run, cut):
    log = (run/"sim.log").read_text(errors="replace")
    end = int(re.search(r"tend is (\d+)", log)[1])
    target, stride, warm, start = map(int, re.search(
        r"\[Sampling\] n_target=(\d+), interval=(\d+) steps, warmup=(\d+) tf, first_step=(\d+)", log).groups())
    check("[restart] loaded" in log and end == 35489000 and warm == 1 and stride > 0, "wrong run")
    expected = min(target, (end-start)//stride+1)
    done = re.search(r"\[Sampling DONE\] total_files_saved=(\d+) \(target=(\d+)\)", log)
    check(done and tuple(map(int, done.groups())) == (expected, target), "waiting for Sampling DONE or count mismatch")
    check((start,stride,cut)==(35490,1775,200),"unexpected sampling")
    lo,stop = [math.ceil((t*20490*math.sqrt(3)-start)/stride) for t in (cut,700)]
    check((lo,stop)==(3979,13976) and stop<=expected,"clock mismatch")
    ids = [int(p.name[8:-5]) for p in (run/"Flow").glob("thermal_*T.bin")]
    check(sorted(i for i in ids if lo<=i<stop)==list(range(lo,stop)), "gap or duplicate")
    for j in (lo,stop-1):
        p=run/"Flow"/f"thermal_{j}T.bin"
        with p.open("rb") as f:
            check(struct.unpack("<ii",f.read(8))==(258,258) and p.stat().st_size==8+258**2*16,str(p))
    print(f"written={expected} selected={stop-lo}")
    print(f"--flow_dir {run/'Flow'} --para_dir {run/'Para'} --ra 1e10 --file_format binary "
          f"--t_start {lo} --t_end {stop-1} --rg_coefficient 1 --n_components 500 "
          f"--power_iter 2 --oversampling 10 --random_state 42 --no_plot "
          f"--output_dir {ROOT/'data'/f'pod_{lo}_{stop-1}'}")
    return stop-lo, lo, stop-1


def spectrum(folder, n):
    meta = json.loads((folder/"svd_summary.json").read_text())
    for k, v in dict(nx=256, ny=256, N=n, M_3=196608, K_target=500, rg_coefficient=1,
                     mode="rms_u_v_T", Ra=1e10, power_iter=2, oversampling=10).items():
        check(meta.get(k) == v, f"{folder}: {k} expected {v}, got {meta.get(k)}")
    lam = np.load(folder/"svd_results/eigenvalues.npy", allow_pickle=False).astype(float)
    check(lam.shape == (500,) and np.isfinite(lam).all() and (lam>=0).all()
          and (np.diff(lam)<=0).all(), "invalid eigenvalues")
    c = lam.sum()/(196608*n)
    check(0 < c <= 1.00001 and np.isclose(lam.sum(), meta["total_energy"]), "inconsistent norm")
    w = lam/lam.sum()
    pos = w[w>0]
    return dict(W1=w[0], W2=w[1], K99=int(np.searchsorted(w.cumsum(), .99))+1,
                S_EM=-pos@np.log(pos), C500=c, C500_W1=c*w[0])


def compare(a, b, keys):
    return [dict(quantity=k, base_mean=a[k], base_se=a.get(k+"_se",""),
                 new_mean=b[k], new_se=b.get(k+"_se",""),
                 rel_diff_pct=100*(b[k]-a[k])/a[k] if a[k] else "") for k in keys]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["inspect","frames","monitor","all"], default="inspect")
    ap.add_argument("--cut", type=int, choices=[200], default=200)
    ap.add_argument("--write", action="store_true", help="create new data subdirectory; never overwrite")
    args = ap.parse_args()
    check(not args.write or args.mode in ("monitor","all"), "choose monitor or all to write")
    if args.mode == "frames":
        frames(RUN, args.cut)
        return
    base = monitor(BASE,1025)
    fine = monitor(RUN,2049)
    a = window(base,"baseline",1000,6000)
    print(a, "\nfine last tf",fine[0][-1])
    if args.mode == "inspect":
        print("baseline POD", spectrum(POD,100000))
        print("fine last retained monitor row (instantaneous)",dict(zip(NAMES,means(fine[1][-1:]))))
        return
    n, first, last = frames(RUN,args.cut)
    b = window(fine,"fine",args.cut,700)
    width = 700-args.cut
    bw = [window(base,f"B{i+1}",1000+i*width,1000+(i+1)*width) for i in range(5000//width)]
    edges = list(range(200,701,100))
    rows = [a,b]+bw+[window(fine,f"fine_{l}_{h}",l,h) for l,h in zip(edges,edges[1:])]

    summary = compare(a,b,NAMES[:4])
    for row in summary:
        vals = [r[row["quantity"]] for r in bw]
        row.update(base_equal_min=min(vals),base_equal_max=max(vals),base_equal_sd=np.std(vals,ddof=1))
    tables = {"windows":rows,"comparison":summary}
    if args.mode == "all":
        sa = spectrum(POD,100000)
        sb = spectrum(ROOT/"data"/f"pod_{first}_{last}",n)
        tables["spectra_unequal"] = compare(sa,sb,sa)
    for key, table in tables.items():
        if key!="windows":
            print(key,table)
    if args.write:
        dest = ROOT/"data"/f"{args.mode}_{first}_{last}"
        dest.mkdir(exist_ok=False)
        for key, table in tables.items():
            with (dest/(key+".csv")).open("x",encoding="utf-8-sig",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        print(dest)


if __name__ == "__main__":
    main()
