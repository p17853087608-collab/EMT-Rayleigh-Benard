import argparse
import csv
import json
from pathlib import Path
import numpy as np
from make_comparison import POD, ROOT, RUN, frames, spectrum, check

F = 65536
RANKS = (100, 200, 300, 400, 468)


def grams(u):
    return np.array([q.T @ q for q in np.split(u, 3)])


def solve(g, c, nf, n, normalize=True):


    ratios = np.einsum("ijk,kj->i", g, c) / (nf*n)
    check(np.all(np.isfinite(ratios)) and min(ratios)>0, "invalid component variance")
    metric = (g / ratios[:, None, None] if normalize else g).sum(axis=0)
    L = np.linalg.cholesky(metric)
    b = L.T @ c @ L
    ev = np.linalg.eigvalsh((b+b.T)*.5)[::-1]
    check(ev[-1] >= -1e-10*ev[0], "indefinite spectrum")
    ev = ev.clip(min=0)
    if normalize:
        check(np.isclose(ev.sum(),3*nf*n,rtol=1e-9), "trace mismatch")
    return ev, np.sqrt(ratios)


def metrics(e):
    w = e/e.sum()
    pos = w[w>0]
    return dict(W1=w[0], W2=w[1], W2_W1=w[1]/w[0],
                K99=int(np.searchsorted(w.cumsum(), .99))+1,
                S_EM=float(-pos @ np.log(pos)))


def explicit(u, a, g):

    x = u @ a.T
    for q in np.split(x, 3):
        q /= np.sqrt(np.mean(q*q))
    ref = np.linalg.svd(x, compute_uv=False)**2
    val, _ = solve(g, a.T@a, len(u)//3, len(a))
    err = np.abs(np.pad(ref,(0,len(val)-len(ref)))-val).sum()/ref.sum()
    check(err<1e-8, f"explicit SVD error {err}")
    return float(err)


def self_test():
    rng = np.random.default_rng(19)
    u = rng.normal(size=(96,15))
    a = rng.normal(size=(120,15))
    g = grams(u)
    e, ratio = solve(g, a.T@a, 32,120,False)
    np.testing.assert_allclose(e,np.linalg.svd(u@a.T,compute_uv=False)[:15]**2)
    np.testing.assert_allclose(ratio,[np.sqrt(np.mean((q@a.T)**2)) for q in np.split(u,3)])
    for k in (5, 12, 15):
        explicit(u[:,:k],a[3:7,:k],g[:,:k,:k])
    print("PASS synthetic: nonorthogonal basis, RMS, fixed and local SVD")


def baseline_windows():

    tf = 10250*np.sqrt(3.)
    stride = round((6200*int(tf)-1)/123999)
    t = (1+np.arange(20001,120001)*stride)/tf
    edges = t[0]+500*np.arange(11)
    pos = np.searchsorted(t,edges)
    check(pos[-1] < len(t), "short baseline")
    return [(f"B{i+1}",pos[i],pos[i+1],t[pos[i]],t[pos[i+1]-1]) for i in range(10)]


def read_pod(folder,n):
    original = spectrum(folder,n)
    p = folder/"svd_results"
    load = lambda name: np.load(p/(name+".npy"),mmap_mode="r",allow_pickle=False)
    u = load("U")
    a = load("time_coefficients")
    lam = load("eigenvalues")
    check(u.shape==(3*F,500) and a.ndim==2 and a.shape[0]==n, "POD dimensions")
    with np.load(folder/"phase1_stats.npz",allow_pickle=False) as z:
        rms = np.array([z["global_rms_"+q].item() for q in "uvT"])
    check(np.all(np.isfinite(rms)) and min(rms)>0, "invalid original scales")
    if a.shape[1]<468 and (p/"Vt.npy").exists():
        v = load("Vt")
        check(v.shape==(500,n), "Vt dimensions")
        a = v[:468].T*np.sqrt(lam[:468])
    k = min(468,a.shape[1])
    check(k>=2, "too few modes")
    return u,a,lam,rms,k,original


def analyze(folder,n,windows,ranks):
    u,a,lam,rms,k,original = read_pod(folder,n)
    r = max(ranks)
    check(r<=k, "missing temporal modes")
    u = np.array(u[:,:r],dtype=float,order="F")
    a = np.array(a[:,:r],dtype=float,order="C")
    g = grams(u)
    c = a.T@a
    ev,_ = solve(g,c,F,n,False)
    err = np.abs(ev-lam[:r]).sum()/lam[:r].sum()
    check(err<1e-4, f"full spectrum mismatch {err}")
    sample = np.linspace(0,n-1,min(12,r),dtype=int)
    audit = dict(source=str(folder),N=n,rank=r,full_spectrum_l1=float(err),
                 direct_svd_l1=explicit(u,a[sample],g),
                 full_Cr=float(lam[:r].sum()/(3*F*n)),
                 full_original500=original,full_fixed_rank=metrics(ev))
    rows,fields = [],{}
    for name,i,j,t0,t1 in windows:
        aw = a[i:j]
        cov = aw.T@aw
        for rank in ranks:
            e,sc = solve(g[:,:rank,:rank],cov[:rank,:rank],F,j-i)
            row = dict(window=name,rank=rank,start_index=int(i),stop_exclusive=int(j),
                       n=int(j-i),first_tf=t0,last_tf=t1,**metrics(e))
            row.update(zip(("rms_u","rms_v","rms_T"),sc*rms))
            rows.append(row)
            if rank==r:

                L=np.linalg.cholesky((g/sc[:,None,None]**2).sum(axis=0))
                b=L.T@cov@L
                _,v=np.linalg.eigh((b+b.T)/2)
                modes=(u@np.linalg.solve(L.T,v[:,-3:][:,::-1]))/np.repeat(sc,F)[:,None]
                check(np.allclose(modes.T@modes,np.eye(3),atol=1e-7),"mode normalization")
                fields[name]=modes
    return rows,audit,fields


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["self-test","check","baseline","paired"],default="self-test")
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    paired = args.mode=="paired"
    check(not args.write or args.mode in ("baseline","paired"),"no output for this mode")
    if args.mode=="self-test":
        self_test()
        return
    windows = baseline_windows()
    _,_,_,_,k,_ = read_pod(POD,100000)
    check(k==468,"expected baseline rank 468")
    print("Baseline windows (indices half-open; first/last sample times):",windows)
    if args.mode=="check":
        return
    if paired:
        n,first,last = frames(RUN,200)
        fine = ROOT/"data"/f"pod_{first}_{last}"
        k = min(k,read_pod(fine,n)[4])
        ft = (35490+1775*np.array([first,last]))/(20490*np.sqrt(3.))
        check(first==3979 and last==13975,"review fine-grid clock")
    ranks = sorted({r for r in RANKS if r<=k}|{k})
    dest = ROOT/"data"/f"lowdim_{args.mode}_500tf_r{k}"
    if args.write:
        check(not dest.exists(),f"already exists: {dest}")
    rows,base,bm = analyze(POD,100000,windows,ranks)
    report = dict(baseline=base, ranks=ranks, normalization="per-window component RMS; uncentered",
                  clock="inferred from source and frame IDs; B1 anchored at first stored snapshot")
    if paired:
        more,report["fine"],fm = analyze(fine,n,[("fine",0,n,*ft)],ranks)
        rows.extend(more)
        report["spatial"]={}
        for name,m in bm.items():
            z=m.T@fm["fine"]
            report["spatial"][name]=dict(abs_overlap=np.abs(z).tolist(),
                pair23_cosines=np.linalg.svd(z[1:,1:],compute_uv=False).tolist(),
                top3_cosines=np.linalg.svd(z,compute_uv=False).tolist())
    stats = []
    for rank in ranks:
        for key in ("W1","W2","W2_W1","K99","S_EM"):
            vals = [x[key] for x in rows if x["rank"]==rank and x["window"]!="fine"]
            item = dict(rank=rank,metric=key,base_mean=np.mean(vals),base_sd=np.std(vals,ddof=1),
                        base_min=min(vals),base_max=max(vals))
            if paired:
                v = next(x[key] for x in more if x["rank"]==rank)
                item.update(fine=v,fine_minus_base=v-np.mean(vals))
            stats.append(item)
    print(json.dumps(report,indent=2))
    for item in stats:
        print(item)
    if args.write:
        dest.mkdir(exist_ok=False)
        for name,table in [("windows",rows),("summary",stats)]:
            with (dest/(name+".csv")).open("x",newline="",encoding="utf-8-sig") as f:
                w = csv.DictWriter(f,fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)
        (dest/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        print(dest)


if __name__=="__main__":
    main()
