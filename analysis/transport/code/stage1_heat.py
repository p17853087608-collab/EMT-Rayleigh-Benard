import os
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = Path(os.environ.get("EMT_PROJECTS", ROOT.parent)).expanduser().resolve()
N, F, K = 100000, 65536, 500
PAIR = (2550000, 3000000, 4200000, 5600000)
ZERO = (2550000, 3000000, 4250000)
TF = 10250*np.sqrt(3.)
STEP = 888


def require(ok, why):
    if not ok:
        raise ValueError(why)


def cases():
    table = PROJECTS/"18_全库特征表/all_Ra_features.csv"
    with table.open(encoding="utf-8-sig") as f:
        base = list(csv.DictReader(f))
    for ra in ZERO:
        row, = [x for x in base if float(x["Ra"]) == ra]
        d = PROJECTS.parent/{"main":".","excluded":"excluded_data"}[row["source"]]/row["case"]
        yield ra, "zero", d/"pod_analysis/svd_output_rg1", None
    for tag, name in [("16_初值敏感性测试_单胞初值","single"),("13_初值敏感性测试_双胞初值","double")]:
        root = PROJECTS/tag
        labels = sum([f.read_text().split() for f in (root/"data").glob("cases_batch*.txt")],[])
        for ra in PAIR:
            key, = [s for s in labels if float(s)==ra]
            yield ra,name,root/"analysis/ema"/key/"svd_output_rg1",root/"runs"/key


def inputs(ra, name, folder, run):
    meta = json.loads((folder/"svd_summary.json").read_text())
    for key,val in dict(Ra=ra,N=N,M_3=3*F,nx=256,ny=256,K_target=K,
                        mode="rms_u_v_T",rg_coefficient=1).items():
        require(meta[key]==val, f"{folder} {key} {meta[key]} != {val}")
    with np.load(folder/"phase1_stats.npz",allow_pickle=False) as z:
        rms = np.array([float(z["global_rms_"+q].item()) for q in "uvT"])
    require(np.isfinite(rms).all() and min(rms)>0, "RMS")
    def load(key):
        return np.load(folder/"svd_results"/(key+".npy"),mmap_mode="r",allow_pickle=False)
    u,l,a = map(load,("U","eigenvalues","time_coefficients"))
    require(u.shape==(3*F,K) and a.shape[0]==N and 2<=a.shape[1]<=K, "U or coefficients")
    require(l.shape==(K,) and np.isfinite(l).all() and l[0]>0 and l[-1]>=0
            and (np.diff(l)<=0).all() and np.isclose(l.sum(),meta["total_energy"]), "eigenvalues")
    vt = None
    if run:
        vt = load("Vt")
        require(vt.shape==(K,N),"Vt")
        ini = (run/"Para/parameter.ini").read_text().splitlines()
        require(list(map(float,ini[1].split()))==[ra,.1] and ini[3].split()==["1026","1026"]
                and list(map(float,ini[5].split()))==[1,6100,.05,1000], "review sampling")
        with (run/"Flow/monitor.dat").open("rb") as f:
            require(f.readline().split()[6]==b"Nu_bulk","monitor header")
            f.seek(-512,2)
            require(int(f.read().splitlines()[-1].split()[0])>=17753001+STEP*N,"monitor short")
    print(ra,name,"K_time",K if run else a.shape[1],"C500",l.sum()/(3*F*N), flush=True)
    return u,l.astype(float),a,vt,rms


def flux_matrix(v,t,scale):
    return (scale/len(v))*(v.T @ t)


def split(b,mu,second):

    mean = float(mu @ b @ mu)
    total = float((b*second).sum())
    diag = b.diagonal()
    return dict(Q=total,Nu=1+total,Q_mean=mean,Q_fluct=total-mean,
                Q_mean_cross=mean-diag@(mu*mu),Q_cross=total-diag@second.diagonal())


def modal(v,t,l,n,scale):
    ev = np.einsum("ij,ij->j",v,v)
    et = np.einsum("ij,ij->j",t,t)
    dot = np.einsum("ij,ij->j",v,t)
    norm = np.sqrt(ev*et)
    cos = np.divide(dot,norm,out=np.full_like(dot,np.nan),where=norm>0)
    return ev,et,2*dot,cos,scale*dot*l/(n*len(v))


def monitor(run):
    if not run:
        return None
    x = np.loadtxt(run/"Flow/monitor.dat",skiprows=1,usecols=(0,6))
    require(np.isfinite(x).all() and np.all(np.diff(x[:,0])==177),"monitor gaps")
    return x


def analyze(case):
    ra,name,folder,run = case
    u,l,a,vt,rms = inputs(*case)

    scale = np.sqrt(3*ra*.71)/.1*rms[1]*rms[2]
    v = np.array(u[F:2*F],dtype=float)
    t = np.array(u[2*F:],dtype=float)
    require(np.isfinite(v).all() and np.isfinite(t).all(),"bad modes")
    ev,et,gamma,cos,q = modal(v,t,l,N,scale)
    coeff = np.sqrt(l)[:,None]*vt if run else np.asarray(a.T,dtype=float)
    k = len(coeff)
    require(np.isfinite(coeff).all(),"bad coefficients")
    if run:
        require(np.allclose(coeff[:a.shape[1],::997].T,a[::997],rtol=1e-4,atol=1e-6),"Vt mismatch")
    w = l/l.sum()
    eta = np.divide(coeff.mean(axis=1)**2,l[:k]/N,out=np.zeros(k),where=l[:k]>0)
    ident = dict(Ra=ra,start=name)
    modes = [dict(**ident,mode=i+1,W=w[i],Ev=ev[i],ET=et[i],Gamma=gamma[i],
                  cos_vT=cos[i] if np.isfinite(cos[i]) else "",Qk=q[i],
                  eta=eta[i] if i<k else "") for i in range(K)]
    summary = dict(**ident,K_time=k,C500=l.sum()/(3*N*F),W1=w[0],W2=w[1],
                   Q1=q[0],Q2=q[1],Q10sum=q[:10].sum(),Q500=q.sum(),Nu500=1+q.sum(),
                   Qpositive=q[q>0].sum(),Qnegative=q[q<0].sum(),
                   k_max_signed=int(q.argmax()+1),k_max_abs=int(abs(q).argmax()+1),
                   k_mean_available=int((w[:k]*eta).argmax()+1),
                   k_fluct_available=int((w[:k]*(1-eta)).argmax()+1),folder=str(folder))
    b = flux_matrix(v[:,:k],t[:,:k],scale)
    mon = monitor(run)
    first = 17753001 if run else 1+20001*STEP
    windows = []
    blocks = [("full",0,N),("half1",0,N//2),("half2",N//2,N)]
    blocks += [(f"B{i+1}",i*N//8,(i+1)*N//8) for i in range(8)]
    for label,i,j in blocks:
        x = coeff[:,i:j]
        mu = x.mean(axis=1)
        second = x@x.T/(j-i)
        lo,hi = first+i*STEP,first+j*STEP
        ref = ""
        if run:
            s,e = np.searchsorted(mon[:,0],[lo,hi])
            require(e>s and mon[0,0]<=lo and mon[-1,0]>=hi,"monitor coverage")
            ref = mon[s:e,1].mean()
        for r in sorted({2,10,k,min(a.shape[1],k)}):
            if r>k:
                continue
            parts = split(b[:r,:r],mu[:r],second[:r,:r])
            gap = parts["Nu"]-ref if run else ""
            windows.append(dict(**ident,window=label,rank=r,first_tf=lo/TF,
                                stop_tf=hi/TF,**parts,Nu_monitor=ref,Nu_minus_monitor=gap))
        if label=="full":
            summary["Q_time_minus_diag_at_Ktime"]=parts["Q"]-q[:k].sum()
            summary["orth_error"]=np.linalg.norm(second-np.diag(l[:k]/N))/np.linalg.norm(l[:k]/N)
            require(summary["orth_error"]<1e-4,"coefficient scaling/orthogonality")

            y = x[:,::9999]
            refq = scale*np.mean((v[:,:k]@y)*(t[:,:k]@y),axis=0)
            require(np.allclose(refq,(y*(b@y)).sum(axis=0),atol=1e-8,rtol=1e-8),"direct check")
    return summary,modes,windows


def differences(rows):
    result=[]
    for ra in PAIR:
        groups={}
        for x in rows:
            if x["Ra"]==ra and x["start"]!="zero" and x["rank"] in (2,10,500):
                groups.setdefault((x["window"],x["rank"]),{})[x["start"]]=x
        require(len(groups)==33,"missing windows")
        for (label,k),g in groups.items():
            diff={key:g["double"][key]-g["single"][key] for key in
                  ("Nu","Q_mean","Q_fluct","Q_mean_cross","Nu_monitor","Nu_minus_monitor")}
            result.append(dict(Ra=ra,window=label,rank=k,**{"delta_"+x:y for x,y in diff.items()}))
    return result


def test():
    rng=np.random.default_rng(20)
    v,t=rng.normal(size=(2,37,5))
    z=np.linalg.qr(rng.normal(size=(90,5)))[0]
    l=np.arange(5,0,-1.)
    x=(z*np.sqrt(l)).T
    b=flux_matrix(v,t,3.)
    q=modal(v,t,l,90,3.)[-1]
    for y in (x,x[:,:31]):
        part=split(b,y.mean(axis=1),y@y.T/y.shape[1])
        a,c=v@y,t@y
        np.testing.assert_allclose(part["Q"],3*np.mean(a*c))
        np.testing.assert_allclose(part["Q_mean"],3*np.mean(a.mean(1)*c.mean(1)))
        np.testing.assert_allclose(part["Q_fluct"],3*np.mean((a-a.mean(1)[:,None])*(c-c.mean(1)[:,None])))
    np.testing.assert_allclose(q.sum(),3*np.mean((v@x)*(t@x)))
    assert abs(part["Q_cross"])>1e-9
    print("PASS direct flux, signed modal sum, mean, fluctuation and subwindow cross terms")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["test","check","analyze"],default="test")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    require(not args.write or args.mode=="analyze","--write requires analyze")
    test()
    if args.mode=="test":
        return
    todo=list(cases())
    if args.mode=="check":
        for c in todo:
            inputs(*c)
        print("PASS",len(todo),"input sets")
        return
    out=ROOT/"data/stage1"
    require(not args.write or not out.exists(),"output exists; preserve previous results")
    tables=dict(summary=[],modes=[],windows=[])
    for c in todo:
        s,m,w=analyze(c)
        tables["summary"].append(s)
        tables["modes"].extend(m)
        tables["windows"].extend(w)
        print(s,flush=True)
    tables["paired"]=differences(tables["windows"])
    if args.write:
        out.mkdir(parents=True,exist_ok=False)
        for key,rows in tables.items():
            with (out/(key+".csv")).open("x",encoding="utf-8-sig",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print(out)


if __name__=="__main__":
    main()
