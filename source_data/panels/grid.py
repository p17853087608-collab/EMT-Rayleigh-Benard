from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
out = Path(__file__).resolve().parent
v = np.genfromtxt(out.parent/"grid_figureS20.csv", delimiter=",", names=True)
x = v["window"]
plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":10,
    "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,
    "xtick.major.width":.6,"ytick.major.width":.6,"axes.edgecolor":"#344650"})
fig,axes = plt.subplots(1,2,figsize=(7.15,2.53))
fig.subplots_adjust(left=.091,right=.985,bottom=.198,top=.765,wspace=.33)
blue,rust="#155989","#b04721"
for i,ax in enumerate(axes):
    ax.set(xlim=(.45,10.55),xticks=x,xlabel="Baseline window")
    ax.tick_params(length=2.7,pad=3,labelsize=9)
    ax.grid(axis="y",lw=.52,color="#d7dee1")
    ax.set_axisbelow(True)
    ax.text(-.20,1.213,"("+chr(97+i)+")",transform=ax.transAxes,weight="bold",fontsize=11)
    ax.text(0,1.213,["Baseline mode 2","Modes 2 and 3 together"][i],transform=ax.transAxes,weight="bold",fontsize=11)
    if i==0:
        ax.set(ylim=(-.04,1.04),yticks=np.arange(0,1.01,.2),ylabel="Absolute inner product")
        series=[("O22","Fine mode 2"),("O23","Fine mode 3")]
    else:
        ax.set(ylim=(.986,1.0005),yticks=[.988,.992,.996,1],ylabel="Cosine of principal angle")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        series=[("cos_max","Smaller angle"),("cos_min","Larger angle")]
    offset = np.where((x==4)&(i==0),.145,0.)
    for k in range(len(x)):
        ax.plot([x[k]-offset[k],x[k]+offset[k]],[v[key][k] for key,_ in series],color="#abbac2",lw=.9,zorder=1)
    for j,(key,label) in enumerate(series):
        c=[blue,rust][j]
        ax.plot(x+(2*j-1)*offset,v[key],ls="",marker=["o","D"][j],ms=[5,4.4][j],mfc=[c,"white"][j],mec=c,mew=1.1,label=label)
    ax.legend(loc="lower left",bbox_to_anchor=(-.04,1.015),frameon=False,ncol=2,fontsize=9,
              borderaxespad=0,handlelength=1.3,handletextpad=.3,columnspacing=1.3)
fig.savefig(out/"pdf/figS16.pdf")
