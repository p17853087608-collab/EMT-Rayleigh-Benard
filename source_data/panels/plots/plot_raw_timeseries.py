from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src/fig2"))
import plot_style as style

SRC = Path(__file__).resolve().parents[1]/"src/fig2"
NU, U = '#2c567b', '#b7452d'


def main():
    style.apply()
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','pdf.fonttype':42})
    fig = plt.figure(figsize=(9,9.65))
    grid = fig.add_gridspec(5,2,left=.087,right=.911,bottom=.06,top=.964,wspace=.51,hspace=.53)
    for j in range(10):
        with np.load(SRC / f'1e{j+1}.npz') as arrays:
            step,u,nu = arrays['step'],arrays['u'],arrays['nu']
        t = step/17753.
        win = (t>=1000)&(t<=6000)
        assert win.sum()==501497
        start = t<1000
        lo,hi = min(0,nu[t<=6000].min()),nu[t<=6000].max()
        pad=.09*(hi-lo)
        sub = grid[j//2,j%2].subgridspec(1,2,width_ratios=[1,2.3],wspace=.085)
        ax,bx = [fig.add_subplot(pos) for pos in (sub[0],sub[1])]
        ax.set_xscale('log')
        ax.set_xlim(.009,1000)
        ax.set_xticks([.01,1,10])
        ax.set_xticklabels([r"$10^{-2}$","1","10"])
        ax.xaxis.set_minor_locator(NullLocator())
        bx.set_xlim(1000,6000)
        bx.set_xticks([1000,3500,6000])
        bx.set_facecolor('#f1f6f9')
        for a,sel in ((ax,start),(bx,win)):
            b=a.twinx()
            a.set_ylim(lo-pad,hi+pad)
            if j<4:
                a.set_yticks([0,.5,1])
            elif j==8:
                a.set_yticks([-40,0,50,100,150])
            else:
                a.yaxis.set_major_locator(MaxNLocator(nbins=4))
            a.axhline(0,color='#81949d',lw=.70,ls=':')
            a.plot(t[sel],nu[sel],lw=.70,color=NU,alpha=.79,rasterized=True)
            b.set_yscale('log')
            b.set_ylim(4e-9,.11)
            b.set_yticks([1e-8,1e-6,1e-4,1e-2])
            b.yaxis.set_minor_locator(NullLocator())
            b.plot(t[sel],u[sel],lw=.70,color=U,rasterized=True)
            a.tick_params(axis='x',labelsize=11.1,pad=2,length=2)
            a.tick_params(axis='y',colors=NU,left=a==ax,labelleft=a==ax,labelsize=11.1,pad=2,length=2)
            b.tick_params(axis='y',colors=U,right=a==bx,labelright=a==bx,labelsize=11.1,pad=2,length=2)
            for sp in [*a.spines.values(),*b.spines.values()]:
                sp.set_color('#637888')
                sp.set_linewidth(.48)
            if a==bx:
                for axis,y,c in [(a,nu,NU),(b,u,U)]:
                    axis.axhline(y[win].mean(),lw=.8,color=c,ls='--')
                b.set_ylabel(r'$U_{\rm rms}^{\rm raw}$',fontsize=11.5,color=U,labelpad=1)
            else:
                a.set_ylabel(r'$Nu_{\rm bulk}$',fontsize=11.5,color=NU,labelpad=2)
        def rsd(x):
            pct=100*x[win].std()/x[win].mean()
            if np.ptp(x[win]) == 0:
                return '0'
            if pct < .0001:
                return f'{pct:.6f}'
            return f'{pct:.2g}'
        ax.set_title(rf'({chr(97+j)}) $Ra=10^{{{j+1}}}$' ,loc='left',fontsize=12,pad=6)
        bx.text(0,1.06,rf'$Nu$  {rsd(nu)}%',transform=bx.transAxes,color=NU,fontsize=11.3)
        bx.text(1,1.06,rf'$U$  {rsd(u)}%',transform=bx.transAxes,ha='right',color=U,fontsize=11.3)
        if j>=8:
            ax.set_xlabel(r'$t/t_f$ (log)',fontsize=11.3,labelpad=1)
            bx.set_xlabel(r'$t/t_f$ (linear)',fontsize=11.3,labelpad=2)
    out=Path(__file__).resolve().parents[1]/"pdf"/'fig2.pdf'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out,dpi=400)
    plt.close(fig)
    print(out)


if __name__=='__main__':
    main()
