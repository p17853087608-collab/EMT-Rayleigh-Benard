from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
here=Path(__file__).resolve().parent
out=here.parent/'figures'
out.mkdir(exist_ok=True)
ink,blue,rust='#203744','#116697','#bb492b'
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':10,'axes.labelsize':11,'pdf.fonttype':42,'axes.linewidth':.6,'axes.edgecolor':ink,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'legend.frameon':False,'legend.fontsize':9.6})
g=pd.read_csv(here/'normalization_comparison.csv',float_precision='round_trip')
heat=pd.read_csv(here/'letter_budget.csv').query('1950000<=Ra<=2400000').sort_values('Ra')

fig=plt.figure(figsize=(8,5.05))
axes=[fig.add_axes([x,y,.22,.296]) for y in [.566,.108] for x in [.078,.39,.696]]
colors=['#75a5c5','#0b365e','#3375a3']
for i,ax in enumerate(axes[:2]):
    for ra,c,mk in zip([2245000,2250000,2255000],colors,'os^'):
        sel=g[g.Ra==ra].sort_values('b')
        xx=np.log(sel.b.values)
        yy=np.log(sel['W'+str(i+1)].values)
        assert len(xx)==6
        slope,intercept=np.polyfit(xx,yy,1)
        ax.plot(xx,slope*xx+intercept,color=c,ls='--',lw=1.1)
        ax.plot(xx,yy,mk,mew=.95,mfc='white',color=c,ms=4.6 if mk=='s' else 4.1,label=f'{ra/1e6:.3f}')
    ax.set(xticks=range(4),xlim=(-.18,3.65))
    ax.set_ylim((-.266,.04) if i==0 else (-11,-.6))
    ax.set_yticks([-.24,-.18,-.12,-.06,0] if i==0 else [-10,-8,-6,-4,-2])
    ax.set_xlabel(r'$\ln b$',labelpad=1)
    ax.set_ylabel(r'$\ln W_'+str(i+1)+'$',labelpad=1)

z=g[g.b==1].sort_values('Ra').copy()
z['D']=z.S_EM500.diff()/np.log(z.Ra).diff()
z=z[z.Ra.between(2220000,2280000)]
ax=axes[2]
ax.axvline(2.25,color='#738798',ls=':',lw=.85)
ax.plot(z.Ra/1e6,z.S_EM500,'o-',lw=1.35,ms=3.5,color=blue)
ax.set(xlim=(2.217,2.283),xticks=[2.22,2.25,2.28],ylim=(-.04,.84),yticks=[0,.2,.4,.6,.8])
ax.set_xlabel(r'$Ra/10^6$',labelpad=1)
ax.set_ylabel(r'$S_{\rm EM}^{(500)}$',color=blue,labelpad=1)
ax.tick_params(axis='y',colors=blue,right=False)
ax.spines['left'].set_color(blue)
t=ax.twinx()
t.spines['left'].set_visible(False)
t.spines['right'].set_color(rust)
t.plot(z.Ra/1e6,z.D,'s-',lw=.88,ms=3,mfc='white',color=rust)
t.set(ylim=(-260,380),yticks=[-200,0,200])
t.tick_params(axis='y',colors=rust)
t.set_ylabel(r'$D_S$',color=rust,labelpad=1)
pr=pd.read_csv(here/'remote_proj.csv')
for ax,r in zip(axes[3:5],[2250000,2255000]):
    z=pr[pr.Ra==r].sort_values('block50')
    assert len(z)==100
    j=(z.block50-.5)*50
    ax.plot(j,z.single,color=blue,lw=1.2,label='Single')
    ax.plot(j,z.stacked,color=rust,lw=1.2,ls='--',label='Stacked')
    ax.set(xlim=(0,5000),ylim=(-.04,1.04),xticks=[0,2500,5000],yticks=[0,.25,.5,.75,1])
    ax.set_xlabel(r'$\Delta t/t_f$',labelpad=1)
axes[3].set_ylabel('Projection fraction',labelpad=1)
axes[3].legend(loc='center right',handlelength=1.4)
ax=axes[5]
ax.axvline(2.25,color='#738798',ls=':',lw=.85)
for field,c,mk,lab in [('Nu_s',blue,'o','Single'),('Nu_d',rust,'s','Stacked')]:
    ax.plot(heat.Ra/1e6,heat[field],marker=mk,color=c,ms=3.2,mew=.85,mfc=c if mk=='o' else 'white',lw=1.1,label=lab)
ax.set(ylim=(4.85,7.58),yticks=[5,6,7],xticks=[2,2.1,2.2,2.3,2.4])
ax.set_xlabel(r'$Ra/10^6$',labelpad=1)
ax.set_ylabel('$Nu$',labelpad=1)
ax.legend(loc='center left',handlelength=1.35,labelspacing=.3,borderpad=.15)

for j,(ax,title) in enumerate(zip(axes,['Leading weight','Second weight','Spectral entropy',r'$Ra=2.250\times10^6$',r'$Ra=2.255\times10^6$','Heat transport'])):
    ax.text(0,1.063,'('+chr(97+j)+')',transform=ax.transAxes,fontsize=11)
    ax.text(.56,1.063,title,ha='center',transform=ax.transAxes,fontsize=11)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.39,1.008),handlelength=1,handletextpad=.26,columnspacing=.94)
fig.text(.248,.959,r'$Ra/10^6$',ha='center',fontsize=10)
fig.savefig(out/'fig3_rolls.pdf')
plt.close(fig)
