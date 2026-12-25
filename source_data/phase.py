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

x=pd.read_csv(here/'baseline_EMT.csv')

assert len(x)==228


g=pd.read_csv(here/'normalization_comparison.csv',float_precision='round_trip')
heat=pd.read_csv(here/'letter_budget.csv').query('1950000<=Ra<=2400000').sort_values('Ra')
fig,axes=plt.subplots(1,3,figsize=(7.65,2.53))
fig.subplots_adjust(left=.086,right=.986,bottom=.265,top=.80,wspace=.40)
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
ax=axes[2]
ax.axvline(2.25,color='#738798',ls=':',lw=.85)
for field,c,mk,lab in [('Nu_s',blue,'o','Single'),('Nu_d',rust,'s','Stacked')]:
    ax.plot(heat.Ra/1e6,heat[field],marker=mk,color=c,ms=3.2,mew=.85,mfc=c if mk=='o' else 'white',lw=1.1,label=lab)
ax.set(ylim=(4.85,7.58),yticks=[5,6,7],xticks=[2,2.1,2.2,2.3,2.4])
ax.set_xlabel(r'$Ra/10^6$',labelpad=1)
ax.set_ylabel('$Nu$',labelpad=1)
ax.legend(loc='center left',handlelength=1.35,labelspacing=.3,borderpad=.15)
for j,(ax,title) in enumerate(zip(axes,['Leading weight','Second weight','Heat transport'])):
    ax.text(0,1.074,'('+chr(97+j)+')',transform=ax.transAxes,fontsize=10.5)
    ax.text(.56,1.074,title,ha='center',transform=ax.transAxes,fontsize=10.5)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.419,.865),handlelength=1,handletextpad=.26,columnspacing=.94)
fig.text(.230,.922,r'$Ra/10^6$',ha='center',fontsize=10)
fig.savefig(out/'scales.pdf')
plt.close(fig)
a=pd.read_csv(here/'paired_EMT.csv')

s=a[a.start=='single'][['Ra','Rmean2','leader','W1']].copy()

d=a[a.start=='double'][['Ra','Rmean2','leader','W1']].copy()

h=pd.read_csv(here/'letter_budget.csv')

m=s.merge(d,on='Ra',suffixes=('_s','_d'),validate='1:1').merge(h,on='Ra',validate='1:1').sort_values('Ra')

assert len(m)==45 and (m.leader_d==1).all()

rev=(m.delta_Q_mean>0)&(m.delta_Q_fluct<0)&(m.delta_Nu<0)&(m.delta_Nu_monitor<0)

leads=m.Rmean2_s>.5

assert (rev==m.opposed).all() and (leads==(m.leader_s==2)).all()

assert (rev & leads).sum()==13 and m.loc[rev^leads,'Ra'].tolist()==[5600000.]

m.to_csv(here/'order_transport.csv',index=False)

z=m[m.Ra.between(1.45e6,6.3e6)]

assert len(z)==33


