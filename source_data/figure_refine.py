from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
here=Path(__file__).resolve().parent
out=here.parent/'figures'
ink,blue,rust='#172d3a','#185d87','#b53e23'
mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':10,
    'axes.labelsize':11,'pdf.fonttype':42,'axes.linewidth':.65,'axes.edgecolor':ink,
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
    'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
    'xtick.major.width':.6,'ytick.major.width':.6,'legend.frameon':False})
def finish(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.04,dpi=500)
    plt.close(fig)
def title(a,tag,lab):
    a.text(0,1.058,'('+tag+')',transform=a.transAxes,weight='bold',va='baseline',fontsize=10.6)
    a.text(.57,1.058,lab,ha='center',transform=a.transAxes,va='baseline',fontsize=10.6)
h=pd.read_csv(here/'heat_modes.csv')
s=pd.read_csv(here/'truncation_sweep.csv').sort_values('K')
p=np.load(here/'local_currents.npz')
case=h.query("Ra==3000000 and start=='single'").iloc[0]
np.testing.assert_allclose([p[k].mean() for k in ['q1','q2','between','within']],
    [case.Q1,case.Q2,s.iloc[-1].B,s.iloc[-1].I],rtol=1.e-5)
def maps(keys,heads,labels):
    fig=plt.figure(figsize=(7.15,2.90))
    norm=FuncNorm((lambda x:np.arcsinh(x/.8),lambda y:.8*np.sinh(y)),vmin=-60,vmax=60)
    for i,key in enumerate(keys):
        a=fig.add_axes([.012+.281*i,.245,.261,.644])
        im=a.imshow(p[key],origin='lower',extent=(0,1,0,1),norm=norm,cmap='RdBu_r',interpolation='none')
        a.set(xticks=[],yticks=[])
        title(a,'ab'[i],heads[i])
        a.text(.5,-.117,labels[i],ha='center',transform=a.transAxes,fontsize=10.2)
    cb=fig.colorbar(im,cax=fig.add_axes([.054,.05,.458,.034]),orientation='horizontal')
    ticks=[-60,-10,-2,0,2,10,60]
    cb.set_ticks(ticks,labels=[str(t).replace('-','−') for t in ticks])
    cb.ax.tick_params(length=2.5,direction='out',pad=2,labelsize=9)
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(.45)
    a=fig.add_axes([.643,.245,.345,.644])
    return fig,a


fig,a=maps(['q1','q2'],['First state','Second state'],
    [fr'$W_{i}={case["W"+str(i)]:.3f}\quad Q_{i}={case["Q"+str(i)]:.3f}$' for i in (1,2)])
title(a,'c','Modal heat currents')
assert len(h)==90 and (h.Qsum>0).all() and ((h.Q2>h.Q1)==(h.leader==2)).all()
a.plot([0,.8],[0,.8],lw=.85,ls=(0,(4,3)),color='#82939b')
for k,c,mk in [(1,blue,'o'),(2,rust,'s')]:
    v=h[h.leader==k]
    a.scatter(v.Q1/v.Qsum,v.Q2/v.Qsum,s=18,facecolor='white' if k==1 else c,edgecolor=c,lw=.85 if k==1 else .4,marker=mk)
a.set(xlim=(-.04,1.055),ylim=(-.04,.78),xticks=np.arange(0,1.01,.2),yticks=[0,.2,.4,.6],
      xlabel=r'$Q_1/Q$',ylabel=r'$Q_2/Q$')
a.text(.30,.667,'13 records',color=rust,fontsize=9.5)
a.text(.64,.385,'77 records',color=blue,fontsize=9.5)
a.text(.394,.365,r'$Q_1=Q_2$',rotation=45,ha='center',va='top',color='#536774',fontsize=9)
finish(fig,'currents')

v=pd.read_csv(here/'order_transport.csv').query('1.45e6<=Ra<=6.3e6').sort_values('Ra')
assert len(v)==33 and (v.delta_Q_mean>0).sum()==14
fig=plt.figure(figsize=(7.15,2.92))
a=fig.add_axes([.085,.18,.475,.705])
b=fig.add_axes([.66,.18,.327,.705])
title(a,'a','Change in heat transport')
title(b,'b','Heat balance')
r=v.Ra/1e6
a.axhline(0,color='#7a8d96',lw=.6)
for field,mk,c,ms,lab in [('delta_Q_mean','o',blue,3.6,r'$\Delta Q_m$'),('delta_Q_fluct','s',rust,3.4,r'$\Delta Q_f$'),('delta_Nu_monitor','D',ink,3,r'$\Delta Nu$')]:
    a.plot(r,v[field],marker=mk,ms=ms,lw=.85,color=c,mfc='white' if mk=='s' else c,mew=.68,label=lab)
a.set(xlim=(1.28,6.52),ylim=(-4.92,3.82),xticks=[1.5,2,3,4,5,6],yticks=[-4,-2,0,2],xlabel=r'$Ra/10^6$',ylabel='Double minus single')
a.legend(loc='upper left',ncol=1,fontsize=9.4,handlelength=1.6,labelspacing=.16,borderaxespad=.28,handletextpad=.5)
b.axvline(0,color='#82939b',lw=.6)
b.axhline(0,color='#82939b',lw=.6)
b.plot([-1,3.8],[1,-3.8],lw=.8,ls='--',color='#82939b')
for group,c,mk in [(1,blue,'o'),(2,rust,'s')]:
    w=v[v.leader_s==group]
    b.scatter(w.delta_Q_mean,w.delta_Q_fluct,facecolor=c if group==2 else 'white',edgecolor=c,lw=.8,marker=mk,s=16,zorder=3)
b.set(xlim=(-2.4,3.7),ylim=(-5.05,.82),xticks=[-2,0,2],yticks=[-4,-2,0],xlabel=r'$\Delta Q_m$',ylabel=r'$\Delta Q_f$')
b.text(1.65,-1.18,r'$\Delta Q=0$',rotation=-40,fontsize=9,color='#536774')
for ra,loc,lab in [(2.70,(-1.65,-2.2),'2.70'),(2.75,(-.96,-3.18),'2.75'),(5.6,(2.82,-3.48),'5.60')]:
    row=v[v.Ra==ra*1e6].iloc[0]
    b.annotate(lab,(row.delta_Q_mean,row.delta_Q_fluct),loc,ha='center',va='center',fontsize=9.1,
               arrowprops=dict(arrowstyle='-',color=ink,lw=.6,shrinkB=3))
finish(fig,'order_heat')

fig,a=maps(['between','within'],['Between orientations','Within orientations'],
    [fr'$B={p["between"].mean():.3f}$',fr'$I={p["within"].mean():.3f}$'])
title(a,'c','Within-orientation shares')
for key,mk,c,lab in [('heat_I','s',rust,'Heat current'),('fluct_within','o',blue,'Squared norm')]:
    a.plot(s.K,s[key],color=c,marker=mk,mfc=c if mk=='s' else 'white',lw=1.1,ms=4.1,mew=.85)
    a.text(15.3,s[key].iloc[-1]+5.2,lab,color=c,ha='center',fontsize=9.7)
    a.text(25.8,s[key].iloc[-1]-7.2,f'{s[key].iloc[-1]:.1f}%',ha='right',color=c,fontsize=9.6)
a.set(xlim=(.4,27.8),ylim=(0,72),xticks=[2,5,10,15,20,26],yticks=[0,20,40,60],xlabel='Retained states $K$',ylabel='Share (%)')
finish(fig,'weight_heat')

