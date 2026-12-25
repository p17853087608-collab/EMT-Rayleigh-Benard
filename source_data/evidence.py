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


def read(n):return pd.read_csv(here/(n+'.csv'))

pr=read('remote_proj')

spec=read('all_scales')

def joint(a,df):
    x=np.linspace(0,.60,101)
    for k in [1,.5,.1]:
        a.plot(x,x*k,color='#77838b',ls='--' if k==1 else ':',lw=.8,zorder=0)
    for r,c,m in [(4,blue,'o'),(5,rust,'s')]:
        z=df[df.R==r]
        a.scatter(1-z.W1,z.W2,s=12,marker=m,edgecolors=c,facecolors='none' if r==4 else c,linewidths=.65,alpha=.85,label=f'R{r}',clip_on=True)
    a.set(xlim=(-.022,.61),ylim=(-.018,.48),xticks=[0,.2,.4,.6],yticks=[0,.2,.4],xlabel='$1-W_1$',ylabel='$W_2$')
    a.legend(loc='upper left',fontsize=8,handletextpad=.1,borderaxespad=.15,labelspacing=.15)
bs=[1,2,4,8,16,32]

def label(a,s):a.set_title(s,loc='left',fontsize=10,pad=5)

def finish(name):

    plt.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.035)

    plt.close()

fig,ax=plt.subplots(1,3,figsize=(6.65,2.22))

fig.subplots_adjust(left=.075,right=.988,top=.82,bottom=.23,wspace=.42)

for a,r,tag in zip(ax[:2],[2250000,2255000],['(d)','(e)']):

    z=pr[pr.Ra==r]

    j=(z.block50-.5)*50

    a.plot(j,z.single,color=blue,lw=1,label='Single')

    a.plot(j,z.stacked,color=rust,lw=1,ls='--',label='Stacked')

    a.set(xlim=(0,5000),ylim=(-.04,1.04),xticks=[0,2500,5000],xlabel=r'$\Delta t/t_f$')

    label(a,tag+r'  $Ra=%.3f\times10^6$'%(r/1e6))

ax[0].set_ylabel('Projection fraction')

ax[0].legend(loc='center right',fontsize=8.8,handlelength=1.4)

a=ax[-1]

joint(a,read('r4_r5_residual'))
label(a,'(f)  Residual weight')
finish('paths')

fig,ax=plt.subplots(2,2,figsize=(6.65,3.95),layout='constrained')

for i,(a,r,k,lab) in enumerate(zip(ax.flat,[128,13325,2250000,620000000],[1,1,2,1],['Ra=128$ (metric test)',r'$T_{\mathrm{on}}$',r'$T_{\mathrm{re}}$',r'$T_{\mathrm{dis}}$'])):

    z=spec[spec.Ra==r]

    for n,c,marker,ls in [('W',blue,'o','-')]:

        a.plot(np.arange(6),z[n+str(k)],ls=ls,color=c,marker=marker,ms=4,mfc=c if n=='W' else 'none',lw=.9,label='$'+n+'_'+str(k)+'$')

    a.set(xticks=np.arange(6),xticklabels=bs,xlabel='$b$')

    if i==1:a.set(ylim=(.99998,1.00002),yticks=[.99999,1,1.00001])

    a.ticklabel_format(style='plain',axis='y',useOffset=False)

    a.set_title('('+chr(97+i)+')  '+('$T_'+str(i+1)+'$'),loc='left',fontsize=10,pad=5)

    a.legend(loc='upper left',bbox_to_anchor=(.27,1.24),ncol=2,handlelength=1.5)

finish('weights')

fig,ax=plt.subplots(1,2,figsize=(6.65,2.25),layout='constrained')

segcols={1:'#4477A8',2:'#35978F',3:'#D6A54C',4:'#D97E73',5:'#8E7EB5'}

for a,col,title in zip(ax,['C500','W1'],['(a)  $C_{500}$','(b)  $W_1$']):

    for R,z in spec[spec.b==1].groupby('R'):

        a.semilogx(z.Ra,z[col],'o',color=segcols[R],ms=2.8)

    a.set(xlabel='$Ra$',xticks=[1e1,1e4,1e7,1e10])

    label(a,title)

ax[0].axhline(.99,ls='--',color=ink,lw=.6)

finish('coverage')

fig,axs=plt.subplots(2,2,figsize=(6.65,4.9),layout='constrained')
a,b,c,e=axs.flat
v=read('r4_r5_residual')
joint(a,v)
label(a,'(a)  Full scan in R4 and R5')
for reg,col,mk in [(4,blue,'o'),(5,rust,'s')]:
    t=v[v.R==reg]
    for ax,y in [(b,t.W2),(e,t.F)]:
        ax.scatter(t.residual,y,s=14,marker=mk,facecolor='none' if reg==4 else col,edgecolor=col,linewidths=.7,alpha=.8,label=f'R{reg}')
b.set(xlim=(.039,.060),ylim=(.0015,.0044),xlabel='$1-W_1$',ylabel='$W_2$')
b.ticklabel_format(style='sci',axis='y',scilimits=(-3,-3),useMathText=True)
b.yaxis.get_offset_text().set_visible(False)
b.set_ylabel(r'$10^3 W_2$')
label(b,'(b)  Near the concentrated records')
q=read('quarter_participation')
c.scatter(q.W2,q.Ntime,s=14,facecolor='none',edgecolor=blue,linewidths=.7)
c.set(xlim=(-.017,.44),ylim=(.84,4.18),xticks=[0,.1,.2,.3,.4],yticks=[1,2,3,4],xlabel='$W_2$',ylabel=r'$N_{\rm time}$')
label(c,'(c)  Temporal distribution in R4')
e.set(xlim=(-.02,.60),ylim=(-.04,1),xlabel='$1-W_1$',ylabel='$F$')
label(e,'(d)  Velocity fluctuations')
finish('residual')
fig,ax=plt.subplots(1,2,figsize=(6.65,2.25),layout='constrained')

z=read('metric_check').query('Ra<14000')

for a,col,title in zip(ax,['W1','joint_W1'],['(a)  Separate velocity scales','(b)  Common velocity scale']):

    a.semilogx(z.Ra,z[col],'o',color=blue if col=='W1' else rust,ms=4)

    a.axhline(.99,ls='--',color=ink,lw=.65)

    a.set(xlabel='$Ra$',ylabel='$W_1$',xticks=[10,100,1000,10000])

    label(a,title)

ax[1].set_ylim(.987,1.001)

finish('metric')

