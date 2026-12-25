from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import subprocess,sys
here=Path(__file__).resolve().parent
out=here.parent/'figures'
out.mkdir(exist_ok=True)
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

ink,blue,rust='#203744','#116697','#bb492b'
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':10,'axes.labelsize':11,'pdf.fonttype':42,'axes.linewidth':.6,'axes.edgecolor':ink,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.direction':'in','ytick.direction':'in','xtick.top':False,'ytick.right':False,'legend.frameon':False,'legend.fontsize':9.6})
x=pd.read_csv(here/'baseline_EMT.csv')
assert len(x)==228

def read(n):return pd.read_csv(here/(n+'.csv'))
def label(a,s):a.set_title(s,loc='left',fontsize=10,pad=5)
def finish(name):
    plt.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.035)
    plt.close()
fig,ax=plt.subplots(1,2,figsize=(6.65,2.25),layout='constrained')
z=read('metric_check').query('Ra<14000')
for a,col,title in zip(ax,['W1','joint_W1'],['(a)  Separate velocity scales','(b)  Common velocity scale']):
    a.semilogx(z.Ra,z[col],'o',color=blue if col=='W1' else rust,ms=4)
    a.axhline(.99,ls='--',color=ink,lw=.65)
    a.set(xlabel='$Ra$',ylabel='$W_1$',xticks=[10,100,1000,10000])
    label(a,title)
ax[1].set_ylim(.987,1.001)
finish('metric')

d=here
subprocess.run([sys.executable,'-B','-X','utf8','plot_combined.py'],cwd=here,check=True)
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':11,'pdf.fonttype':42,'axes.linewidth':.75,'xtick.direction':'in','ytick.direction':'in','legend.frameon':False})
blue,rust='#215778','#B44030'
r=pd.read_csv(d/'R5_fits.csv')
fig,ax=plt.subplots(2,2,figsize=(6.7,4.9),layout='constrained')
a,b,c,e=ax.flat
x=np.arange(6)
z=r[r.Ra==6.2e8]
a.plot(x,z.W1,'o-',color=blue,ms=4,label='Measured')
a.plot(x,z.W1_fit,'--',color=rust,lw=1,label='Fit at $b=1,2,4$')
a.set_ylabel('$W_1$')
a.legend(loc='upper left',fontsize=9)
for j,(k,col,mk) in enumerate([(8,blue,'o'),(16,'#307958','^'),(32,rust,'s')]):
    v=r[r.b==k]
    initial=v.W1/(1+v.W1_change/100)
    for axis,key in [(b,'W1_change'),(c,'W1_error'),(e,'ratio_error')]:
        axis.scatter(initial,v[key],s=12,marker=mk,facecolor='none',edgecolor=col,lw=.75,label=f'$b={k}$')
b.legend(loc='upper right',fontsize=8.5,handletextpad=.15)
b.set_ylabel('Change (%)')
for axis in [c,e]:
    axis.set_ylabel('Departure from fit (%)')
    axis.axhline(0,ls='--',color='.3',lw=.65)
for axis in [b,c,e]:
    axis.set(xlabel='$W_1(1)$',xlim=(.49,.99),xticks=[.5,.6,.7,.8,.9])
a.set(xticks=x,xticklabels=[1,2,4,8,16,32],xlabel='Block size $b$')
for axis,title in zip(ax.flat,[r'(a)  Leading weight at $T_{\rm dis}$','(b)  Change from $b=1$','(c)  Leading weight','(d)  Ratio $W_2/W_1$']):
    axis.set_title(title,loc='left',fontsize=11)
fig.savefig(out/'figRG.pdf',bbox_inches='tight',pad_inches=.04)
plt.close(fig)
