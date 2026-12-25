from pathlib import Path

import subprocess,sys,fitz,re

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

import pandas as pd

import numpy as np

d=Path(__file__).resolve().parent

out=d.parent/'figures'

def run(*args):subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=d,check=True)

for i,name in enumerate(['R3R4_W1W2_celltype','table_W1W2_A_dT_celltype','Ra_W1W2_A_dT_celltype']):

    run('plot_three_panel.py','--csv',name+'.csv','--out',f'figS{7+i}.pdf','--ct','celltype_W1' if i==2 else 'W1_celltype')

run('plot_w1_two.py')

run('plot_combined.py')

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

h=pd.read_csv(d/'paired_EMT.csv')

fig,axes=plt.subplots(2,1,sharex=True,figsize=(6.1,2.95),layout='constrained')

for a,key,lab,tag in zip(axes,['W1','Rmean1'],['$W_1$','$P_1$'],['(a)','(b)']):

    for s,col,m in [('single',rust,'o'),('double',blue,'s')]:

        v=h[(h.start==s)&h.Ra.between(2.4e6,6.3e6)]

        a.plot(v.Ra/1e6,v[key],marker=m,color=col,ms=4,mfc=col if s=='single' else 'white',lw=.9,label=s.title()+'-roll start')

    a.tick_params(top=True,right=True)

    a.set(ylabel=lab,ylim=(-.06,1.09),yticks=[0,.5,1])

    a.text(-.118,.91,tag,transform=a.transAxes)

axes[0].legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,fontsize=9)

ticks=[2.4,2.75,3.45,4.2,5.1164,5.6,6.3]

axes[1].set(xlabel='$Ra/10^6$',xticks=ticks,xticklabels=list(map(str,ticks)),xlim=(2.33,6.4))

fig.savefig(out/'rank.pdf',bbox_inches='tight',pad_inches=.035)

plt.close(fig)


p=out/'flow6.pdf'

doc=fitz.open(stream=p.read_bytes(),filetype='pdf')

page=doc[0]

v=pd.read_csv(d/'baseline_EMT.csv').set_index('Ra')

def token(s):return b'<'+s.encode().hex().encode()+b'>'

raw=page.read_contents()

cut=raw.rindex(b'39.115 19 Tm')

head,strip=raw[:cut],raw[cut:]

for i,ra in enumerate([7.5e8,1e9,5e9,1e10]):

    row=v.loc[ra]

    for old,new in [(f' = {[69.9,65.8,64.2,66.5][i]}%',f' = {100*(row.W1+row.W2):.1f}%'),('99','90'),(f' = {[173,192,236,234][i]}',f' = {int(row.K90)}')]:

        strip=strip.replace(token(old),token(new),1)

if raw!=head+strip:

    page.wrap_contents()

    ref=doc.get_new_xref()

    doc.update_object(ref,'<<>>')

    doc.update_stream(ref,head+strip)

    page.set_contents(ref)

    p.write_bytes(doc.tobytes(garbage=3,deflate=True))

assert page.get_text().count('K90')==4


