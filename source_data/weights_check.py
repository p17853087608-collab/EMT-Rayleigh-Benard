from pathlib import Path
import pandas as pd
import numpy as np
d=Path(__file__).resolve().parent
def read(n):return pd.read_csv(d/(n+'.csv'))
def save(x,n):x.to_csv(d/(n+'.csv'),index=False)
g=read('all_scales').sort_values(['Ra','b'])
assert len(g)==1368 and not g.duplicated(['Ra','b']).any()
assert (g.C500>.90).all() and (g.K90<=g.n).all()
for k in ('1','2'):
    g['tilde_W'+k]=g['W'+k]/g.C500
    g['W'+k+'_slope']=np.log(g['W'+k]/g.groupby('Ra')['W'+k].shift())/(2*np.log(2))
g['residual']=1-g.W1
g['higher']=g.residual-g.W2
g['rho2']=g.W2/g.residual.where(g.residual>0)
save(g,'normalization_comparison')
z=g[g.b==1].copy()
save(z,'baseline_EMT')
a=z[z.R>=4].copy()
save(a,'r4_r5_residual')
joint=g[g.R>=4].copy()
assert joint.groupby(['b','R']).size().tolist()==[67,47]*6
assert (joint.higher>=0).all()
save(joint,'joint_scales')
med=joint.groupby(['b','R']).agg(n=('Ra','size'),W2_median=('W2','median'),higher_median=('higher','median'),rho_median=('rho2','median'))
med.to_csv(d/'residual_by_scale.csv')
q=read('quarters').query('R==4').copy()
cols=['share21','share22','share23','share24']
np.testing.assert_allclose(q[cols].sum(axis=1),1,atol=1e-7)
assert len(q)==67 and set(q.Ra)==set(a[a.R==4].Ra)
q['Ntime']=1/q[cols].pow(2).sum(axis=1)
save(q[['Ra','W2','Ntime']+cols],'quarter_participation')
for reg,t in a.groupby('R'):
    print('F vs residual rank correlation',reg,t.F.rank().corr(t.residual.rank()))
examples=a[a.Ra.isin([2315000,3000000,617500000,620000000,625000000])].copy()
w=examples.tilde_W1
examples['Dtail']=np.exp((examples.S_EM500+w*np.log(w)+(1-w)*np.log(1-w))/(1-w))
save(examples,'residual_examples')
r=g[g.R==5].copy()
r['ratio']=r.W2/r.W1
for k in ['W1','ratio']:
    x=r.pivot(index='b',columns='Ra',values=k)
    b=np.log(x.index.values)
    s,t=np.polyfit(b[:3],np.log(x.values[:3]),1)
    pred=np.exp(b[:,None]*s+t)
    r[k+'_fit']=pred.T.ravel()
    r[k+'_error']=100*(r[k]/r[k+'_fit']-1)
    r[k+'_change']=100*(r[k]/r.groupby('Ra')[k].transform('first')-1)
save(r,'R5_fits')
h=read('paired_input').merge(read('pair_coverage'),on=['Ra','start'],validate='one_to_one')
assert len(h)==90
for col in list(h):
    if col.startswith('tilde_'): h[col[6:]]=h.pop(col)*h.C500
for i in ('1','2'):
    assert np.allclose(h['M'+i]/h.Mtotal,h['Rmean'+i])
    h['F'+i]=h['W'+i]*(1-h['eta'+i])
h['R500']=h.C500-h.W1-h.W2
save(h,'heat_modes')
save(h[[c for c in h if not c.startswith('Q')]],'paired_EMT')
for start,name in zip(['zero','single','double'],['R3R4_W1W2_celltype','table_W1W2_A_dT_celltype','Ra_W1W2_A_dT_celltype']):
    t=read('topology').query('start==@start')
    v=z if start=='zero' else h[h.start==start]
    t=t.merge(v[['Ra','W1','W2']],validate='one_to_one',how='left')
    assert not t.isna().any().any()
    t['W1+W2']=t.W1+t.W2
    save(t.rename(columns={'celltype':'celltype_W1' if start=='double' else 'W1_celltype'}),name)

from zipfile import ZipFile
keys=['Ra','start']
with ZipFile(d/'spectra_and_projections.zip') as archive:
    v=pd.read_csv(archive.open('source_data/paired_moments.csv')).rename(columns={'W':'tilde_W'})
v=v.merge(read('pair_coverage'),on=keys,validate='many_to_one')
assert len(v)==45000 and not v.duplicated(keys+['mode']).any()
v['W']=v.C500*v.tilde_W
v['M']=v.W*v.eta
v['F']=v.W*(1-v.eta)
v['P']=v.M/v.groupby(keys).M.transform('sum')
v['old_M']=v.tilde_W*v.eta
delta=np.max(np.abs(v.P-v.old_M/v.groupby(keys).old_M.transform('sum')))
assert delta<1e-12
v=v.drop(columns='old_M')
save(v,'paired_moments_full')
hh=h.set_index(keys).sort_index()
np.testing.assert_allclose(v.groupby(keys).M.sum(),hh.Mtotal,atol=1e-12)
np.testing.assert_allclose(v.groupby(keys).W.sum(),hh.C500,atol=1e-12)
for k in [1,2]:
    vv=v[v['mode']==k].set_index(keys).sort_index()
    for col,ref in [('W','W'),('P','Rmean'),('M','M')]:
        np.testing.assert_allclose(vv[col],hh[ref+str(k)],atol=1e-12)
assert (h.Rmean2>.5).sum()==13 and (h.Rmean1>.5).sum()==77
print('Paired mean-share invariance, max abs change:',delta)
