from pathlib import Path
import numpy as np, pandas as pd, fitz, io, re, zipfile
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
out=D.parent/'figures'
def read(n):return pd.read_csv(D/(n+'.csv'),float_precision='round_trip')
g=read('normalization_comparison').sort_values(['Ra','b'])
a0=read('baseline_audit').merge(read('velocity_variances'),on='Ra',validate='1:1').sort_values('Ra').set_index('Ra')
modes=np.load(D/'leading_fields.npz')
def mode(r):
    u,v,t=modes[str(r)].astype(float)
    z=a0.loc[r]
    sign=np.sign(t[0].mean())
    return sign*u*z.urms,sign*v*z.vrms,sign*t/np.sqrt(np.mean(t*t))
ink,blue,rust,light,gray='#152e40','#145d88','#b63d23','#74a6c7','#768594'
mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':10,'axes.labelsize':11,'pdf.fonttype':42,'axes.linewidth':.65,'axes.edgecolor':ink,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.direction':'in','ytick.direction':'in','xtick.top':False,'ytick.right':False,'legend.frameon':False,'legend.fontsize':9.4,'axes.labelpad':2,'xtick.major.pad':3,'ytick.major.pad':3})
def panel(ax,tag,head='',y=1.07):
    ax.text(0,y,'('+tag+')',transform=ax.transAxes,fontsize=10.4,fontweight='bold')
    if head:ax.text(.55,y,head,transform=ax.transAxes,ha='center',fontsize=10.7)
def new(h):return plt.figure(figsize=(7.55,h))
def finish(fig,key):
    fig.savefig(out/(key+'.pdf'),dpi=400)
    plt.close(fig)
def stack(fig,key,old,offset):

    top=io.BytesIO()
    fig.savefig(top,format='pdf')
    plt.close(fig)
    with zipfile.ZipFile(D/'spatial_panels.zip') as z:bot=fitz.open(stream=z.read(old+'.pdf'),filetype='pdf')
    p=bot[0]
    labels=[b for b in p.get_text('words') if re.fullmatch(r'\([a-l]\)',b[4])]
    assert len(labels)==(8 if old!='flow6' else 12)
    for b in labels:p.add_redact_annot(fitz.Rect(b[:4]),fill=False)
    p.apply_redactions(images=0,graphics=0)
    for x,y,_,_,lab,*_ in labels:
        p.insert_text((x,y+9),'('+chr(ord(lab[1])+offset)+')',fontname='tibo',fontsize=10,color=(.07,.16,.22))
    doc=fitz.open()
    src=fitz.open(stream=top.getvalue(),filetype='pdf')
    r=src[0].rect;H=r.height+p.rect.height*r.width/p.rect.width
    q=doc.new_page(width=r.width,height=H)
    q.show_pdf_page(r,src,0)
    q.show_pdf_page(fitz.Rect(0,r.height,r.width,H),bot,0)
    doc.save(out/(key+'.pdf'),garbage=4,deflate=True)
def mark(ax,x,tag):
    ax.axvline(x,color=gray,ls=(0,(3,2)),lw=.8,zorder=0)
    ax.annotate(tag,(x,.88),xycoords=('data','axes fraction'),xytext=(4,0),textcoords='offset points',color=ink)
def key(ax,**kwargs):
    ax.legend(handlelength=1.4,handletextpad=.4,borderaxespad=.22,labelspacing=.28,**kwargs)
def bar(fig,im,loc,ticks,ori='vertical'):
    cb=fig.colorbar(im,cax=fig.add_axes(loc),orientation=ori)
    cb.set_ticks(ticks,labels=[str(t).replace('-','−') for t in ticks])
    cb.ax.tick_params(length=2,direction='in',pad=2,labelsize=9)
    cb.ax.minorticks_off()
def norm(w,maxval):return FuncNorm((lambda x:np.arcsinh(x/w),lambda y:w*np.sinh(y)),vmin=-maxval,vmax=maxval)
def draw_flow(ax,u,v,den=.43,color=ink):
    s=np.hypot(u,v).max()
    x=np.linspace(0,1,len(u))
    ax.streamplot(x,x,u/s,v/s,density=den,color=color,linewidth=.54,arrowsize=.61,minlength=.21,maxlength=4)
    ax.set(xticks=[],yticks=[],xlim=(0,1),ylim=(0,1),aspect='equal')
def field(ax,t,scale):
    ax.set(xticks=[],yticks=[])
    return ax.imshow(t,norm=scale,cmap='RdBu_r',origin='lower',extent=(0,1,0,1),interpolation='none')
def pair(fig,y=.207,h=.625):
    return [fig.add_axes([l,y,.367,h]) for l in [.091,.579]]
centers=[128,13325,2250000,620000000]
def around(i):
    r=g.Ra.unique()
    n=list(r).index(centers[i-1])
    if i==4:return np.array([617.5,620,622.5,635,652.5])*1e6
    return r[n-4:n+1] if i==2 else r[n-2:n+3]
def scores():
    rows=[]
    for i,t in enumerate(centers,1):
        for r in (g.Ra[g.Ra.between(6e8,6.55e8)].unique() if i==4 else around(i)):
            z=g[g.Ra==r]
            x=np.log(z.b.to_numpy())
            for k in (1,2):
                y=np.log(z['W'+str(k)].to_numpy())
                for n in (3,6):
                    slope,c=np.polyfit(x[:n],y[:n],1)
                    e=y-c-slope*x
                    if np.ptp(y[:n])==0:slope,c=0,y[0];e=y-c
                    r2=1-np.sum(e[:n]**2)/np.sum((y[:n]-y[:n].mean())**2) if np.ptp(y[:n]) else np.nan
                    rows.append([i,int(r),int(t==r),k,n,slope/2,r2,np.mean(e[:n]**2)**.5,np.mean(e[n:]**2)**.5 if n==3 else np.nan,100*np.expm1(np.ptp(y))])
    pd.DataFrame(rows,columns=['T','Ra','marker','k','n','x','R2','RMSE_log','extrap_RMSE_log','range_pct']).to_csv(D/'RG_neighbors.csv',index=False)
scores()
def rg(fig,box,i,k,tag,title):
    l,y,w,h=box
    low,high,q={
        (1,2):[(-5.3,-4.65,[-5.2,-5,-4.8]),(-3.77,-3.63,[-3.7]),.65],
        (2,1):[(-.4078,-.4054,[-.4075,-.4067,-.4059]),(-.0001,.0001,[0]),.69],
        (3,1):[(-.26,-.036,[-.23,-.15,-.07]),(-.00023,-.00002,[-.0002,-.0001]),.55],
        (3,2):[(-10.3,-8.25,[-10,-9]),(-3.2,-1.65,[-3,-2]),.42],
        (4,1):[(-.494,-.345,[-.48,-.38]),(-.31,.015,[-.26,-.15,-.04]),.40]}[i,k]
    bottom=fig.add_axes([l,y,w,h*q])
    top=fig.add_axes([l,y+h*(q+.063),w,h*(.937-q)])
    bottom.spines['top'].set_visible(False)
    top.spines['bottom'].set_visible(False)
    top.tick_params(axis='x',which='both',bottom=False,labelbottom=False)
    bottom.set_xlabel(r'$\ln b$')
    fig.text(l-(.067 if i==2 else .078 if (i,k)==(3,1) else .053),y+h*.5,(r'$10^3\,\ln W_1$' if i==2 else r'$\ln W_'+str(k)+'$'),rotation=90,va='center',ha='center',fontsize=11)
    fig.text(l,y+h*1.075,'('+tag+')',fontsize=10.4,fontweight='bold')
    fig.text(l+w*.56,y+h*1.075,title,ha='center',fontsize=10.7)
    colors=['#80afce','#5288b3','#092d4c','#377096','#96a8af']
    if i==2:colors=[colors[n] for n in [0,1,4,3,2]]
    if i==4:colors=[colors[n] for n in [0,2,1,3,4]]
    markers='oDs^v' if i==4 else 'os^vD' if i==2 else 'osD^v'
    for a,(lo,hi,ticks),cut in [(bottom,low,1),(top,high,0)]:
        a.set(xlim=(-.17,3.65),xticks=range(4),ylim=(lo,hi),yticks=ticks)
        a.tick_params(axis='y',labelsize=7.7 if i==2 else 8.6 if i==3 else 9)
        a.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v,pos:(f'{v*1000:.2f}' if i==2 else f'{v:g}').replace('-','−')))
        for side in (0,1):
            a.plot([side],[cut],marker=[(-1,-.55),(1,.55)],ms=6,mew=.8,ls='none',color=ink,transform=a.transAxes,clip_on=False)
        for j in ([0,2,3,4,1] if i==4 else [0,1,2,3,4] if i==2 else [0,1,4,3,2]):
            r=around(i)[j]
            z=g[g.Ra==r];x=np.log(z.b.values);y=np.log(z['W'+str(k)].values)
            yp=np.polyval(np.polyfit(x[:3],y[:3],1),x)
            c=colors[j];mk=markers[j]
            a.plot(x[:3],yp[:3],color=c,lw=1.1)
            a.plot(x[2:],yp[2:],color=c,lw=1,ls='--')
            for sl,fc in [(slice(3),c),(slice(3,None),'white')]:
                a.plot(x[sl],y[sl],mk,ms=4.4 if mk=='D' else 3.7,color=c,mfc=fc,mew=.88)
    return [Line2D([],[],marker=mk,ls='none',color=c,ms=4.1,label=f'{r/[1,1,1e6,1e8][i-1]:g}') for mk,c,r in zip(markers,colors,around(i))]
def ent(a,i):
    z=g[g.b==1].copy()
    z['DS']=z.S_EM500.diff()/np.log(z.Ra).diff()
    lo,hi,unit=[(100,160,1),(13000,13600,1e4),(2220000,2280000,1e6),(600000000,642500000,1e8)][i-1]
    z=z[z.Ra.between(lo,hi)]
    margin=.032*(hi-lo) if i==2 else 0
    a.set_xlim((lo-margin)/unit,(hi+margin)/unit)
    a.axvline(centers[i-1]/unit,color=gray,lw=.85,ls='--')
    a.plot(z.Ra/unit,z.S_EM500,'o-',color=blue,ms=2.5 if i==1 else 3.3,lw=1.1)
    a.set_xlabel(['$Ra$','$Ra/10^4$','$Ra/10^6$','$Ra/10^8$'][i-1])
    a.set_ylabel(r'$S_{\rm EM}^{(500)}$',color=blue)
    a.tick_params(axis='y',colors=blue,right=False)
    t=a.twinx();t.plot(z.Ra/unit,z.DS,'s-',color=rust,ms=2.1 if i==1 else 3,lw=.77,mfc='white')
    t.tick_params(axis='y',colors=rust,right=True,left=False);t.set_ylabel(r'$D_S$',color=rust,labelpad=1)
    if i==4:a.set_xticks([6,6.1,6.2,6.3,6.4])
    if i==2:a.set_xticks([1.30,1.32,1.34,1.36])
    if i==3:
        a.set(xticks=[2.22,2.25,2.28],yticks=[0,.4,.8])
        t.set(yticks=[-200,0,200])
    if i==1:a.set_xticks([100,115,128,145,160])
def legend(fig,handles,i,x,y):
    pref=['$Ra$','$Ra$','$Ra/10^6$','$Ra/10^8$'][i-1]
    fig.legend(handles=[Line2D([],[],ls='none',label=pref)]+handles,loc='center',bbox_to_anchor=(x,y),ncol=6,fontsize=9 if i==3 else 8.4,handlelength=.62,handletextpad=.27,columnspacing=1 if i==3 else .55)
def upper(i,key,old):
    fig=new(2.06)
    L,R={1:(36,510.2),2:(41.9,501.6),4:(43.6,499.8)}[i]
    handles=rg(fig,[L/543.6,.175,.363,.632],i,2 if i==1 else 1,'a',fr'Coarse graining near $T_{i}$')
    b=fig.add_axes([.56,.175,R/543.6-.56,.632])
    panel(b,'b',fr'Spectral entropy near $T_{i}$')
    ent(b,i)
    legend(fig,handles,i,.5,.951)
    stack(fig,key,old,2)
def weak():upper(1,'weak','flow3')
def onset():upper(2,'onset','flow4')
def dispersion():upper(4,'dispersion','flow6')
def conversion():
    fig=new(5.99)
    handles=rg(fig,[.093,.705,.213,.212],3,1,'a','Leading weight')
    rg(fig,[.389,.705,.213,.212],3,2,'b','Second weight')
    c=fig.add_axes([.70,.705,.213,.212])
    panel(c,'c','Entropy')
    ent(c,3)
    legend(fig,handles,3,.5,.976)
    pr=read('remote_proj')
    for j,ax in enumerate([fig.add_axes([l,.392,.36,.196]) for l in [.093,.553]]):
        r=[2250000,2255000][j]
        z=pr[pr.Ra==r].sort_values('block50')
        assert len(z)==100
        x=(z.block50-.5)*50
        panel(ax,'de'[j],r'$Ra=%.3f\times10^6$'%(r/1e6))
        ax.plot(x,z.single,color=blue,lw=1.2,label='Single')
        ax.plot(x,z.stacked,color=rust,lw=1.2,ls='--',label='Stacked')
        ax.set(xlim=(0,5000),ylim=(-.05,1.05),xticks=[0,1250,2500,3750,5000],yticks=[0,.5,1],xlabel=r'$\Delta t/t_f$')
        ax.set_ylabel('Projection fraction',fontsize=10)
        if not j:key(ax,loc='center right')
    for j,ra in enumerate([2400000,3000000]):
        u,v,t=mode(ra)
        for k in range(2):
            ax=fig.add_axes([.093+j*.445+.198*k,.062,.177,.223])
            panel(ax,'fghi'[j*2+k],[r'$T^{(1)}$',r'$(u,v)^{(1)}$'][k],y=1.042)
            if k==0:im=field(ax,t,norm(.5,3))
            else:draw_flow(ax,u,v)
        fig.text(.28+j*.445,.019,r'$Ra=%.1f\times10^6$'%(ra/1e6),ha='center')
    bar(fig,im,[.928,.062,.009,.223],[-3,-1,0,1,3])
    finish(fig,'conversion')
def selection():
    h=read('paired_EMT').merge(read('topology'),on=['Ra','start'],validate='1:1')
    refs=read('paired_0init45')
    z0=read('R3R4_W1W2_celltype').rename(columns={'W1_celltype':'celltype'})
    z0=z0[z0.Ra.isin(refs.Ra_0init)&z0.Ra.between(1.3e6,7e6)]
    h=h[h.Ra.between(1.3e6,7e6)]
    assert len(z0)==33 and len(h)==66
    fig,aa=plt.subplots(2,1,figsize=(7.55,3.88),sharex=True)
    fig.subplots_adjust(left=.093,right=.979,top=.895,bottom=.139,hspace=.15)
    for i,(ax,sub) in enumerate(zip(aa,[z0,h])):
        field='W1'
        ax.text(-.085,.93,'('+'ab'[i]+')',transform=ax.transAxes,fontsize=11,fontweight='bold')
        ax.axvspan(1.27,2.25,color='#D6A54C',alpha=.105,lw=0)
        ax.axvspan(2.25,7.12,color='#D97E73',alpha=.105,lw=0)
        ax.set(xlim=(1.27,7.12),xscale='log',ylim=(-.068,1.085),yticks=[0,.5,1],ylabel='$W_1$')
        ax.axvline(2.25,ls='--',color=gray,lw=.8)
        if i:
            p=sub.pivot(index='Ra',columns='start',values=field)
            ax.vlines(p.index/1e6,p.single,p.double,color='#b6b7ae',lw=.7)
        for start,col in [('zero',blue),('single',rust),('double','#b98122')]:
            z=sub[sub.start==start]
            for cell,mk in [('double','s'),('single','o')]:
                v=z[z.celltype==cell]
                ax.scatter(v.Ra/1e6,v[field],s=30 if start=='double' else 12,marker=mk,facecolors='none' if start=='double' else col,edgecolors=col,lw=.9 if start=='double' else .4,zorder=3)
    ticks=[1.5,2,2.5,3,4,5,5.6,6.3,7]
    aa[-1].set(xticks=ticks,xticklabels=[str(x) for x in ticks],xlabel='$Ra/10^6$')
    aa[-1].xaxis.set_minor_locator(mpl.ticker.NullLocator())
    fig.legend(handles=[Line2D([],[],marker=mk,ms=5,ls='none',color=c,mfc=fc,label=lab) for mk,c,fc,lab in [('o',blue,blue,'Zero start'),('o',rust,rust,'Single start'),('o','#b98122','none','Stacked start'),('o',ink,ink,'One roll'),('s',ink,ink,'Two rolls')]],ncol=5,loc='upper center',columnspacing=1,handlelength=.95,handletextpad=.33)
    finish(fig,'selection')


def transport():
    s=read('truncation_sweep').sort_values('K')
    p=np.load(D/'local_currents.npz')
    h=read('heat_modes')
    case=h.query("Ra==3000000 and start=='single'").iloc[0]
    v=read('order_transport').query('1.45e6<=Ra<=6.3e6').sort_values('Ra')
    assert len(v)==33 and (v.delta_Q_mean>0).sum()==14 and len(h)==90 and (h.Q2>h.Q1).sum()==13
    np.testing.assert_allclose([p[k].mean() for k in ['q1','q2','between','within']],
        [case.Q1,case.Q2,s.iloc[-1].B,s.iloc[-1].I],rtol=1e-5)
    with zipfile.ZipFile(D/'heat_budgets.zip') as z:
        data=np.load(io.BytesIO(z.read('source_data/field_maps.npz')))
        frac=pd.read_csv(z.open('source_data/letter_groups.csv')).query("start=='single' and K==2 and rule=='physical' and group==-1").p.item()
    cw,ccw,db=[data[k] for k in ('single2_neg','single2_pos','double2_pos')]
    avg=frac*cw+(1-frac)*ccw
    fig=new(7.11)
    a,b,c=[fig.add_axes([l,.713,width,.222]) for l,width in [(.062,.215),(.346,.286),(.724,.221)]]
    panel(a,'a','Transport near $T_3$')
    panel(b,'b','Stacked minus single')
    panel(c,'c','Modal heat flux')
    w=v.query('1950000<=Ra<=2400000')
    a.axvline(2.25,color=gray,ls='--',lw=.8)
    for k,col,mk,lb in [('Nu_s',blue,'o','Single'),('Nu_d',rust,'s','Stacked')]:
        a.plot(w.Ra/1e6,w[k],color=col,marker=mk,ms=3.6,mew=.84,mfc=col if mk=='o' else 'white',label=lb,lw=1)
    a.set(ylim=(4.9,7.56),yticks=[5,6,7],xticks=[2,2.2,2.4],xlabel='$Ra/10^6$',ylabel='$Nu$')
    key(a,loc='center left')
    full=new(4.2)
    mc=full.add_axes([.14,.19,.81,.66])
    panel(mc,'d','All prescribed starts')
    c0=c
    c=mc
    c.plot([0,.79],[0,.79],ls='--',lw=.85,color=gray)
    for k,col,mk in [(1,blue,'o'),(2,rust,'s')]:
        z=h[h.leader==k]
        c.scatter(z.Q1/z.Qsum,z.Q2/z.Qsum,s=13,facecolor='white' if k==1 else col,edgecolor=col,lw=.77 if k==1 else .4,marker=mk)
    c.set(xlim=(-.04,1.06),ylim=(-.04,.78),xticks=[0,.5,1],yticks=[0,.2,.4,.6],xlabel=r'$Q_1/Q$',ylabel=r'$Q_2/Q$')
    c.text(.705,.18,r'$Q_1>Q_2$',color=blue,ha='center',fontsize=9)
    c.text(.39,.69,r'$Q_2>Q_1$',color=rust,fontsize=9)
    c=c0
    finish(full,'transport_full')
    assert {3450000,5116400,5600000} <= set(v.Ra)
    near=v
    b.axhline(0,color=gray,lw=.6)
    for col,mk,cc,lab in [('delta_Q_mean','o',blue,r'$\Delta Q_m$'),('delta_Q_fluct','s',rust,r'$\Delta Q_f$'),('delta_Nu_monitor','D',ink,r'$\Delta Nu$')]:
        b.plot(near.Ra/1e6,near[col],marker=mk,ms=3,lw=.85,color=cc,mfc='white' if mk=='s' else cc,mew=.65,label=lab)
    b.set(xlim=(1.28,6.52),ylim=(-4.92,3.82),xticks=[2,3,4,5,6],yticks=[-4,-2,0,2],xlabel='$Ra/10^6$')
    key(b,loc='upper left',fontsize=8.2)
    c.axhline(0,color=gray,lw=.7,ls='--')
    for k,col in [(1,blue),(2,rust)]:
        profile=p['q'+str(k)].mean(axis=1)
        np.testing.assert_allclose(profile.mean(),case['Q'+str(k)],rtol=1e-5)
        height=np.linspace(0,1,len(profile))
        if k==1:c.fill_between(height,profile,0,where=profile<0,interpolate=True,color=blue,alpha=.15,lw=0)
        c.plot(height,profile,color=col,lw=1.45)
    c.set(xlim=(0,1),ylim=(-5.8,11.7),xticks=[0,.25,.5,.75,1],xticklabels=['0','0.25','0.5','0.75','1'],yticks=[-5,0,5,10],xlabel=r'Height $y/H$',ylabel=r'$\langle q_k\rangle_x$')
    c.text(.50,7.95,'$k=1$',color=blue,ha='center')
    c.text(.245,9.68,'$k=2$',color=rust,ha='left')
    fig.text(.50,.627,r'Prescribed starts at $Ra=3.0\times10^6$  ·  Two-state reconstruction',ha='center',fontsize=11.5)
    for j,(arr,label) in enumerate(zip([cw,ccw,avg,db],['Clockwise','Counterclockwise','Both directions','Stacked rolls'])):
        a=fig.add_axes([.062+j*.228,.375,.199,.2113])
        u,vv,t=arr
        flux=np.sqrt(3*3e6*.71)/.1*vv*t
        np.testing.assert_allclose(flux.mean(),[5.425,5.393,4.135,4.827][j],atol=.00052)
        im=field(a,flux,norm(2,100))
        draw_flow(a,u,vv,.47,'#1e2328')
        panel(a,'defg'[j],label,.057+1)
        a.text(.5,-.112,r'$\langle q\rangle=%.3f$'%flux.mean(),ha='center',transform=a.transAxes,fontsize=10)
    bar(fig,im,[.956,.375,.009,.2113],[-100,-20,-5,0,5,20,100])
    fig.text(.5,.323,r'Zero-field start at $Ra=3.0\times10^6$  ·  Orientation labels from 26 states',ha='center',fontsize=11.5)
    for j,k in enumerate(['between','within']):
        a=fig.add_axes([.062+.235*j,.067,.199,.2113])
        im=field(a,p[k],norm(.8,60))
        panel(a,'hi'[j],['Between directions','Within directions'][j],1.054)
        a.text(.5,-.18,('$B=' if j==0 else '$I=')+'%.3f$'%p[k].mean(),ha='center',transform=a.transAxes)
    bar(fig,im,[.51,.067,.009,.2113],[-60,-10,-2,0,2,10,60])
    a=fig.add_axes([.637,.067,.308,.2113])
    panel(a,'j','Within each direction',1.054)
    for k,mk,col,lab in [('heat_I','s',rust,'Heat current'),('fluct_within','o',blue,'Squared norm')]:
        a.plot(s.K,s[k],color=col,marker=mk,mfc=col if mk=='s' else 'white',lw=1.1,ms=4,mew=.85)
        a.text(14,s[k].iloc[-1]+6.2,lab,color=col,ha='center',fontsize=9.5)
        
    a.set(xlim=(.4,27.8),ylim=(0,76),xticks=[2,5,10,15,20,26],yticks=[0,20,40,60],xlabel='Retained states $K$',ylabel='Share (%)')
    finish(fig,'heat')
    fig=new(2.93)
    for j,k in enumerate(['q1','q2']):
        a=fig.add_axes([.054+.275*j,.245,.25,.644])
        im=field(a,p[k],norm(.8,60))
        panel(a,'ab'[j],['First state','Second state'][j])
        a.text(.5,-.115,fr'$W_{j+1}={case["W"+str(j+1)]:.3f}\quad Q_{j+1}={case["Q"+str(j+1)]:.3f}$',ha='center',transform=a.transAxes)
    bar(fig,im,[.078,.056,.475,.034],[-60,-10,-2,0,2,10,60],'horizontal')
    b=fig.add_axes([.654,.19,.323,.683])
    panel(b,'c','Heat balance')
    b.axvline(0,color=gray,lw=.6);b.axhline(0,color=gray,lw=.6)
    b.plot([-1,3.8],[1,-3.8],lw=.8,ls='--',color=gray)
    for group,col,mk in [(1,blue,'o'),(2,rust,'s')]:
        w=v[v.leader_s==group]
        b.scatter(w.delta_Q_mean,w.delta_Q_fluct,facecolor=col if group==2 else 'white',edgecolor=col,lw=.8,marker=mk,s=16,zorder=3)
    b.set(xlim=(-2.4,3.7),ylim=(-5.05,.82),xticks=[-2,0,2],yticks=[-4,-2,0],xlabel=r'$\Delta Q_m$',ylabel=r'$\Delta Q_f$')
    b.text(1.65,-1.18,r'$\Delta Q=0$',rotation=-40,fontsize=9,color=gray)
    finish(fig,'modes_balance')
    fig=new(2.16)
    a=fig.add_axes([.096,.25,.876,.68])
    v=v[v.Ra>=2.35e6]
    assert len(v)==22
    a.plot(v.Ra/1e6,v.delta_Nu_monitor,'o-',color=ink,lw=.8,ms=3.3,label=r'Monitored $\Delta Nu$')
    a.plot(v.Ra/1e6,v.delta_Q_fluct+v.delta_Q_mean,'s',mfc='none',mec=rust,ms=5.2,label=r'$\Delta Q_m+\Delta Q_f$')
    a.set(xlabel='$Ra/10^6$',ylabel='Stacked minus single',xlim=(2.25,6.4),ylim=(-2.9,-.32))
    a.axvline(2.75,color=gray,ls='--',lw=.8)
    key(a,loc='upper center',ncol=2)
    finish(fig,'closure')


def support():
    z=g[g.b==1]
    fig=new(1.97);ax=fig.add_axes([.092,.265,.882,.68])
    for r,col in enumerate(['#4477A8','#35978F','#D6A54C','#D97E73','#8E7EB5'],1):
        v=z[z.R==r]
        ax.semilogx(v.Ra,v.C500,'o',color=col,ms=3.3)
    ax.axhline(.99,ls='--',color=gray,lw=.75)
    ax.set(xlim=(8,1.6e10),xlabel='$Ra$',ylabel='$C_{500}$',ylim=(.91,1.008),xticks=[1e1,1e3,1e5,1e7,1e9])
    finish(fig,'coverage_only')
    fig=new(2.56)
    a,b=pair(fig,.225,.635)
    q=read('quarter_participation')
    a.scatter(q.W2,q.Ntime,s=16,facecolor='none',edgecolor=blue,linewidths=.75)
    a.set(xlim=(-.017,.44),ylim=(.84,4.18),xticks=[0,.1,.2,.3,.4],yticks=[1,2,3,4],xlabel='$W_2$',ylabel=r'$N_{\rm time}$')
    for r,c,m in [(4,blue,'o'),(5,rust,'s')]:
        v=z[z.R==r]
        b.scatter(1-v.W1,v.F,s=14,marker=m,edgecolor=c,facecolor='none' if r==4 else c,linewidths=.7,label='R'+str(r))
    b.set(xlim=(-.02,.60),ylim=(-.04,1),xlabel='$1-W_1$',ylabel='$F$')
    key(b,loc='lower right')
    panel(a,'a','Temporal distribution in R4')
    panel(b,'b','Velocity fluctuations')
    finish(fig,'fluctuation')
    dst=fitz.open()
    page=dst.new_page(width=510.3,height=742)
    for i,(name,cut) in enumerate([('figS11',202),('fig9',192)]):
        with zipfile.ZipFile(D/'spatial_panels.zip') as z:src=fitz.open(stream=z.read(name+'.pdf'),filetype='pdf')
        p=src[0];words=[w for w in p.get_text('words') if re.fullmatch(r'\([d-i]\)',w[4])]
        assert len(words)==6
        for w in words:p.add_redact_annot(fitz.Rect(w[:4]),fill=False)
        p.apply_redactions(images=0,graphics=0)
        for x,y,_,_,lab,*_ in words:
            p.insert_text((x,y+10),'('+chr(ord(lab[1])-3+i*6)+')',fontname='tibo',fontsize=11,color=(.07,.16,.22))
        y=i*375
        for j,head in enumerate(['Zero field','Single-roll start','Double-roll start']):
            page.insert_text((95+146*j-fitz.get_text_length(head,fontname='tiro',fontsize=12)/2,y+19),head,fontname='tiro',fontsize=12,color=(.07,.16,.22))
        page.show_pdf_page(fitz.Rect(0,y+24,p.rect.width,y+24+p.rect.height-cut),src,0,clip=fitz.Rect(0,cut,p.rect.width,p.rect.height))
    dst.save(out/'matched_fields.pdf',garbage=4,deflate=True)
if __name__=='__main__':
    weak()
    onset()
    conversion()
    dispersion()
    selection()
    transport()
    support()


import re,fitz
line=re.compile(rb'(?<!\S)([-.\d]+) ([-.\d]+) m\s+([-.\d]+) ([-.\d]+) l\s+([SB])\b')
def fix(t):
    frames=[]
    for m in line.finditer(t):
        a,b,c,d=map(float,m.groups()[:4])
        if (a==c or b==d) and abs(a-c)+abs(b-d)>25 and m[5]==b'S':
            frames.append((a,b,c,d))
    def fmt(m):
        x,y,u,v=map(float,m.groups()[:4])
        if m[5]!=b'B' or (x-u)*(y-v)!=0 or not 1<=abs(x-u)+abs(y-v)<=5:return m[0]
        for a,b,c,d in frames:
            if x==u and b==d and abs(b-y)<.015 and min(a,c)-.01<=x<=max(a,c)+.01:
                if any(abs(e-a)<.015 and abs(h-b)<.015 and f<h and e==g for e,f,g,h in frames):return b''
                if v<y:return b'%.6f %.6f m %.6f %.6f l B'%(x,y,x,2*y-v)
            if y==v and a==c and abs(x-a)<.015 and min(b,d)-.01<=y<=max(b,d)+.01:
                if any(abs(g-a)<.015 and abs(f-b)<.015 and e<g and f==h for e,f,g,h in frames):return b''
                if u<x:return b'%.6f %.6f m %.6f %.6f l B'%(x,y,2*x-u,y)
        return m[0]
    return line.sub(fmt,t)

def style_archived():

    for name in ('signed','fig1','figS2','figS10','persistence'):
        path=out/(name+'.pdf')
        with fitz.open(path) as doc:
            page=doc[0]
            changed=False
            for x in set(page.get_contents()+[r[0] for r in page.get_xobjects()]):
                t=doc.xref_stream(x)
                if not t or len(t)<500:continue
                u=fix(t)
                if name=='fig1':
                    def colorbar(m):
                        a,b,c,d=map(float,m.groups()[:4])
                        if a==c and abs(b-d-1.8)<.001 and m[5]==b'B':
                            return b'%.6f %.6f m %.6f %.6f l B'%(a,b,c,b+1.8)
                        return m[0]
                    u=line.sub(colorbar,u)
                if u!=t:
                    doc.update_stream(x,u)
                    changed=True
            if changed:doc.save(path.with_suffix('.tmp'),deflate=True)
        if changed:path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
    style_archived()
