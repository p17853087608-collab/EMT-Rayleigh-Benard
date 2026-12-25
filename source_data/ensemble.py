from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
from matplotlib.transforms import Affine2D
from matplotlib.ticker import MaxNLocator


CONFIG = dict(data='rbc_ra1e7_modes10.npz', output=None,
              frame=99900, dt=0.05, modes=10, time_window=50,
              width_mm=180, height_mm=108, dpi=600, cmap='RdBu_r',
              arrow_stride=20, quiver_scale=.42, side_adiabatic=True)

def main():
    p=argparse.ArgumentParser(description="Generate the ensemble illustration.")
    p.add_argument('--data',default=None)
    p.add_argument('--output',default=CONFIG['output'],help='PDF output path (default: ../figures/fig1.pdf)')
    p.add_argument('--frame',type=int,default=CONFIG['frame'])
    p.add_argument('--dt',type=float,default=CONFIG['dt'])
    p.add_argument('--modes',type=int,default=CONFIG['modes'])
    p.add_argument('--window',type=float,default=CONFIG['time_window'])
    p.add_argument('--width-mm',type=float,default=CONFIG['width_mm'])
    p.add_argument('--height-mm',type=float,default=CONFIG['height_mm'])
    p.add_argument('--dpi',type=int,default=CONFIG['dpi'])
    args=p.parse_args()
    path=Path(args.data) if args.data else Path(__file__).resolve().parent/CONFIG['data']
    d=np.load(path,allow_pickle=False)
    U,coeff,rms,frac=d['U'],d['coefficients'],d['rms'],d['energy_fraction']
    nx,ny=int(d['nx']),int(d['ny']); nframes,nstored=coeff.shape
    if U.shape!=(3*nx*ny,nstored): raise ValueError('Unexpected SVD dimensions')
    if not 2<=args.frame<nframes: raise ValueError(f'frame must be 2 to {nframes-1}')
    if not 1<=args.modes<=nstored: raise ValueError(f'modes must be 1 to {nstored}')
    if min(args.dt,args.window,args.width_mm,args.height_mm)<=0: raise ValueError('positive parameters required')
    def reconstruct(idx):
        return (U[:,:args.modes]@coeff[idx,:args.modes]).reshape(3,ny,nx)*rms[:,None,None]
    u,v,T=reconstruct(args.frame)
    modes=U[:,:2].reshape(3,ny,nx,2)
    times=np.arange(nframes)*args.dt
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
        'font.size':7.2,'axes.linewidth':.55,'xtick.major.width':.5,'ytick.major.width':.5,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'savefig.facecolor':'white','axes.unicode_minus':True})
    fig=plt.figure(figsize=(args.width_mm/25.4,args.height_mm/25.4))
    ink='#24343d'; gray='#53646c'; blue='#2878a9'; red='#c34d49'; cmap=plt.get_cmap(CONFIG['cmap'])

    W,H=180.,108.
    def box(x,y,w,h):
        return [x/W,1-(y+h)/H,w/W,h/H]
    def label(x,y,s,fs=9.,**kw):
        kw.setdefault('ha','center');kw.setdefault('va','center')
        kw.setdefault('color',ink)
        return fig.text(x/W,1-y/H,s,fontsize=fs,**kw)
    def title(x,y,tag,heading):
        label(x,y,'('+tag+')',10.,fontweight='bold',ha='left')
        label(x+6.3,y,heading,9.8,ha='left')
    def arrow(x1,y1,x2,y2,style='-|>'):
        fig.add_artist(FancyArrowPatch((x1/W,1-y1/H),(x2/W,1-y2/H),
            arrowstyle=style,mutation_scale=8,transform=fig.transFigure,
            lw=.75,color=ink,shrinkA=.3,shrinkB=.3))
    def field(x,y,size,z,limit):
        ax=fig.add_axes(box(x,y,size,size))
        im=ax.imshow(z,origin='lower',extent=[0,1,0,1],cmap=cmap,vmin=-limit,
                     vmax=limit,interpolation='bilinear')
        ax.set_xticks([]);ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color(gray);sp.set_linewidth(.52)
        return ax,im
    def bar(im,cx,y,width,v,decimals):
        ax=fig.add_axes(box(cx-width/2,y,width,1.15))
        cb=fig.colorbar(im,cax=ax,orientation='horizontal',ticks=[-v,0,v])
        cb.set_ticklabels([f'−{v:.{decimals}f}','0',f'{v:.{decimals}f}'])
        cb.ax.tick_params(labelsize=8.3,pad=1,length=1.8,width=.48,colors=ink)
        cb.outline.set_edgecolor(gray);cb.outline.set_linewidth(.42)
    title(1,3,'a','Cavity and flow')
    title(91,3,'b','Reconstructed velocity and temperature')
    title(1,54,'c','From a snapshot to the ensemble')
    title(91,54,'d','Eigen microstates and amplitudes')

    edge,top=26.,13.
    ax=fig.add_axes(box(9,top,edge,edge))
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    ax.add_patch(Rectangle((0,0),1,1,facecolor='white',edgecolor=ink,lw=.9,clip_on=False))
    for y,c in [(1,blue),(0,red)]:
        ax.plot([0,1],[y,y],lw=2.6,color=c,solid_capstyle='butt',clip_on=False)
    label(22,9,r'$T_c-T_m=-\Delta T/2$',color=blue)
    label(22,43,r'$T_h-T_m=+\Delta T/2$',color=red)
    if CONFIG['side_adiabatic']:
        for x0 in (6.7,37.3):
            label(x0,26,'adiabatic',8.4,rotation=90,color=gray)
    arrow(2.6,top,2.6,top+edge,'<->')
    label(2.6,26,r'$H$',9,bbox=dict(facecolor='white',edgecolor='none',pad=.8))
    arrow(41.5,21.,41.5,31.);label(43.7,25.6,r'$g$',9.4)
    arrow(12,36,19.2,36,'->');arrow(12,36,12,28.8,'->')
    label(20.7,36.,r'$x$');label(12,27.,r'$y$')
    label(62,9,r'$T,\ \mathbf{u}$',9.5)
    ax,imT=field(49,top,edge,T,.5)
    step=CONFIG['arrow_stride']
    x=(np.arange(nx)+.5)/nx;y=(np.arange(ny)+.5)/ny
    X,Y=np.meshgrid(x[::step],y[::step])
    ax.quiver(X,Y,u[::step,::step],v[::step,::step],color=ink,angles='xy',
              scale_units='xy',scale=CONFIG['quiver_scale'],width=.0044,
              headwidth=3.5,headlength=4.5)
    bar(imT,62,41.5,21,.5,1)
    label(63.5,3.,r'$Ra=10^7,\quad Pr=0.71,\quad Ma=0.1$',9)
    arrow(78,26,87,26)
    vmax=max(float(np.max(abs(u))),float(np.max(abs(v))))
    for j,(z,name) in enumerate(zip([u,v,T],[r'$u$',r'$v$',r'$T$'])):
        x0=91+30*j
        label(x0+edge/2,9,name,9.5)
        ax,im=field(x0,top,edge,z,.5 if j==2 else vmax)
        if j==1: bar(im,119,41.5,44,vmax,3)
        if j==2: bar(im,164,41.5,21,.5,1)

    label(22,60.5,'Fields at $t_j$',8.8)
    for i,(q,color) in enumerate(zip('uvT',['#e2edf5','#e4efef','#f7e8e1'])):
        y=65+9*i
        r=fig.add_axes(box(5,y,34,8))
        r.axis('off')
        r.add_patch(Rectangle((0,0),1,1,fc=color,ec='none'))
        r.text(.5,.5,r'$\mathbf{'+q+r'}(t_j)$',ha='center',va='center',color=ink,fontsize=9.6)
    label(64,60.5,'Snapshot matrix',8.8)
    arrow(41.8,78,47,78)

    matrix=fig.add_axes(box(49,65,30,26))
    matrix.set(xlim=(0,30),ylim=(0,3));matrix.axis('off')
    for i,(q,pale,accent) in enumerate(zip('uvT',
            ['#e2edf5','#e4efef','#f7e8e1'],['#bfd8ec','#c3e0df','#f2cbb8'])):
        y0=2-i
        matrix.add_patch(Rectangle((0,y0),30,1,fc=pale,ec='none'))
        matrix.add_patch(Rectangle((6,y0),18,1,fc=accent,ec='none'))
        matrix.text(15,y0+.5,rf'$\mathbf{{{q}}}(t_j)/s_{q}$',
                    va='center',ha='center',fontsize=9.6,color=ink)
    for x0 in (2,4,26,28):
        matrix.plot([x0,x0],[0,3],lw=.5,color='white')
    for y0 in (1,2):
        matrix.plot([0,30],[y0,y0],lw=.85,color='white')
    matrix.add_patch(Rectangle((6,0),18,3,fill=False,ec=gray,lw=.55,clip_on=False))
    label(22,98,rf'$\Delta t={args.dt:g}\,t_f,\quad N_t=10^5$',9.1)
    label(64,98,r'$X=[\ldots,\mathbf{x}_j,\ldots]$',9.6)
    arrow(81,78,86.2,78)

    centers=[99.,114.,129.]
    for x0,q in zip(centers,['u','v','T']):
        label(x0,60.5,'$'+q+r'_k(\mathbf{x})$',9.1)
    label(161.9,60.5,r'$a_k(t)$',9.2)
    start=np.searchsorted(times,max(0,times[-1]-args.window))
    for k,y0 in enumerate([64.,79.]):
        label(89.8,y0+6.5,str(k+1),8.6)
        for j,x0 in enumerate(centers):
            z=modes[j,:,:,k]
            ax,im=field(x0-6.5,y0,13,z/(np.max(abs(z)) or 1),1)
        ax=fig.add_axes(box(148.6,y0,26.6,13))
        ax.plot(times[start:],coeff[start:,k],color=ink,lw=.7)
        ax.set_xlim(times[start],times[-1]+args.dt)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        if args.window==50 and args.dt==.05 and nframes==100000:
            ax.set_xticks([4950,4975,5000])
        else: ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=8.1,pad=1.1,length=1.8,colors=ink)
        for sp in ax.spines.values(): sp.set_color(gray)
        ax.set_ylabel(rf'$a_{k+1}$',fontsize=8.8,labelpad=1,color=ink)
        ax.yaxis.set_label_coords(-.34,.5)
        if k==0: ax.tick_params(labelbottom=False)
        else: ax.set_xlabel(r'$t_{\rm rel}/t_f$',fontsize=9.,labelpad=1.3,color=ink)
    bar(im,114,95.5,28,1,0)
    out=(Path(args.output) if args.output else Path(__file__).resolve().parents[1]/"figures"/'fig1')
    out=(out if out.suffix.lower()=='.pdf' else out.with_suffix('.pdf'))
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=args.dpi,facecolor='white')
    plt.close(fig)
    print(f'frame {args.frame}, {args.modes} modes, retained weight {frac[:args.modes].sum()*100:.6f}%')
    print('Output:',str(out))

if __name__=='__main__': main()
