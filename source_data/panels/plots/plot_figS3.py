from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from matplotlib.colors import Normalize

CONFIG={'data':'ra1e5_temperature_modes.npz','frame':0,'output':None,
        'visual_scale':0.186533,'dpi':300,'figsize':(10.24,7.13),'cmap':'RdBu_r'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default=None,help='path to temperature modal data (.npz)')
    parser.add_argument('--frame',type=int,default=CONFIG['frame'])
    parser.add_argument('--visual-scale',type=float,default=CONFIG['visual_scale'],help='input temperature RMS from the baseline table')
    parser.add_argument('--output',default=CONFIG['output'],help='PDF output path (default: <project>/pdf/figS3.pdf)')
    parser.add_argument('--dpi',type=int,default=CONFIG['dpi'])
    args=parser.parse_args()
    data_path=Path(args.data) if args.data else Path(__file__).resolve().parents[1]/"src/figS3"/CONFIG['data']
    d=np.load(data_path,allow_pickle=False);basis=d['temperature_U'];coef=d['time_coefficients'];nx=int(d['nx']);ny=int(d['ny'])
    if not 0<=args.frame<len(coef):raise ValueError(f'frame must be between 0 and {len(coef)-1}')
    if basis.shape!=(nx*ny,coef.shape[1]):raise ValueError('Incompatible spatial modes and time coefficients')
    T=(basis@coef[args.frame]).reshape(ny,nx)*args.visual_scale
    def block_average(a,c):
        h,w=a.shape
        if h%c or w%c:raise ValueError('block size must divide field shape')
        return a.reshape(h//c,c,w//c,c).mean(axis=(1,3))

    demo=np.array([[1.76,1.88,2.03,2.13],[.20,.43,.76,1.01],[-.51,-.43,-.19,.05],[-.62,-.71,-.69,-.57]])
    reduced=block_average(demo,2)
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
      'font.size':10,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,
      'svg.fonttype':'none','savefig.facecolor':'white'})
    fig=plt.figure(figsize=CONFIG['figsize'],facecolor='white'); ink='#252d35'; muted='#72818e'; cmap=plt.get_cmap(CONFIG['cmap'])
    def text(x,y,s,size=10,**kw):kw.setdefault('color',ink);return fig.text(x,y,s,fontsize=max(size,12.7),**kw)
    def title(x,y,letter,s):text(x,y,f'({letter})',13.0,va='center');text(x+.04,y,s,13.0,va='center')
    def blank_axes(box):
        ax=fig.add_axes(box);ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_linewidth(.8);spine.set_color(ink)
        return ax
    def field_axes(box,arr,lines=False):
        ax=blank_axes(box);im=ax.imshow(arr,origin='lower',cmap=cmap,vmin=-.5,vmax=.5,interpolation='nearest')
        if lines:
            for t in np.arange(.5,arr.shape[0],1):ax.axhline(t,color='white',lw=.22,alpha=.45)
            for t in np.arange(.5,arr.shape[1],1):ax.axvline(t,color='white',lw=.22,alpha=.45)
        return ax,im
    def arrow(start,end):fig.add_artist(FancyArrowPatch(start,end,transform=fig.transFigure,arrowstyle='-|>',mutation_scale=10,lw=1.0,color=ink))
    title(.045,.958,'a','Extract the fluid region')

    a0=blank_axes([.057,.716,.124,.178]);a0.imshow(T,origin='lower',extent=[.06,.94,.06,.94],cmap=cmap,vmin=-.5,vmax=.5,interpolation='nearest');a0.set_xlim(0,1);a0.set_ylim(0,1)
    for x,y,w,h in [(0,0,1,.06),(0,.94,1,.06),(0,.06,.06,.88),(.94,.06,.06,.88)]:
        a0.add_patch(Rectangle((x,y),w,h,facecolor='#e9edf0',edgecolor=ink,lw=.5,hatch='////',zorder=2))
    a0.set_aspect('auto')
    field_axes([.294,.716,.124,.178],T)
    arrow((.203,.805),(.268,.805))
    text(.119,.686,r'$258\times258$',12.5,ha='center')
    text(.356,.686,r'$256\times256$',12.5,ha='center')
    title(.515,.958,'b','Non-overlapping block averaging')
    text(.728,.916,r'Applied separately to $u$, $v$ and $T$',10.8,ha='center')

    def demo_grid(box,vals,highlight):
        ax=blank_axes(box);n=vals.shape[0]
        ax.imshow(vals,origin='upper',cmap=cmap,norm=Normalize(vmin=-2.13,vmax=2.13),interpolation='nearest')
        for j in range(1,n):ax.axhline(j-.5,color='white',lw=.85);ax.axvline(j-.5,color='white',lw=.85)
        if n==4:
            ax.axhline(1.5,color=ink,lw=.75);ax.axvline(1.5,color=ink,lw=.75)
        for i in range(n):
            for j in range(n):
                v=vals[i,j]; ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=10.5,color=('white' if v>1.4 else ink))
        x,y,w,h=highlight;ax.add_patch(Rectangle((x-.5,y-.5),w,h,fill=False,edgecolor='#e77b36',lw=1.5,zorder=5))
        return ax

    demo_grid([.534,.712,.130,.188],demo,(0,0,2,2))
    demo_grid([.793,.712,.130,.188],reduced,(0,0,1,1))
    arrow((.686,.805),(.770,.805));text(.729,.855,r'$b=2$',11.5,ha='center')
    text(.728,.645,r'Illustrative values for a $4\times4$ array.',8.3,ha='center',color=muted)

    for yy in [.625,.244]:fig.add_artist(plt.Line2D([.045,.955],[yy,yy],transform=fig.transFigure,color='#e1e7eb',lw=.8))
    title(.045,.592,'c','Six spatial resolutions from the same snapshots')

    factors=[1,2,4,8,16,32];lefts=[.050,.194,.338,.482,.626,.770]
    ims=[]
    for i,(c,left) in enumerate(zip(factors,lefts),1):
        arr=block_average(T,c);ax,im=field_axes([left,.334,.118,.171],arr,lines=(c>=16));ims.append(im)
        text(left+.059,.516,rf'$b={c}$',11,ha='center')
        n=256//c;text(left+.059,.306,rf'${n}\times{n}$',10,ha='center')
    cax=fig.add_axes([.912,.324,.011,.190]);cb=fig.colorbar(ims[0],cax=cax,ticks=[-.4,0,.4]);cb.ax.tick_params(labelsize=12.6,length=2,pad=2);cb.set_label(r'$T$',rotation=0,labelpad=11,fontsize=12);cb.outline.set_linewidth(.5)
    title(.045,.208,'d','Analysis at each scale')
    boxes=[(.053,.090,.238,.044),(.381,.090,.238,.044),(.708,.090,.238,.044)]
    labels=['Global RMS normalization','Joint snapshot matrix','Randomized SVD']
    for (x,y,w,h),label in zip(boxes,labels):
        fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.0001,rounding_size=.003',transform=fig.transFigure,facecolor='#f7f9fa',edgecolor='#a9b6c2',linewidth=.8))
        text(x+w/2,y+h/2,label,10.5,ha='center',va='center')
    arrow((.305,.112),(.363,.112));arrow((.633,.112),(.690,.112))
    text(.045,.016,r'$Ra=10^5$. The two-mode reconstruction excludes the enlarged border in (a).',9,color=muted)
    out=Path(args.output) if args.output else Path(__file__).resolve().parents[1]/"pdf"/'figS3'
    out=out if out.suffix.lower()=='.pdf' else out.with_suffix('.pdf')
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=args.dpi,facecolor='white')
    plt.close(fig)
    print('frame:',args.frame,'visual_scale:',args.visual_scale,'fine range:',(float(T.min()),float(T.max())))
    print('2x2 means:',reduced.tolist())
    print('saved:',str(out))

if __name__=='__main__':main()
