from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

CONFIG = {'figsize':(10.24,6.375),'dpi':300,'output':None,
          'font':'STIXGeneral','ink':'#1f252b','grid':'#a5b6bf','muted':'#6d7b85',
          'blue':'#247faf','orange':'#df6a31','bluefill':'#e1eef4','orangefill':'#f9eae4'}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output',default=CONFIG['output'],help='PDF output path (default: <project>/pdf/figS1.pdf)')
 p.add_argument('--dpi',type=int,default=CONFIG['dpi'])
 args=p.parse_args()
 if args.dpi<=0:raise ValueError('dpi must be positive')
 plt.rcParams.update({'font.family':CONFIG['font'],'mathtext.fontset':'stix','font.size':10,
                      'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
 fig=plt.figure(figsize=CONFIG['figsize'],facecolor='white')
 ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,2048);ax.set_ylim(1275,0);ax.set_aspect('equal');ax.axis('off')
 ink,grid,muted,blue,orange=(CONFIG[k] for k in ('ink','grid','muted','blue','orange'))
 def txt(x,y,s,fs=10,ha='center',va='center',color=None,**kw):
  return ax.text(x,y,s,fontsize=max(fs,12.6),ha=ha,va=va,color=color or ink,**kw)
 def line(x1,y1,x2,y2,color=grid,lw=.65,ls='-',z=1):
  ax.plot([x1,x2],[y1,y2],color=color,lw=lw,ls=ls,zorder=z,solid_capstyle='butt')
 def rect(x,y,w,h,fc='none',ec=ink,lw=.7,z=1):
  ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,linewidth=lw,zorder=z))
 def circle(x,y,r,fc='white',ec=muted,lw=.8,z=3):
  ax.add_patch(Circle((x,y),r,facecolor=fc,edgecolor=ec,linewidth=lw,zorder=z))
 def arrow(x1,y1,x2,y2,color=ink,lw=1.0,ms=7,z=5,shrink=0):
  a=FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=ms,linewidth=lw,color=color,shrinkA=shrink,shrinkB=shrink,zorder=z);ax.add_patch(a)
 def heading(x,y,letter,title):
  txt(x,y,f'({letter})',13,ha='left');txt(x+69,y,title,13,ha='left')
 def ringgrid(cx,cy,spacing):
  for i in [-1,0,1]:
   line(cx-spacing-15,cy+i*spacing,cx+spacing+15,cy+i*spacing,lw=.65)
   line(cx+i*spacing,cy-spacing-15,cx+i*spacing,cy+spacing+15,lw=.65)
  for i in [-1,0,1]:
   for j in [-1,0,1]:circle(cx+i*spacing,cy+j*spacing,6,ec='#718894')
 def pair_arrows(cx,cy,span):

  for dx,dy in [(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1),(0,1),(1,1)]:
   d=np.array([dx,dy],float); d=d/np.linalg.norm(d); perp=np.array([-d[1],d[0]])
   end=np.array([dx,dy],float)*span
   for sign,col in [(-1,blue),(1,orange)]:
    start=np.array([cx,cy])+perp*sign*3+d*10
    e=np.array([cx,cy])+end+perp*sign*3-d*8
    arrow(*start,*e,col,lw=1.2,ms=7)

 heading(52,50,'a','D2Q9 populations on the RBC lattice')
 x0,y0,x1,y1=140,145,441,445
 for k in range(13):
  x=x0+(x1-x0)*k/12;y=y0+(y1-y0)*k/12
  line(x,y0,x,y1,lw=.5);line(x0,y,x1,y,lw=.5)
  for j in range(13):circle(x,y0+(y1-y0)*j/12,3.1,fc='#6d8793',ec='#6d8793',lw=.2)
 line(x0,y0,x1,y0,color=blue,lw=3.0,z=3);line(x0,y1,x1,y1,color='#cf554d',lw=3.0,z=3)
 line(x0,y0,x0,y1,color=ink,lw=.8);line(x1,y0,x1,y1,color=ink,lw=.8)
 txt(291,122,r'$\theta_c=-0.5$',11,color=blue);txt(291,470,r'$\theta_h=+0.5$',11,color='#d05248')
 rect(315,269,51,51,fc='#e7f4fa',ec=blue,lw=.9,z=3);circle(340.5,294.5,7,fc=blue,ec=blue,lw=.5,z=4)
 line(366,269,627,155,color=muted,lw=.65,ls=(0,(3,2)));line(366,320,627,429,color=muted,lw=.65,ls=(0,(3,2)))
 cx,cy,sp=772,292,121;ringgrid(cx,cy,sp);pair_arrows(cx,cy,sp)
 circle(cx,cy,13,fc=ink,ec='white',lw=.6,z=8);txt(cx,cy,'0',10,color='white',zorder=9)
 for (x,y,n) in [(912,292,'1'),(772,143,'2'),(624,292,'3'),(772,439,'4'),(912,153,'5'),(632,153,'6'),(632,431,'7'),(912,431,'8')]:txt(x,y,n,11)
 txt(663,499,r'$f_i$',13,color=blue);txt(862,499,r'$g_i$',13,color=orange)
 txt(766,538,r'$w_0=4/9,\ w_{1:4}=1/9,\ w_{5:8}=1/36$',10)
 txt(280,518,r'$1026\times1026$ nodes (schematic)',10)
 txt(280,557,r'$u=v=0$ on walls',10)

 heading(1073,50,'b','One GPU thread per lattice node')
 txt(1566,95,r'Block of $128\times1$ threads along $x$ (compressed)',11,color=blue)
 left=1204;right=1974;top=107;bottom=260;steps=96.25
 for i in range(9):line(left+i*steps,top,left+i*steps,bottom,lw=.6)
 for y in [154,207,260]:line(left,y,right,y,lw=.6)
 rect(left,154,right-left,53,fc=CONFIG['bluefill'],ec=blue,lw=1.15,z=2)
 for i in range(1,8):line(left+i*steps,154,left+i*steps,207,lw=.6,z=3)
 xs=[1252,1348,1445,1541,1733,1830,1926]
 for yy in [128,181,234]:
  for x in xs:circle(x,yy,5.0 if yy==181 else 4.0,fc=blue if yy==181 else '#9aacb5',ec='none',lw=0,z=4)
 for yy in [127,180,233]:txt(1637,yy,r'$\cdots$',15,color=muted)
 for y,s in [(128,r'$b_y+1$'),(181,r'$b_y$'),(234,r'$b_y-1$')]:txt(1189,y,s,11,ha='right')
 for x,n in zip(xs,['0','1','2','3','125','126','127']):txt(x,284,n,10)
 txt(1554,336,r'$x=128b_x+t_x,\qquad y=b_y,\qquad k=x+n_x y$',12)
 txt(1554,382,r'$N=n_xn_y,\qquad \mathrm{grid}=(\lceil n_x/128\rceil,n_y)$',11)

 txt(1155,469,r'$f_i$',12,color=blue);txt(1155,524,r'$g_i$',12,color=orange)
 block_x=[1210,1286,1362,1438,1590,1666,1742]
 for yy,fill in [(449,CONFIG['bluefill']),(505,CONFIG['orangefill'])]:
  for x in block_x:rect(x,yy,71,37,fc=fill,ec='none',lw=0)
  txt(1547,yy+18,r'$\cdots$',14);txt(1842,yy+18,r'$iN+k$',10,ha='left')
 txt(1560,568,r'Adjacent threads access adjacent $k$',10)

 heading(52,647,'c','Local collision and push streaming')
 ringgrid(256,845,99)

 for dx,dy in [(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1),(0,1),(1,1)]:
  d=np.array([dx,dy],float);d/=np.linalg.norm(d);perp=np.array([-d[1],d[0]])
  for sg,col in [(-1,blue),(1,orange)]:
   s=np.array([256,845])+d*11+perp*sg*3;e=np.array([256,845])+d*49+perp*sg*3
   line(*s,*e,color=col,lw=2.5,z=5)
 circle(256,845,12,fc=ink,ec='white',lw=.8,z=7);txt(256,845,r'$k$',10,color='white',zorder=8)
 txt(256,992,r'Read 9 $f_i$ + 9 $g_i$',11);txt(256,1033,'Old buffer',10,color=muted)
 txt(528,743,'Moments',11);txt(528,780,'BGK + force',11);arrow(435,845,621,845,color=muted,lw=1.3,ms=11)
 ringgrid(810,845,99);pair_arrows(810,845,99)
 circle(810,845,12,fc=ink,ec='white',lw=.8,z=7);txt(810,845,r'$k$',10,color='white',zorder=8)
 txt(934,845,r'$k+1$',10,ha='left');txt(823,992,'Stream to neighbors',11);txt(823,1033,'New buffer',10,color=muted)
 txt(527,1098,r'$f_i^{*}=f_i-\tau_f^{-1}(f_i-f_i^{\mathrm{eq}})+\mathcal{F}_i$',12)
 txt(527,1153,r'$g_i^{*}=g_i-\tau_g^{-1}(g_i-g_i^{\mathrm{eq}})$',12)
 txt(527,1214,r'$h_i^{\mathrm{new}}(\mathbf{x}+\mathbf{c}_i)=h_i^{*}(\mathbf{x}),\qquad h\in\{f,g\}$',11)

 heading(1073,647,'d','GPU updates and scheduled CPU output')
 txt(1536,701,'Distribution buffers remain in GPU memory',11)
 for (x,y,fill,s,col) in [(1121,754,CONFIG['bluefill'],r'$\mathtt{f0\_d}\ [9N]$',blue),
                           (1121,809,CONFIG['orangefill'],r'$\mathtt{g0\_d}\ [9N]$',orange),
                           (1701,754,CONFIG['bluefill'],r'$\mathtt{f1\_d}\ [9N]$',blue),
                           (1701,809,CONFIG['orangefill'],r'$\mathtt{g1\_d}\ [9N]$',orange)]:
  rect(x,y,246,47,fc=fill,ec='none');txt(x+123,y+23,s,11,color=col)
 arrow(1383,776,1679,776,muted,lw=1,ms=8);txt(1530,748,'odd step',9,color=muted)
 arrow(1679,840,1383,840,muted,lw=1,ms=8);txt(1530,870,'even step',9,color=muted)

 rect(1122,918,371,59,ec='#83929b',lw=.8);rect(1620,918,371,59,ec='#83929b',lw=.8)
 txt(1308,948,'Collision + push',12);txt(1805,948,'Boundary correction',12);arrow(1507,947,1601,947,ink,lw=.9,ms=9)
 arrow(1304,985,1304,1125,muted,lw=.9,ms=8);txt(1330,1082,r'$u,v,T$, mask on save steps',10,ha='left')
 txt(1304,1145,r'GPU $\rightarrow$ CPU',10)

 rect(1127,1167,82,75,ec=blue,lw=.6)
 for j in range(1,4):line(1127+j*82/4,1167,1127+j*82/4,1242,blue,lw=.5);line(1127,1167+j*75/4,1209,1167+j*75/4,blue,lw=.5)
 arrow(1226,1204,1298,1204,muted,lw=.9,ms=7);rect(1315,1185,40,38,fc='#d2e5ee',ec='none')
 txt(1391,1204,r'CPU: $4\times4$ average $\rightarrow$ save $\rightarrow$ EMA',11,ha='left')
 out=Path(args.output) if args.output else Path(__file__).resolve().parents[1]/"pdf"/'figS1'
 out=out if out.suffix.lower()=='.pdf' else out.with_suffix('.pdf')
 out.parent.mkdir(parents=True,exist_ok=True)
 fig.savefig(out,dpi=args.dpi,facecolor='white')
 plt.close(fig);print('Saved',str(out))

if __name__=='__main__':main()
