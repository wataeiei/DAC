from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
OUT=Path(__file__).resolve().parent
D=json.loads((OUT/'three_dataset_quality.json').read_text())['datasets']
d=pd.read_csv(OUT/'quality_wallclock_seed42.csv');a=d[d.method=='All-LoRA'].sort_values('wall_time_s');o=d[d.method=='Ours'].sort_values('wall_time_s')
plt.rcParams.update({'font.family':'Nimbus Roman','font.size':6.4,
 'font.weight':'normal','axes.labelweight':'normal','axes.labelsize':6.5,
 'xtick.labelsize':5.8,'ytick.labelsize':5.8,
 'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.55})
fig=plt.figure(figsize=(3.5,1.65));left=fig.add_axes([.105,.20,.450,.66]);right=left.twinx();curve=fig.add_axes([.720,.20,.265,.66])
colors={'bicubic':'#CDD3D9','base':'#B8AA9C','all':'#7D8998','ours':'#1F6FD1'};green='#2F8C62'
keys=['bicubic','base','all','ours']
bicubic={
 'UCM':{'psnr':25.2683848327656,'psnr_std':0.0,'clip':0.37355501389659956,'clip_std':0.0},
 'AID':{'psnr':25.626952544387684,'psnr_std':0.0,'clip':0.4057048139827592,'clip_std':0.0},
 'NWPU':{'psnr':26.270,'psnr_std':0.0,'clip':0.3839,'clip_std':0.0},
}
for i,(name,ds) in enumerate(D.items()):
 ds=dict(ds);ds['bicubic']=bicubic[name]
 xs=np.arange(4)*.55+i*2.25
 if i%2==0:left.axvspan(xs[0]-.4,xs[-1]+.4,color='#F1F4F8',zorder=0)
 for x,k in zip(xs,keys):
  v=ds[k]
  edge='#1554A5' if k=='ours' else 'none'
  left.bar(x,v['psnr'],width=.48,color=colors[k],edgecolor=edge,linewidth=.45,zorder=3)
  if k in ('all','ours'):left.errorbar(x,v['psnr'],yerr=v['psnr_std'],fmt='none',color='#394756',capsize=1,lw=.5,zorder=4)
 right.errorbar(xs,[ds[k]['clip'] for k in keys],yerr=[ds[k]['clip_std'] for k in keys],color=green,lw=.8,marker='o',ms=2.3,mfc='white',mew=.6,capsize=1)
left.set_xlim(-.4,6.55);left.set_ylim(0,34);left.set_yticks([0,10,20,30]);left.set_ylabel('PSNR (dB) ↑',labelpad=1.5)
left.set_xticks([.825,3.075,5.325],['UCM','AID','NWPU']);left.tick_params(axis='x',length=0,pad=3,labelsize=6)
right.set_ylim(.34,.76);right.set_yticks([.4,.6]);right.tick_params(axis='y',colors=green,length=2,pad=1,labelsize=5.8);right.set_ylabel('CLIP-IQA ↑',color=green,labelpad=1,fontsize=6);right.spines['right'].set_color(green)
left.set_title('(a) Three-domain quality',fontsize=6.6,loc='left',pad=4)
for frame,c,m in [(a,colors['all'],'o'),(o,colors['ours'],'D')]:
 curve.plot(frame.wall_time_s,frame.psnr,color=c,marker=m,ms=2.8,lw=1,zorder=3)
 curve.plot(frame.wall_time_s.iloc[:2],frame.psnr.iloc[:2],color=c,lw=1.8)
lo=max(a.wall_time_s.min(),o.wall_time_s.min());hi=min(a.wall_time_s.max(),o.wall_time_s.max())
knots=np.sort(np.unique(np.r_[a.wall_time_s,o.wall_time_s,lo,hi]));knots=knots[(knots>=lo)&(knots<=hi)]
f=lambda t:np.interp(t,o.wall_time_s,o.psnr)-np.interp(t,a.wall_time_s,a.psnr)
roots=[l-f(l)*(r-l)/(f(r)-f(l)) for l,r in zip(knots[:-1],knots[1:]) if f(l)*f(r)<0];cross=roots[0]
x=np.sort(np.r_[np.linspace(lo,hi,200),roots]);ya=np.interp(x,a.wall_time_s,a.psnr);yo=np.interp(x,o.wall_time_s,o.psnr)
curve.fill_between(x,ya,yo,where=yo>=ya,color='#D5E6F6',hatch='///',edgecolor='#9BBAD8',lw=.3,zorder=1)
cy=np.interp(cross,o.wall_time_s,o.psnr)
curve.plot(cross,cy,marker='x',ms=4,color='#215D48')
curve.annotate('≈259 s*',xy=(cross,cy),xytext=(150,23.97),fontsize=5.8,color='#215D48',arrowprops={'arrowstyle':'->','color':'#215D48','lw':.6})
curve.annotate('',xy=(cross,23.02),xytext=(hi,23.02),arrowprops={'arrowstyle':'<->','color':'#215D48','lw':.7})
curve.text(425,22.92,'PSNR lead*',ha='center',va='top',fontsize=5.8,color='#215D48')
curve.text(425,22.73,'259–603 s',ha='center',va='top',fontsize=5.8,color='#215D48')
curve.set_xlim(125,660);curve.set_ylim(22.55,24.13);curve.set_xticks([150,350,600]);curve.set_yticks([22.6,23.2,23.8]);curve.set_xlabel('Adaptation time (s)',labelpad=2)
curve.set_ylabel('PSNR (dB) ↑',labelpad=1.5);curve.set_title('(b) AID time–quality',fontsize=6.6,loc='left',pad=4)
for ax in [left,curve]:
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#E0E6ED',lw=.45);ax.set_axisbelow(True);ax.tick_params(length=2,pad=1.5)
right.spines['top'].set_visible(False)
handles=[Patch(color=colors[k],label=n) for k,n in [('bicubic','Bicubic'),('base','Base'),('all','All-LoRA'),('ours','Ours')]]+[Line2D([],[],color=green,marker='o',ms=2.5,mfc='white',lw=.8,label='CLIP-IQA')]
left.legend(handles=handles,loc='upper center',bbox_to_anchor=(.50,1.01),ncol=3,frameon=False,fontsize=5.3,handlelength=.8,columnspacing=.55,handletextpad=.3,labelspacing=.2,borderaxespad=.15)
for ext in ['pdf','png','svg']:fig.savefig(OUT/f'combined_single_column_horizontal.{ext}',dpi=450)
(OUT/'horizontal_figure.tex').write_text(r'''\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{combined_single_column_horizontal.pdf}
\caption{Restoration quality and adaptation efficiency. (a) Bars show PSNR (left axis) and green lines show CLIP-IQA (right axis); within each dataset, bars are ordered Bicubic, Base, All-LoRA, and Ours. Error bars show sample standard deviations over three training seeds for adapted models. (b) AID seed-42 PSNR against cumulative adaptation time. Thick segments highlight the earliest measured 250--500-step intervals. The shaded PSNR advantage and crossing near 259~s use linear interpolation between measured checkpoints, rather than a measured first-passage time. Time excludes calibration and final evaluation.}
\label{fig:main_quality_wallclock}
\end{figure}
''')
