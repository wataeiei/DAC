from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
OUT=Path(__file__).resolve().parent;d=pd.read_csv(OUT/'phase_breakdown_summary.csv').set_index('method')
plt.rcParams.update({'font.family':'Nimbus Roman','font.size':7.4,
 'font.weight':'normal','axes.labelweight':'normal','axes.labelsize':7.5,
 'xtick.labelsize':6.8,'ytick.labelsize':6.8,
 'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.6})
fig=plt.figure(figsize=(3.5,1.60));a=fig.add_axes([.12,.31,.45,.52]);b=fig.add_axes([.72,.31,.265,.52])
methods=['All-LoRA','Native-K8','Controller-B0','Ours'];x=np.arange(4)
f=d.loc[methods,'forward_cuda_ms'].to_numpy();back=d.loc[methods,'backward_cuda_ms'].to_numpy();wall=d.loc[methods,'synchronized_step_wall_ms'].to_numpy();other=wall-f-back
colors=['#4D79A7','#E55756','#C8CFD7']
for vals,bottom,col in [(f,np.zeros(4),colors[0]),(back,f,colors[1]),(other,f+back,colors[2])]:a.bar(x,vals,bottom=bottom,width=.68,color=col,zorder=3)
for i in range(4):
 a.text(i,wall[i]+19,f'{wall[i]:.1f}',ha='center',fontsize=6.2)
 a.text(i,f[i]/2,f'{f[i]:.0f}',ha='center',va='center',color='white',fontsize=6.1)
 a.text(i,f[i]+back[i]/2,f'{back[i]:.0f}',ha='center',va='center',color='white',fontsize=6.1)
a.set_ylim(0,1030);a.set_xticks(x,['All-\nLoRA','Native-\nK8','Controller-\nB0','Ours'],rotation=0,ha='center',fontsize=6.2);a.set_yticks([0,400,800]);a.set_ylabel('Step time (ms)',labelpad=2)
# Diagnostic operator calls, one anchor only. Keep distinct from weighted timing.
base=np.array([510,47,1028]);ours=np.array([338,31,856]);ratios=ours/base*100;y=np.arange(3);h=.29
b.barh(y-h/2,100,height=h,color='#A5AFBD',zorder=2);b.barh(y+h/2,ratios,height=h,color='#3478C9',zorder=3)
for i,r in enumerate(ratios):b.text(r-3,i+h/2,f'−{100-r:.1f}%',ha='right',va='center',fontsize=6.1,color='white',fontweight='normal')
b.set_ylim(2.5,-.6);b.set_xlim(0,104);b.set_yticks(y,['Addmm\nbwd.','GELU\nbwd.','mm'],fontsize=6.3);b.tick_params(axis='y',length=0,pad=2);b.set_xticks([0,50,100]);b.set_xlabel('Calls (% of\nController-B0)',labelpad=2)
for ax in [a,b]:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y' if ax is a else 'x',color='#E3E8EE',lw=.45);ax.set_axisbelow(True);ax.tick_params(length=2,pad=1.5)
fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,['Forward','Backward','Other'])],loc='upper left',bbox_to_anchor=(.105,1.025),ncol=3,frameon=False,fontsize=6.5,handlelength=.9,columnspacing=.65)
b.legend(handles=[Patch(color='#A5AFBD',label='Controller-B0'),Patch(color='#3478C9',label='Ours')],loc='lower left',bbox_to_anchor=(-.04,1.015),ncol=1,frameon=False,fontsize=6.3,handlelength=.7,columnspacing=.6,borderaxespad=0)
fig.text(.345,.018,'(a)',ha='center',fontsize=7.4)
fig.text(.8525,.018,'(b)',ha='center',fontsize=7.4)
for ext in ['pdf','png','svg']:fig.savefig(OUT/f'aid_device_benefit_compact.{ext}',dpi=450)
(OUT/'figure.tex').write_text(r'''\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{aid_device_benefit_compact.pdf}
\caption{On-device mechanism measurements on AID. (a) Synchronized per-step wall time, with forward/loss and backward measured by CUDA events. Other is the residual wall time after subtracting these two stages; it includes clipping, optimizer updates, and remaining execution overhead. Results combine forward- and reverse-order runs with 20 repeats per noise anchor, weighted by the recorded training-anchor frequencies. Native-K8 reduces step time by 23.07\% relative to All-LoRA; Controller-B0 adds 1.99~ms. Ours reduces backward time by 22.93\% relative to Controller-B0, and overall step time by 30.98\% relative to All-LoRA. (b) PyTorch operator-call counts relative to Controller-B0 at $\sigma=0.05$ with eight bypassed blocks: AddmmBackward0, 510 to 338; GELU backward, 47 to 31; aten::mm, 1028 to 856. These are operator events, not GPU-kernel counts. Ours has zero recorded fallback and zero numerical forward difference; peak allocated CUDA memory decreases from 7327.9 to 6776.6~MiB.}
\label{fig:aid_device_benefit}
\end{figure}
''')
