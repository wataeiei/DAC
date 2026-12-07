from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
SRC=OUT
corr=pd.read_csv(SRC/'score_error_correlations.csv')
d=pd.read_csv(SRC/'image_level_metrics.csv')
def policy(row):
    m=row['mask']
    if m.startswith('cross_B6_'):
        return 'Noise-matched' if np.isclose(float(m.rsplit('_',1)[-1]),row['noise']) else 'Cross-noise'
    if m=='static_B6':return 'Static'
    if m.startswith('random_B6_'):return 'Random'
    if m=='high_B6':return 'High-importance'
    return None
d['policy']=d.apply(policy,axis=1)
# Average alternatives within each image/anchor, then equal-weight anchors.
p=d.dropna(subset=['policy']).groupby(['image_index','noise','policy']).relative_adapter_gradient_error.mean().groupby(['image_index','policy']).mean().unstack()
order=['Noise-matched','Cross-noise','Static','Random','High-importance']
rng=np.random.default_rng(20261106);x=p[order].to_numpy();boots=x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1)
means=x.mean(axis=0);low,high=np.quantile(boots,[.025,.975],axis=0)
# Paired bootstrap of the percentage increase over the noise-matched policy.
relative_boot=(boots/boots[:,[0]]-1)*100
relative=(means/means[0]-1)*100
rel_low,rel_high=np.quantile(relative_boot,[.025,.975],axis=0)
pd.DataFrame({'policy':order,'mean_relative_error':means,'ci_low':low,'ci_high':high,
              'increase_vs_matched_pct':relative,'increase_ci_low':rel_low,
              'increase_ci_high':rel_high,'n_images':len(x)}).to_csv(OUT/'policy_comparison.csv',index=False)

plt.rcParams.update({'font.family':'Nimbus Roman','font.weight':'normal',
 'axes.labelweight':'normal','font.size':6.4,'axes.labelsize':6.5,
 'mathtext.fontset':'custom','mathtext.rm':'Nimbus Roman',
 'mathtext.it':'Nimbus Roman:italic','mathtext.bf':'Nimbus Roman:bold',
 'xtick.labelsize':5.8,'ytick.labelsize':5.8,
 'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.65,'savefig.dpi':300})
fig,(a,b)=plt.subplots(1,2,figsize=(3.5,1.62))
fig.subplots_adjust(left=.105,right=.99,top=.86,bottom=.30,wspace=.14)

blue='#3575B9';gray='#7D8793';light='#DCE7F2'

# Standard sensitivity plot: ordered noise state, estimate, and 95% CI.
noise=corr.noise.to_numpy(); y=corr.spearman_score_vs_error.to_numpy()
yerr=np.vstack([y-corr.ci_low.to_numpy(),corr.ci_high.to_numpy()-y])
a.axhline(0,color='#9AA3AC',lw=.7,ls='--',zorder=0)
a.errorbar(noise,y,yerr=yerr,color=blue,marker='o',ms=3.0,lw=1.05,
           elinewidth=.75,capsize=1.8,zorder=3)
ci_high=corr.ci_high.to_numpy()
sig=(corr.ci_low.to_numpy()>0)|(ci_high<0)
for xx,upper,is_sig in zip(noise,ci_high,sig):
    if is_sig:
        a.text(xx,upper+.09,'*',ha='center',va='center',
               fontsize=7.0,fontweight='normal',color=blue)
a.set_title('(a) Noise-dependent score–error',loc='left',fontsize=6.8,pad=2)
a.set_ylabel(r'Spearman $\rho$')
a.set_xticks(noise,[f'{v:g}' for v in noise])
a.set_xlabel(r'Noise anchor $\sigma$',labelpad=1)
a.set_ylim(-.36,.80)
a.set_yticks([-.25,0,.25,.50])
a.grid(axis='y',color='#E3E7EC',lw=.55)

# Policy-level consequence, expressed relative to the matched schedule.
labels=['Noise\nmatched','Cross\nnoise','Static','Random','High\nimportance']
xx=np.arange(len(order))
bars=b.bar(xx,relative,color=[blue]+[gray]*4,width=.66,edgecolor='none',zorder=2)
b.errorbar(xx[1:],relative[1:],
           yerr=np.vstack([relative[1:]-rel_low[1:],rel_high[1:]-relative[1:]]),
           fmt='none',ecolor='#3F4851',elinewidth=.8,capsize=2,zorder=3)
for i,(bar,val) in enumerate(zip(bars,relative)):
    label='0' if i==0 else f'+{val:.1f}%'
    label_y=.30 if i==0 else rel_high[i]+.25
    b.text(bar.get_x()+bar.get_width()/2,label_y,label,ha='center',va='bottom',
           fontsize=5.8,fontweight='normal',color=blue if i==0 else '#3F4851')
b.set_title('(b) Policy-level gradient error',loc='left',fontsize=6.8,pad=2)
b.set_ylabel('Error increase (%)')
b.set_xticks(xx,labels)
b.set_ylim(0,9.7)
b.set_yticks([0,3,6,9])
b.grid(axis='y',color='#E3E7EC',lw=.55)

for ax in [a,b]:
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=2.2,width=.6,pad=1.2)
    ax.set_axisbelow(True)
fig.savefig(OUT/'noise_gradient_mechanism.pdf')
fig.savefig(OUT/'noise_gradient_mechanism.png',dpi=300)
fig.savefig(OUT/'noise_gradient_mechanism.svg')
plt.close(fig)
(OUT/'figure.tex').write_text(r'''\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{noise_gradient_mechanism.pdf}
\caption{Gradient diagnostics on AID using a seed-42 Grad-Top8 checkpoint and 30 training images. (a) Spearman correlation between stored importance and single-block bypass error; error bars are 95\% bootstrap intervals and asterisks mark intervals excluding zero. (b) Paired increase in LoRA-gradient error relative to the noise-matched six-block policy; error bars are 95\% image-bootstrap intervals. Masks have equal counts, not necessarily equal computation costs.}
\label{fig:noise_gradient_mechanism}
\end{figure}
''')
print(pd.read_csv(OUT/'policy_comparison.csv').to_string(index=False))
