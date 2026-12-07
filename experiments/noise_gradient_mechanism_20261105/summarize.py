import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);p.add_argument('--minimal',action='store_true');a=p.parse_args()
out=Path('outputs/noise_gradient_mechanism_20261105')/(a.domain+'_final'+('_minimal' if a.minimal else ''))
d=pd.read_csv(out/'paired_gradients.csv');metrics=['relative_adapter_gradient_error','adapter_gradient_cosine','absolute_gradient_error','estimated_saved_gflops']
# First average repeated random draws within image. Images, not draws, are units.
image=d.groupby(['image_index','noise','mask'],as_index=False)[metrics].mean()
image.to_csv(out/'image_level_metrics.csv',index=False)
image.groupby(['noise','mask'])[metrics].agg(['mean','std','count']).to_csv(out/'mask_summary.csv')
s=d[d['mask'].str.startswith('single_')].groupby(['noise','mask','image_index'],as_index=False)[['score']+metrics].mean()
rows=[]
for noise,g in s.groupby('noise'):
    averaged=g.groupby('mask')[['score']+metrics].mean()
    coef=spearmanr(averaged['score'],averaged['relative_adapter_gradient_error']).correlation
    rng=np.random.default_rng(20261105);ids=g.image_index.unique();boots=[]
    for _ in range(2000):
        chosen=rng.choice(ids,len(ids),replace=True)
        weights=pd.Series(chosen).value_counts()
        v=g.copy();v['w']=v.image_index.map(weights).fillna(0)
        v['weighted_error']=v.relative_adapter_gradient_error*v.w
        e=v.groupby('mask').weighted_error.sum()/len(ids)
        boots.append(spearmanr(averaged['score'],e.reindex(averaged.index)).correlation)
    rows.append({'noise':noise,'spearman_score_vs_error':coef,'ci_low':np.nanpercentile(boots,2.5),'ci_high':np.nanpercentile(boots,97.5),'image_count':len(ids)})
pd.DataFrame(rows).to_csv(out/'score_error_correlations.csv',index=False)
print('Summarized',out)
