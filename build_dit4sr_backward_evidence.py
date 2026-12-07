#!/usr/bin/env python3
"""Build the paper artifact from measured path, activation, and marginal timing data."""
from __future__ import annotations
import csv,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/dit4sr_backward_evidence')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path('paper_results/dit4sr_backward_path_evidence')
METHODS=['All-LoRA','Native-Top8','Ours']
COLORS=['#4C78A8','#72B7B2','#E45756']

def read(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))

def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    path=read('block_backward_path_summary.csv');marginal=read('block_marginal_backward_sigma040.csv');old=read('method_backward_summary.csv')
    clean=[]
    for r in path:
        match=next(x for x in marginal if x['method']==r['method'] and x['block']==r['block'])
        clean.append(dict(method=r['method'],block=r['block'],block_index=int(r['block_index']),has_lora=int(r['has_lora']),
            backward_active_steps_pct=100*float(r['weighted_backward_active_fraction']),
            bypassed_steps_pct=100*float(r['weighted_bypass_fraction']),
            marginal_backward_latency_median_ms_sigma040=float(match['paired_marginal_backward_ms_median']),
            marginal_backward_latency_mean_ms_sigma040=float(match['paired_marginal_backward_ms_mean']),
            marginal_backward_latency_sample_std_ms_sigma040=float(match['paired_marginal_backward_ms_sample_std']),
            saved_tensor_payload_mb=float(r['weighted_saved_tensor_payload_mb'])))
    write('paper_block_metrics.csv',clean)
    base=next(r for r in old if r['method']=='All-LoRA');native=next(r for r in old if r['method']=='Native-Top8')
    summary=[]
    for r in old:
        method=r['method'];blockrows=[x for x in clean if x['method']==method]
        total=float(r['weighted_total_backward_ms']);activation=sum(x['saved_tensor_payload_mb'] for x in blockrows)
        summary.append(dict(method=method,total_backward_ms=total,
            normalized_total_backward_pct=100*total/float(base['weighted_total_backward_ms']),
            total_backward_reduction_vs_all_pct=100*(float(base['weighted_total_backward_ms'])-total)/float(base['weighted_total_backward_ms']),
            total_backward_reduction_vs_native_pct=100*(float(native['weighted_total_backward_ms'])-total)/float(native['weighted_total_backward_ms']),
            backward_active_blocks=sum(x['backward_active_steps_pct'] for x in blockrows)/100,
            total_blocks=24,
            active_block_reduction_pct=100*(24-sum(x['backward_active_steps_pct'] for x in blockrows)/100)/24,
            block_saved_tensor_payload_mb=activation,
            activation_reduction_vs_all_pct=100*(sum(float(x['weighted_saved_tensor_payload_mb']) for x in path if x['method']=='All-LoRA')-activation)/sum(float(x['weighted_saved_tensor_payload_mb']) for x in path if x['method']=='All-LoRA'),
            activation_reduction_vs_native_pct=100*(sum(float(x['weighted_saved_tensor_payload_mb']) for x in path if x['method']=='Native-Top8')-activation)/sum(float(x['weighted_saved_tensor_payload_mb']) for x in path if x['method']=='Native-Top8')))
    write('paper_method_summary.csv',summary)
    draw(clean,summary)
    max_diff=max(float(r['max_forward_loss_abs_diff']) for r in marginal)
    protocol=json.loads((ROOT/'protocol.json').read_text())
    final=dict(measured=True,max_paired_forward_loss_abs_diff=max_diff,
        path_and_activation='six noise anchors weighted by their actual frequency in the 1000-step Ours seed-42 log; five repeats per anchor',
        marginal_latency='sigma=0.4; seven paired repeats; alternating execution order; reported per-block bars are paired medians',
        total_backward='global CUDA events under identical saved-tensor/path instrumentation; use method totals, not sum of marginal block costs',
        critical_caveat='Per-block marginal costs are non-additive. Saved-tensor payload counts autograd saves with multiplicity and is not allocator peak memory.',
        excluded_metrics=dict(
            module_hook_envelope_time='Nested full-backward-hook envelopes overlap and are not used as per-block latency.',
            raw_peak_cuda_allocated='Excluded because allocator/model-lifetime state contaminates the raw cross-method comparison.'),
        source_protocol=protocol)
    (ROOT/'paper_evidence_protocol.json').write_text(json.dumps(final,indent=2))
    make_text(summary,max_diff)

def draw(rows,summary):
    plt.rcParams.update({'font.size':8,'axes.titlesize':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    indices=np.arange(24);width=.25
    fig=plt.figure(figsize=(10.4,6.7))
    gs=fig.add_gridspec(3,1,height_ratios=[.65,1.2,1.15],hspace=.38,left=.08,right=.99,bottom=.15,top=.9)
    ax0=fig.add_subplot(gs[0]);ax1=fig.add_subplot(gs[1],sharex=ax0);ax2=fig.add_subplot(gs[2],sharex=ax0)
    matrix=np.array([[next(r['backward_active_steps_pct'] for r in rows if r['method']==m and r['block_index']==i) for i in range(24)] for m in METHODS])
    im=ax0.imshow(matrix,aspect='auto',vmin=0,vmax=100,cmap='Blues')
    ax0.set_yticks(range(3),METHODS);ax0.set_title('(a) Blocks participating in backward propagation')
    ax0.tick_params(axis='x',labelbottom=False)
    cb=fig.colorbar(im,ax=ax0,fraction=.018,pad=.015);cb.set_label('Active steps (%)')
    top8={r['block_index'] for r in rows if r['method']=='Native-Top8' and r['has_lora']}
    for k,(m,c) in enumerate(zip(METHODS,COLORS)):
        rr=sorted([r for r in rows if r['method']==m],key=lambda x:x['block_index'])
        ax1.bar(indices+(k-1)*width,[r['marginal_backward_latency_median_ms_sigma040'] for r in rr],width,color=c,label=m)
        ax2.bar(indices+(k-1)*width,[r['saved_tensor_payload_mb'] for r in rr],width,color=c)
    for ax in [ax1,ax2]:
        for i in top8:ax.axvspan(i-.47,i+.47,color='#F2CF5B',alpha=.12,zorder=0)
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    ax1.set(title='(b) Marginal backward latency at noise ratio 0.4',ylabel='Paired median (ms)')
    ax2.set(title='(c) Autograd saved-tensor payload',ylabel='Payload (MB / step)',xlabel='Transformer block index')
    ax2.set_xticks(indices,indices)
    fig.legend(*ax1.get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.53,.985))
    s={r['method']:r for r in summary}
    fig.text(.5,.075,f"Total backward: {s['All-LoRA']['total_backward_ms']:.1f} / {s['Native-Top8']['total_backward_ms']:.1f} / {s['Ours']['total_backward_ms']:.1f} ms;  active blocks: 24 / 24 / {s['Ours']['backward_active_blocks']:.1f} (All / Native / Ours).",ha='center',fontsize=8)
    fig.text(.5,.035,'Yellow bands mark the eight LoRA blocks. Marginal block costs are non-additive; saved payload counts autograd saves with multiplicity.',ha='center',fontsize=7.5)
    for ext in ['pdf','png','svg']:fig.savefig(ROOT/f'paper_block_backward_evidence.{ext}',dpi=350,bbox_inches='tight')
    plt.close(fig)

def make_text(summary,max_diff):
    s={r['method']:r for r in summary};o=s['Ours'];n=s['Native-Top8'];a=s['All-LoRA']
    text=f'''DiT4SR-Q逐块反向传播证据（实测）

All-LoRA与Native-Top8均有24/24个Transformer块参与反向传播。Ours按1000步实际噪声频率加权后为{o['backward_active_blocks']:.3f}/24个，减少{100*(24-o['backward_active_blocks'])/24:.2f}%的反向活跃块。
全局backward时间：All-LoRA {a['total_backward_ms']:.3f} ms，Native-Top8 {n['total_backward_ms']:.3f} ms，Ours {o['total_backward_ms']:.3f} ms。Ours相对Native减少{o['total_backward_reduction_vs_native_pct']:.2f}%，相对All-LoRA减少{o['total_backward_reduction_vs_all_pct']:.2f}%。
逐块保存张量payload总和：All-LoRA {a['block_saved_tensor_payload_mb']:.3f} MB，Native-Top8 {n['block_saved_tensor_payload_mb']:.3f} MB，Ours {o['block_saved_tensor_payload_mb']:.3f} MB。Ours相对Native减少{o['activation_reduction_vs_native_pct']:.2f}%，相对All-LoRA减少{o['activation_reduction_vs_all_pct']:.2f}%。
所有配对测量的最大前向loss绝对差为{max_diff:g}。

关键解释：Native-Top8虽然只在8个块中插入LoRA，但梯度仍需穿过24个块；Ours通过对冻结块使用保持前向值不变的直通梯度连接，使约三分之一的块不再执行内部backward并不再保存内部激活。

测量边界：路径和激活覆盖六个噪声锚点，并按seed42的1000步实际出现次数加权；每锚点5次。逐块边际时间在noise ratio 0.4下进行7次交替顺序的配对测量，图中报告中位数。逐块边际成本不可相加。保存张量payload按autograd保存次数重复计数，不等于峰值CUDA内存。全局时间带有相同的profiling hook开销，适合方法间比较。
'''
    (ROOT/'RESULTS_zh.txt').write_text(text)

if __name__=='__main__':main()
