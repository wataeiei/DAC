#!/usr/bin/env python3
"""Paired actual adapter-gradient audit; frozen scores, no model updates."""
import argparse,csv,json,random,sys,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import profile_dit_gradskip_compute as audit
from profile_dit4sr_score_jacobian_correlation import read_scores,metrics

P=argparse.ArgumentParser();P.add_argument('--domain',choices=['aid','ucm','nwpu'],required=True);P.add_argument('--images',type=int,default=30);P.add_argument('--draws',type=int,default=3);P.add_argument('--smoke',action='store_true');P.add_argument('--minimal',action='store_true');P.add_argument('--stage',default='final',choices=['init','mid','final']);a=P.parse_args()
if a.minimal:
    assert a.domain=='aid' and a.stage=='final'
    a.images=30;a.draws=1
if a.domain=='nwpu' and not a.smoke:a.images=max(a.images,45)
root=Path('outputs/noise_gradient_mechanism_20261105');out=root/(a.domain+'_'+a.stage+('_minimal' if a.minimal else ('_smoke' if a.smoke else '')));out.mkdir(parents=True,exist_ok=True)
runs={'aid':'outputs/dit4sr_aid_ablation_singlepass_20261102/train/grad_top8_native_k8/seed42','ucm':'outputs/dit4sr_ucm_final_singlepass_train_20261101/seed42','nwpu':'outputs/dit4sr_nwpu_final_singlepass_train_20261101/seed42'}
scorepaths={'aid':'outputs/dit4sr_aid2520_all_lora_1000_seed42/lora_importance_evolution.csv','ucm':'outputs/cross_target_global_threshold_calibration/ucm_global_threshold/probe/lora_importance_evolution.csv','nwpu':'outputs/nwpu2520_v11_global_threshold_calibration_20261029/probe/lora_importance_evolution.csv'}
run=Path(runs[a.domain]);meta=json.loads((run/'metadata.json').read_text());device=torch.device('cuda')
if a.stage=='mid' and a.domain=='aid':raise RuntimeError('Native-K8 mid checkpoint not available; train trajectory first')
args=argparse.Namespace(model='dit4sr',run_dir=str(run),adapter_path=str(run/('lora_adapter_step_00500.pt' if a.stage=='mid' else 'lora_adapter.pt')),data_dir=meta['data_dir'],batch_size=1,num_workers=0,local_files_only=True)
if a.stage=='init':
    audit.load_optional_adapter=lambda *args,**kwargs:{'missing':[],'unexpected':[],'loaded':0}
torch.manual_seed(4242);torch.cuda.manual_seed_all(4242)
model,controller,loader,loss_fn,candidates,selected,keepalive=audit.load_experiment(args,meta,device)
eligible=[b for b in candidates if b not in set(selected)|{'transformer_blocks.18'}]
assert len(eligible)==15
scores=read_scores(Path(scorepaths[a.domain]),0);noises=[.05,.2,.4,.6,.8,.95]
params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
costpath=Path('outputs/dit4sr_aid2520_threshold_bypass_cost_profile_v1/block_backward_costs.csv')
costs={r['block']:float(r['reported_gflops_saved']) for r in csv.DictReader(costpath.open())}
assert all(b in costs for b in eligible)
dataset=loader._dataset
# Exclude initial calibration loader images; select balanced by class where manifest exists.
paths=dataset.paths;manifest=Path(meta['data_dir']).parent/'train_manifest.csv';labels={}
if manifest.exists():
    for r in csv.DictReader(manifest.open()):labels[r['filename']]=r['class_name']
groups={}
for i,p in enumerate(paths):
    if i<max(5,int(meta.get('profile_batches',5))):continue
    label=labels.get(p.name,p.resolve().parent.name);groups.setdefault(label,[]).append(i)
rng=random.Random(20261105)
for v in groups.values():rng.shuffle(v)
order=[]
while any(groups.values()):
    for k in sorted(groups):
        if groups[k]:order.append(groups[k].pop())
indices=order[:(1 if a.smoke else a.images)];draws=1 if a.smoke else a.draws
budgets=[6] if a.minimal else [4,6,8]
selected_masks={}
for k in budgets:
    for noise in noises:selected_masks[f'cross_B{k}_{noise}']=sorted(eligible,key=lambda b:(scores[b,noise],candidates.index(b)))[:k]
for k in budgets:
    selected_masks[f'static_B{k}']=sorted(eligible,key=lambda b:(sum(scores[b,n]/sum(scores[j,n] for j in eligible) for n in noises),candidates.index(b)))[:k]
    for j in range(5 if a.minimal else 20):selected_masks[f'random_B{k}_{j}']=sorted(random.Random(20261105+k*100+j).sample(eligible,k))
protocol={'minimal':a.minimal,'training_seed':42,'domain':a.domain,'stage':a.stage,'trajectory':'Native-K8' if a.domain=='aid' else 'Ours (supplementary)','run':str(run),'score_source':scorepaths[a.domain],'score_definition':'stored calibration score; not freshly recalibrated','eligible':eligible,'protected':selected+['transformer_blocks.18'],'images':[str(paths[i]) for i in indices],'draws':draws,'seed':20261105,'mask_comparison':'fixed count; NOT FLOPs matched','masks':selected_masks,'checkpoint_sha256':hashlib.sha256(Path(args.adapter_path).read_bytes()).hexdigest() if a.stage!='init' else None}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
completed=set();csvpath=out/'paired_gradients.csv'
if csvpath.exists():
    completed={(int(r['image_index']),int(r['draw']),float(r['noise']),r['mask']) for r in csv.DictReader(csvpath.open())}
f=csvpath.open('a',buffering=1);writer=None;started=time.time()
def step(batch,noise,seed,mask):
    controller.configure(mask);controller.set_mode('single_skip' if mask else 'full');audit.clear_grads(model)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    loss=loss_fn(batch,noise);loss.backward();torch.cuda.synchronize()
    grad=torch.cat([(p.grad.detach().float() if p.grad is not None else torch.zeros_like(p,dtype=torch.float32)).flatten() for _,p in params])
    if not torch.isfinite(grad).all() or not torch.isfinite(loss):raise RuntimeError('Nonfinite gradients/loss')
    stats=controller.stats(0)
    if stats.fallback_blocks or stats.replayable_blocks!=len(mask):raise RuntimeError(f'Mask execution failure: {stats}')
    return float(loss.detach()),grad,stats
for pos,idx in enumerate(indices):
    item=dataset[idx];batch={'image':item['image'].unsqueeze(0),'path':[item['path']]}
    for draw in range(draws):
        for ni,noise in enumerate(noises if not a.smoke else [.05,.6]):
            seed=20261105+idx*100+draw # common random draw across anchors
            masks={f'single_{b}':[b] for b in eligible};masks.update(selected_masks)
            for k in budgets:masks[f'high_B{k}']=sorted(eligible,key=lambda b:(-scores[b,noise],candidates.index(b)))[:k]
            if a.smoke:masks={k:v for k,v in masks.items() if k.startswith('single_') or k=='cross_B6_0.6'}
            if all((idx,draw,noise,name) in completed for name in masks):continue
            base_loss,base_grad,_=step(batch,noise,seed,[])
            for name,mask in masks.items():
                if (idx,draw,noise,name) in completed:continue
                loss,grad,stats=step(batch,noise,seed,mask)
                if abs(loss-base_loss)>1e-6:raise RuntimeError(f'Forward loss mismatch {loss} {base_loss}')
                m={k.replace('input_gradient','adapter_gradient'):v for k,v in metrics(base_grad,grad).items()}
                row={'image_index':idx,'path':str(paths[idx]),'draw':draw,'noise':noise,'mask':name,'blocks':';'.join(mask),'count':len(mask),'estimated_saved_gflops':sum(costs[b] for b in mask),'score':scores[mask[0],noise] if name.startswith('single_') else '', 'full_loss':base_loss,'bypass_loss':loss,'absolute_gradient_error':float(torch.linalg.vector_norm(grad-base_grad)),**m,'fallbacks':stats.fallback_blocks,'reconstruction_diff':stats.max_reconstruction_abs_diff}
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    if csvpath.stat().st_size==0:writer.writeheader()
                writer.writerow(row)
            print(json.dumps({'image':pos+1,'images':len(indices),'draw':draw,'noise':noise,'elapsed_s':time.time()-started}),flush=True)
f.close();(out/'DONE.json').write_text(json.dumps({'elapsed_s':time.time()-started,'completed':True}));print('DONE',out,flush=True)
