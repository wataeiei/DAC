#!/usr/bin/env python3
"""Paired block-bypass measurements of marginal backward latency at sigma=0.4."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics as stats
import time
from pathlib import Path

import torch

import adaptive_grad_blockskip as adaptive
import profile_dit_gradskip_compute as audit
from profile_dit4sr_block_backward_paths import METHOD_SPECS, write_csv, sample_std


def backward_only_ms(model, controller, loss_fn, batch, ratio, mode, rng, device):
    audit.clear_grads(model)
    controller.set_mode(mode)
    adaptive.restore_rng(rng)
    loss = loss_fn(batch, ratio)
    audit.sync(device)
    if device.type == "cuda":
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record();loss.backward();end.record();torch.cuda.synchronize(device)
        elapsed=start.elapsed_time(end)
    else:
        started=time.perf_counter();loss.backward();elapsed=(time.perf_counter()-started)*1000
    return elapsed,float(loss.detach().cpu())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all_run_dir",default="outputs/dit4sr_aid2520_all_lora_1000_seed42")
    p.add_argument("--ours_run_dir",default="outputs/dit4sr_aid2520_threshold_bypass_1000_seed42")
    p.add_argument("--data_dir",default="data/aid2520/train_hr")
    p.add_argument("--output_dir",default="paper_results/dit4sr_backward_path_evidence")
    p.add_argument("--noise_ratio",type=float,default=.4)
    p.add_argument("--warmup",type=int,default=1)
    p.add_argument("--repeats",type=int,default=7)
    p.add_argument("--seed",type=int,default=4242)
    p.add_argument("--local_files_only",action="store_true")
    p.add_argument("--cpu",action="store_true")
    args=p.parse_args()
    ours_policies=audit.modal_skip_sets(audit.read_csv(Path(args.ours_run_dir)/"train_log.csv"))
    policy=min(ours_policies,key=lambda x:abs(float(x["noise_ratio"])-args.noise_ratio))
    ratio=float(policy["noise_ratio"])
    rows=[]
    for method,(directory_arg,_unused_mode) in METHOD_SPECS.items():
        run_dir=Path(getattr(args,directory_arg));metadata=json.loads((run_dir/"metadata.json").read_text())
        load_args=argparse.Namespace(model="dit4sr",run_dir=str(run_dir),adapter_path=str(run_dir/"lora_adapter.pt"),
            data_dir=args.data_dir,batch_size=1,num_workers=0,local_files_only=args.local_files_only,
            config_path="",ckpt_path="",autoencoder_ckpt="")
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
        device=torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        if device.type!="cuda" and not args.cpu:raise SystemExit("CUDA unavailable")
        model,controller,loader,loss_fn,candidates,selected,keepalive=audit.load_experiment(load_args,metadata,device)
        batch=next(loader);rng=adaptive.snapshot_rng(device)
        base_skips=list(policy["skip_blocks"]) if method=="Ours" else []
        base_mode="single_skip" if method=="Ours" else "full"
        for block_index,block in enumerate(candidates):
            if block in base_skips:
                rows.append(dict(method=method,noise_ratio=ratio,block=block,block_index=block_index,
                    has_lora=int(block in set(selected)),already_bypassed=1,repeats=args.repeats,
                    full_backward_ms_mean=0,full_backward_ms_sample_std=0,
                    ablated_backward_ms_mean=0,ablated_backward_ms_sample_std=0,
                    paired_marginal_backward_ms_mean=0,paired_marginal_backward_ms_median=0,
                    paired_marginal_backward_ms_sample_std=0,max_forward_loss_abs_diff=0))
                continue
            ablated_skips=sorted(set(base_skips)|{block},key=lambda b:candidates.index(b))
            # Warm each graph using exactly the same input/noise state.
            for _ in range(args.warmup):
                controller.configure(base_skips)
                backward_only_ms(model,controller,loss_fn,batch,ratio,base_mode,rng,device)
                controller.configure(ablated_skips)
                backward_only_ms(model,controller,loss_fn,batch,ratio,"single_skip",rng,device)
            full=[];ablated=[];diffs=[];lossdiff=[]
            for repeat in range(args.repeats):
                order=["base","ablated"] if repeat%2==0 else ["ablated","base"]
                pair={}
                for kind in order:
                    if kind=="base":controller.configure(base_skips);mode=base_mode
                    else:controller.configure(ablated_skips);mode="single_skip"
                    pair[kind]=backward_only_ms(model,controller,loss_fn,batch,ratio,mode,rng,device)
                full.append(pair["base"][0]);ablated.append(pair["ablated"][0])
                diffs.append(pair["base"][0]-pair["ablated"][0])
                lossdiff.append(abs(pair["base"][1]-pair["ablated"][1]))
            rows.append(dict(method=method,noise_ratio=ratio,block=block,block_index=block_index,
                has_lora=int(block in set(selected)),already_bypassed=0,repeats=args.repeats,
                full_backward_ms_mean=stats.mean(full),full_backward_ms_sample_std=sample_std(full),
                ablated_backward_ms_mean=stats.mean(ablated),ablated_backward_ms_sample_std=sample_std(ablated),
                paired_marginal_backward_ms_mean=stats.mean(diffs),paired_marginal_backward_ms_median=stats.median(diffs),
                paired_marginal_backward_ms_sample_std=sample_std(diffs),max_forward_loss_abs_diff=max(lossdiff)))
            print(f"{method} block={block_index}: marginal={stats.mean(diffs):.3f} ms",flush=True)
        del batch,loader,loss_fn,controller,model,keepalive,load_args,metadata
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    output=Path(args.output_dir);write_csv(output/"block_marginal_backward_sigma040.csv",rows)
    meta={"definition":"Paired difference in CUDA-event backward-only latency: method graph minus the same graph with one additional exact-forward/no-grad/identity-backward block bypass.",
          "noise_ratio":ratio,"warmup":args.warmup,"repeats":args.repeats,"alternating_order":True,
          "interpretation":"Marginal attribution at sigma=0.4; not additive across blocks and not a whole-training weighted total.",
          "forward_check":"Loss must be exactly unchanged; see max_forward_loss_abs_diff.",
          "ours_base_bypassed_blocks":base_skips}
    (output/"marginal_timing_protocol.json").write_text(json.dumps(meta,indent=2))
    print(output)


if __name__=="__main__":main()
