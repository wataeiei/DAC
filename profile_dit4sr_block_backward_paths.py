#!/usr/bin/env python3
"""Measure block-level backward paths for All-LoRA, Native-Top8, and Ours.

Saved-tensor payload is counted with multiplicity (the bytes of every tensor
saved by autograd), so it is an activation-retention proxy rather than peak
allocated CUDA memory. CUDA events delimit each logical block's backward work.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import statistics as stats
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch

import adaptive_grad_blockskip as adaptive
import profile_dit_gradskip_compute as audit


METHOD_SPECS = {
    "All-LoRA": ("all_run_dir", "full"),
    "Native-Top8": ("ours_run_dir", "full"),
    "Ours": ("ours_run_dir", "single_skip"),
}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_std(values: list[float]) -> float:
    return stats.stdev(values) if len(values) > 1 else 0.0


class BlockInstrumentation:
    def __init__(self, controller, device: torch.device):
        self.controller = controller
        self.device = device
        self.handles = []
        self.forward_stack: list[str] = []
        self.saved_bytes = defaultdict(int)
        self.saved_tensors = defaultdict(int)
        self.backward_events: dict[str, list[tuple]] = defaultdict(list)
        self.pending_events: dict[str, list] = defaultdict(list)
        self.backward_cpu_start: dict[str, list[float]] = defaultdict(list)
        self.backward_cpu_ms: dict[str, list[float]] = defaultdict(list)

    def reset(self):
        self.forward_stack.clear()
        self.saved_bytes.clear()
        self.saved_tensors.clear()
        self.backward_events.clear()
        self.pending_events.clear()
        self.backward_cpu_start.clear()
        self.backward_cpu_ms.clear()

    def install(self):
        for name, wrapper in self.controller.wrappers.items():
            block = wrapper.block

            def forward_pre(_module, _inputs, block_name=name):
                self.forward_stack.append(block_name)

            def forward_post(_module, _inputs, output, block_name=name):
                if not self.forward_stack or self.forward_stack[-1] != block_name:
                    raise RuntimeError(f"Forward stack mismatch at {block_name}")
                self.forward_stack.pop()
                return output

            def backward_pre(_module, _grad_output, block_name=name):
                if self.device.type == "cuda":
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    self.pending_events[block_name].append(event)
                else:
                    self.backward_cpu_start[block_name].append(time.perf_counter())

            def backward_post(_module, _grad_input, _grad_output, block_name=name):
                if self.device.type == "cuda":
                    if not self.pending_events[block_name]:
                        raise RuntimeError(f"Missing backward start event for {block_name}")
                    start = self.pending_events[block_name].pop()
                    end = torch.cuda.Event(enable_timing=True)
                    end.record()
                    self.backward_events[block_name].append((start, end))
                else:
                    if not self.backward_cpu_start[block_name]:
                        raise RuntimeError(f"Missing backward CPU start for {block_name}")
                    started = self.backward_cpu_start[block_name].pop()
                    self.backward_cpu_ms[block_name].append(
                        (time.perf_counter() - started) * 1000.0
                    )

            self.handles.extend([
                block.register_forward_pre_hook(forward_pre),
                block.register_forward_hook(forward_post),
                block.register_full_backward_pre_hook(backward_pre),
                block.register_full_backward_hook(backward_post),
            ])

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def pack(self, tensor: torch.Tensor):
        key = self.forward_stack[-1] if self.forward_stack else "__outside_blocks__"
        self.saved_bytes[key] += tensor.numel() * tensor.element_size()
        self.saved_tensors[key] += 1
        return tensor

    @staticmethod
    def unpack(tensor: torch.Tensor):
        return tensor

    def block_backward_ms(self, candidates: list[str]) -> dict[str, float]:
        if self.device.type == "cuda":
            return {
                name: sum(start.elapsed_time(end) for start, end in self.backward_events[name])
                for name in candidates
            }
        return {name: sum(self.backward_cpu_ms[name]) for name in candidates}


def global_timer_start(device: torch.device):
    if device.type == "cuda":
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event
    return time.perf_counter()


def global_timer_end(device: torch.device, started) -> float:
    if device.type == "cuda":
        ended = torch.cuda.Event(enable_timing=True)
        ended.record()
        torch.cuda.synchronize(device)
        return started.elapsed_time(ended)
    return (time.perf_counter() - started) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all_run_dir", default="outputs/dit4sr_aid2520_all_lora_1000_seed42")
    parser.add_argument("--ours_run_dir", default="outputs/dit4sr_aid2520_threshold_bypass_1000_seed42")
    parser.add_argument("--data_dir", default="data/aid2520/train_hr")
    parser.add_argument("--output_dir", default="paper_results/dit4sr_backward_path_evidence")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 2:
        raise SystemExit("Require --warmup >= 0 and --repeats >= 2")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    ours_dir = Path(args.ours_run_dir)
    policies = audit.modal_skip_sets(audit.read_csv(ours_dir / "train_log.csv"))
    if not policies or sum(int(row["weight"]) for row in policies) != 1000:
        raise SystemExit("Expected a complete 1000-step Ours policy log")

    raw_rows: list[dict] = []
    method_metadata = {}
    for method, (directory_arg, mode) in METHOD_SPECS.items():
        run_dir = Path(getattr(args, directory_arg))
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        load_args = argparse.Namespace(
            model="dit4sr", run_dir=str(run_dir), adapter_path=str(run_dir / "lora_adapter.pt"),
            data_dir=args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers,
            local_files_only=args.local_files_only, config_path="", ckpt_path="",
            autoencoder_ckpt="",
        )
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        if device.type != "cuda" and not args.cpu:
            raise SystemExit("CUDA is unavailable; pass --cpu only for a functional smoke test")
        model, controller, loader, loss_fn, candidates, selected, keepalive = audit.load_experiment(
            load_args, metadata, device
        )
        batch = next(loader)
        instrument = BlockInstrumentation(controller, device)
        instrument.install()
        method_metadata[method] = {
            "run_dir": str(run_dir), "mode": mode, "selected_lora_blocks": list(selected),
            "candidate_blocks": list(candidates), "adapter_path": str(run_dir / "lora_adapter.pt"),
        }
        try:
            for policy in policies:
                ratio = float(policy["noise_ratio"])
                skipped = list(policy["skip_blocks"]) if method == "Ours" else []
                unknown = sorted(set(skipped) - set(candidates))
                collisions = sorted(set(skipped) & set(selected))
                if unknown or collisions:
                    raise RuntimeError(f"Invalid Ours policy: unknown={unknown}, LoRA collisions={collisions}")
                controller.configure(skipped)
                rng = adaptive.snapshot_rng(device)
                for _ in range(args.warmup):
                    audit.run_step(model, controller, loss_fn, batch, ratio, mode, rng, device)
                for repeat in range(args.repeats):
                    audit.clear_grads(model)
                    controller.set_mode(mode)
                    adaptive.restore_rng(rng)
                    instrument.reset()
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    with torch.autograd.graph.saved_tensors_hooks(instrument.pack, instrument.unpack):
                        loss = loss_fn(batch, ratio)
                    audit.sync(device)
                    backward_started = global_timer_start(device)
                    loss.backward()
                    total_backward_ms = global_timer_end(device, backward_started)
                    per_block_ms = instrument.block_backward_ms(candidates)
                    peak_mb = (torch.cuda.max_memory_allocated(device) / 1024**2
                               if device.type == "cuda" else 0.0)
                    total_saved = sum(instrument.saved_bytes.values())
                    for index, block in enumerate(candidates):
                        block_ms = per_block_ms[block]
                        raw_rows.append({
                            "method": method, "noise_ratio": ratio,
                            "training_steps_at_ratio": int(policy["weight"]), "repeat": repeat,
                            "block": block, "block_index": index,
                            "has_lora": int(block in set(selected)),
                            "policy_bypassed": int(block in set(skipped)),
                            "backward_active": int(block_ms > 0),
                            "block_backward_ms": block_ms,
                            "block_share_of_total_backward_pct": 100 * block_ms / total_backward_ms,
                            "saved_tensor_payload_mb": instrument.saved_bytes[block] / 1024**2,
                            "saved_tensor_count": instrument.saved_tensors[block],
                            "total_backward_ms": total_backward_ms,
                            "total_saved_tensor_payload_mb": total_saved / 1024**2,
                            "outside_block_saved_tensor_payload_mb": instrument.saved_bytes["__outside_blocks__"] / 1024**2,
                            "peak_cuda_allocated_mb": peak_mb,
                            "loss": float(loss.detach().cpu()),
                        })
                    if instrument.forward_stack:
                        raise RuntimeError(f"Non-empty forward stack: {instrument.forward_stack}")
                print(f"{method} sigma={ratio:.2f}: active={sum(raw_rows[-len(candidates)+i]['backward_active'] for i in range(len(candidates))) if False else sum(per_block_ms[b] > 0 for b in candidates)}/{len(candidates)}", flush=True)
        finally:
            instrument.close()
            del instrument, model, controller, loader, loss_fn, batch, keepalive
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    write_csv(output / "per_repeat_per_block.csv", raw_rows)
    aggregate(raw_rows, policies, method_metadata, output, args)


def aggregate(raw_rows, policies, method_metadata, output: Path, args) -> None:
    blocks = sorted({(int(r["block_index"]), r["block"]) for r in raw_rows})
    total_weight = sum(int(p["weight"]) for p in policies)
    rows=[]
    for method in METHOD_SPECS:
        for index, block in blocks:
            selected=[r for r in raw_rows if r["method"]==method and r["block"]==block]
            per_ratio=[]
            for ratio in sorted({float(r["noise_ratio"]) for r in selected}):
                group=[r for r in selected if math.isclose(float(r["noise_ratio"]),ratio)]
                per_ratio.append({
                    "weight": int(group[0]["training_steps_at_ratio"]),
                    "time": stats.mean(float(r["block_backward_ms"]) for r in group),
                    "time_std": sample_std([float(r["block_backward_ms"]) for r in group]),
                    "activation": stats.mean(float(r["saved_tensor_payload_mb"]) for r in group),
                    "activation_std": sample_std([float(r["saved_tensor_payload_mb"]) for r in group]),
                    "active": stats.mean(int(r["backward_active"]) for r in group),
                    "bypassed": int(group[0]["policy_bypassed"]),
                    "share": stats.mean(float(r["block_share_of_total_backward_pct"]) for r in group),
                })
            weighted=lambda key: sum(x[key]*x["weight"] for x in per_ratio)/total_weight
            rows.append({
                "method":method,"block":block,"block_index":index,
                "has_lora":selected[0]["has_lora"],
                "weighted_backward_active_fraction":weighted("active"),
                "weighted_bypass_fraction":weighted("bypassed"),
                "weighted_block_backward_ms":weighted("time"),
                "weighted_block_backward_time_sample_std_ms":weighted("time_std"),
                "weighted_saved_tensor_payload_mb":weighted("activation"),
                "weighted_saved_tensor_payload_sample_std_mb":weighted("activation_std"),
                "weighted_share_of_total_backward_pct":weighted("share"),
            })
    write_csv(output/"block_backward_path_summary.csv",rows)
    summary=[]
    for method in METHOD_SPECS:
        selected=[r for r in raw_rows if r["method"]==method]
        ratio_summaries=[]
        for ratio in sorted({float(r["noise_ratio"]) for r in selected}):
            first_block=min(int(r["block_index"]) for r in selected)
            group=[r for r in selected if math.isclose(float(r["noise_ratio"]),ratio) and int(r["block_index"])==first_block]
            all_blocks=[r for r in selected if math.isclose(float(r["noise_ratio"]),ratio)]
            repeats=sorted({int(r["repeat"]) for r in group})
            active=[];block_sums=[]
            for rep in repeats:
                rr=[r for r in all_blocks if int(r["repeat"])==rep]
                active.append(sum(int(r["backward_active"]) for r in rr))
                block_sums.append(sum(float(r["block_backward_ms"]) for r in rr))
            ratio_summaries.append({
                "weight":int(group[0]["training_steps_at_ratio"]),
                "total_backward":stats.mean(float(r["total_backward_ms"]) for r in group),
                "total_backward_std":sample_std([float(r["total_backward_ms"]) for r in group]),
                "active_blocks":stats.mean(active),"block_time_sum":stats.mean(block_sums),
                "total_saved":stats.mean(float(r["total_saved_tensor_payload_mb"]) for r in group),
                "outside_saved":stats.mean(float(r["outside_block_saved_tensor_payload_mb"]) for r in group),
                "peak":stats.mean(float(r["peak_cuda_allocated_mb"]) for r in group),
            })
        weighted=lambda key:sum(x[key]*x["weight"] for x in ratio_summaries)/total_weight
        summary.append({
            "method":method,"weighted_total_backward_ms":weighted("total_backward"),
            "weighted_total_backward_sample_std_ms":weighted("total_backward_std"),
            "weighted_active_backward_blocks":weighted("active_blocks"),
            "total_blocks":len(blocks),"weighted_block_backward_time_sum_ms":weighted("block_time_sum"),
            "logical_blocks_share_of_total_backward_pct":100*weighted("block_time_sum")/weighted("total_backward"),
            "weighted_total_saved_tensor_payload_mb":weighted("total_saved"),
            "weighted_outside_block_saved_tensor_payload_mb":weighted("outside_saved"),
            "weighted_peak_cuda_allocated_mb":weighted("peak"),
        })
    write_csv(output/"method_backward_summary.csv",summary)
    protocol={
        "status":"measured" if torch.cuda.is_available() and not args.cpu else "CPU smoke test",
        "methods":method_metadata,"noise_policy":policies,"weight_total_steps":total_weight,
        "warmup":args.warmup,"repeats":args.repeats,"batch_size":args.batch_size,"seed":args.seed,
        "activation_definition":"Payload bytes of every tensor saved by autograd, counted with multiplicity and attributed while inside each logical block forward; not peak memory.",
        "timing_definition":"CUDA-event elapsed time between each logical block's full-backward pre/post hooks; global backward separately delimited by CUDA events.",
        "limitations":["Profiling hooks add overhead; compare methods under the same instrumentation.","One fixed training batch; six noise anchors weighted by their observed 1000-step frequency.","Native-Top8 uses the Ours sparse adapter graph with bypass disabled; weights do not define graph-path cost.","Saved-tensor payload can exceed allocator memory because repeated saved references are counted."],
    }
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    draw(rows,summary,method_metadata,output)


def draw(rows,summary,method_metadata,output):
    os.environ.setdefault("MPLCONFIGDIR","/tmp/dit4sr_backward_paths")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    methods=list(METHOD_SPECS);colors=["#4C78A8","#72B7B2","#E45756"]
    indices=sorted({int(r["block_index"]) for r in rows});x=np.arange(len(indices));width=.26
    fig,axes=plt.subplots(3,1,figsize=(10.5,6.8),sharex=True,gridspec_kw={"height_ratios":[1.25,1.15,.8]})
    fig.subplots_adjust(left=.085,right=.99,bottom=.13,top=.89,hspace=.15)
    for offset,(method,color) in enumerate(zip(methods,colors)):
        rr=sorted([r for r in rows if r["method"]==method],key=lambda r:int(r["block_index"]))
        axes[0].bar(x+(offset-1)*width,[float(r["weighted_block_backward_ms"]) for r in rr],width,color=color,label=method)
        axes[1].bar(x+(offset-1)*width,[float(r["weighted_saved_tensor_payload_mb"]) for r in rr],width,color=color)
        axes[2].plot(x,[100*float(r["weighted_backward_active_fraction"]) for r in rr],marker=["s","^","o"][offset],ms=3.5,lw=1.3,color=color,label=method)
    top8={int(r["block_index"]) for r in rows if r["method"]=="Native-Top8" and int(r["has_lora"])}
    for ax in axes:
        for index in top8:ax.axvspan(index-.47,index+.47,color="#F2CF5B",alpha=.11,zorder=0)
        ax.grid(axis="y",alpha=.16);ax.spines[["top","right"]].set_visible(False);ax.set_axisbelow(True)
    axes[0].set_ylabel("Backward time\n(ms / step)")
    axes[1].set_ylabel("Saved-tensor payload\n(MB / step)")
    axes[2].set_ylabel("Backward-active\nsteps (%)");axes[2].set_ylim(-5,105)
    axes[2].set_xlabel("Transformer block index");axes[2].set_xticks(x,indices)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
    fig.suptitle("DiT4SR block-level backward-path evidence",fontsize=13)
    fig.text(.5,.055,"Six noise anchors weighted by their observed 1,000-step frequencies; yellow bands mark Native-Top8 LoRA blocks.",ha="center",fontsize=8)
    fig.text(.5,.022,"Saved-tensor payload counts autograd saves with multiplicity (not peak memory). CUDA-event timings include identical hook instrumentation.",ha="center",fontsize=7.5)
    for ext in ["pdf","png","svg"]:fig.savefig(output/f"block_backward_paths.{ext}",dpi=350,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
