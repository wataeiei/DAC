#!/usr/bin/env python3
"""Profile matched global backward cost for every core ablation configuration."""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
from pathlib import Path

import torch

import adaptive_grad_blockskip as adaptive
import profile_dit_gradskip_compute as audit
from profile_dit4sr_block_backward_paths import BlockInstrumentation, global_timer_end, global_timer_start, write_csv


RUNS = {
    "All-LoRA": "outputs/dac_unified_ablation/full1000/all_lora_seed42",
    "Uniform-Top8": "outputs/dac_unified_ablation/full1000/uniform_top8_seed42",
    "Grad-Top8": "outputs/dac_unified_ablation/full1000/grad_top8_seed42",
    "Controller-B0": "outputs/dac_unified_ablation/full1000/controller_b0_seed42",
    "Static-B8": "outputs/dac_unified_ablation/full1000/static_b8_seed42",
    "Dynamic-B8": "outputs/dac_unified_ablation/full1000/dynamic_b8_seed42",
    "Global-Tau": "outputs/dac_unified_ablation/full1000/global_tau_seed42",
    "Ours": "outputs/dac_unified_ablation/full1000/ours_seed42",
}


def sample_std(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def policies(run: Path):
    rows = audit.read_csv(run / "train_log.csv")
    result = audit.modal_skip_sets(rows)
    return result or [{"noise_ratio": 0.4, "weight": len(rows), "skip_blocks": []}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="data/ucmerced/train_hr")
    parser.add_argument("--output_dir", type=Path, default=Path("paper_results/dac_unified_backward_cost"))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--run_tag", default="full1000")
    args = parser.parse_args()
    runs = {
        method: directory.replace("full1000", args.run_tag)
        for method, directory in RUNS.items()
    }
    rows = []
    for method, directory in runs.items():
        run = Path(directory)
        metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        load_args = argparse.Namespace(
            model="dit4sr", run_dir=str(run), adapter_path=str(run / "lora_adapter.pt"),
            data_dir=args.data_dir, batch_size=1, num_workers=0,
            local_files_only=args.local_files_only, config_path="", ckpt_path="", autoencoder_ckpt="",
        )
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        device = torch.device("cuda")
        model, controller, loader, loss_fn, candidates, selected, keepalive = audit.load_experiment(load_args, metadata, device)
        batch = next(loader)
        instrument = BlockInstrumentation(controller, device)
        instrument.install()
        method_policies = policies(run)
        total_weight = sum(int(policy["weight"]) for policy in method_policies)
        try:
            for policy in method_policies:
                ratio = float(policy["noise_ratio"])
                skipped = list(policy["skip_blocks"])
                mode = "single_skip" if skipped else "full"
                controller.configure(skipped)
                rng = adaptive.snapshot_rng(device)
                for _ in range(args.warmup):
                    audit.run_step(model, controller, loss_fn, batch, ratio, mode, rng, device)
                for repeat in range(args.repeats):
                    audit.clear_grads(model)
                    controller.set_mode(mode)
                    adaptive.restore_rng(rng)
                    instrument.reset()
                    torch.cuda.reset_peak_memory_stats(device)
                    with torch.autograd.graph.saved_tensors_hooks(instrument.pack, instrument.unpack):
                        loss = loss_fn(batch, ratio)
                    audit.sync(device)
                    started = global_timer_start(device)
                    loss.backward()
                    elapsed = global_timer_end(device, started)
                    per_block = instrument.block_backward_ms(candidates)
                    rows.append({
                        "method": method,
                        "noise_ratio": ratio,
                        "training_steps_at_ratio": int(policy["weight"]),
                        "repeat": repeat,
                        "total_blocks": len(candidates),
                        "bypassed_blocks": len(skipped),
                        "active_backward_blocks": sum(value > 0 for value in per_block.values()),
                        "global_backward_ms": elapsed,
                        "saved_tensor_payload_mib": sum(instrument.saved_bytes.values()) / 2**20,
                        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                        "loss": float(loss.detach().cpu()),
                        "max_forward_abs_diff": max((wrapper.single_pass_max_abs_diff for wrapper in controller.wrappers.values()), default=0.0),
                        "fallback_blocks": controller.stats(0.0).fallback_blocks,
                    })
                print(f"{method} sigma={ratio:g} skip={len(skipped)}", flush=True)
        finally:
            instrument.close()
        del model, controller, loader, loss_fn, batch, keepalive, instrument
        gc.collect(); torch.cuda.empty_cache()
    write_csv(args.output_dir / "per_repeat.csv", rows)
    summary = []
    for method in runs:
        values = [row for row in rows if row["method"] == method]
        total_weight = sum({float(row["noise_ratio"]): int(row["training_steps_at_ratio"]) for row in values}.values())
        ratio_rows = []
        for ratio in sorted({float(row["noise_ratio"]) for row in values}):
            group = [row for row in values if math.isclose(float(row["noise_ratio"]), ratio)]
            ratio_rows.append({
                "weight": int(group[0]["training_steps_at_ratio"]),
                **{key: statistics.mean(float(row[key]) for row in group) for key in (
                    "bypassed_blocks", "active_backward_blocks", "global_backward_ms",
                    "saved_tensor_payload_mib", "peak_cuda_allocated_mib",
                )},
                "backward_std": sample_std([float(row["global_backward_ms"]) for row in group]),
            })
        weighted = lambda key: sum(row[key] * row["weight"] for row in ratio_rows) / total_weight
        summary.append({
            "method": method,
            "weighted_bypassed_blocks": weighted("bypassed_blocks"),
            "weighted_active_backward_blocks": weighted("active_backward_blocks"),
            "weighted_global_backward_ms": weighted("global_backward_ms"),
            "weighted_global_backward_sample_std_ms": weighted("backward_std"),
            "weighted_saved_tensor_payload_mib": weighted("saved_tensor_payload_mib"),
            "weighted_peak_cuda_allocated_mib": weighted("peak_cuda_allocated_mib"),
            "max_forward_abs_diff": max(float(row["max_forward_abs_diff"]) for row in values),
            "fallback_blocks_total": sum(int(row["fallback_blocks"]) for row in values),
        })
    write_csv(args.output_dir / "mean_cost.csv", summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "protocol.json").write_text(json.dumps({
        "runs": runs, "warmup": args.warmup, "repeats": args.repeats,
        "batch": "one fixed UCM training batch",
        "noise_weighting": "actual per-run noise-anchor frequency from the selected run tag",
        "saved_tensor_note": "payload counts autograd-saved tensors with multiplicity; it is not peak allocator memory",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
