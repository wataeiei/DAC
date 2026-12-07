#!/usr/bin/env python3
"""AID short-window phase timing and operator traces for the core four methods.

The four configurations isolate adapter sparsity, controller overhead, and
backward bypass on the final DiT4SR-Q single-pass implementation:

  All-LoRA -> Native-K8 -> Controller-B0 -> Ours.

Timing uses one fixed AID training batch at every noise anchor and weights the
anchor-level results by their frequency in the final 1,000-step Ours run.  The
PyTorch operator traces are separate diagnostic runs and are never used as
wall-clock measurements.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import statistics
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

import adaptive_grad_blockskip as adaptive
import profile_dit_gradskip_compute as audit


METHODS = {
    "All-LoRA": {
        "run_dir": "outputs/aid_adapt_to_ready_continuous_singlepass_20261102/seed42/all_lora/train",
        "controller": False,
        "bypass": False,
    },
    "Native-K8": {
        "run_dir": "outputs/dit4sr_aid_ablation_singlepass_20261102/train/grad_top8_native_k8/seed42",
        "controller": False,
        "bypass": False,
    },
    "Controller-B0": {
        "run_dir": "outputs/dit4sr_aid_ablation_singlepass_20261102/train/controller_b0/seed42",
        "controller": True,
        "bypass": False,
    },
    "Ours": {
        "run_dir": "outputs/aid_adapt_to_ready_continuous_singlepass_20261102/seed42/ours/train",
        "controller": True,
        "bypass": True,
    },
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
    return statistics.stdev(values) if len(values) > 1 else 0.0


def cuda_events():
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def unwrap_audit_controller(model: torch.nn.Module) -> None:
    wrappers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, adaptive.ResidualBlockWrapper)
    ]
    # Replace deepest modules first in case a future backbone nests wrappers.
    for name, wrapper in sorted(wrappers, key=lambda item: item[0].count("."), reverse=True):
        adaptive.set_module(model, name, wrapper.block)


def exact_controller(model, candidates, selected, metadata, enabled):
    if not enabled:
        return None
    import profile_hf_dit4sr_grad as core

    protected = set(metadata.get("blockskip_protected_blocks", []))
    eligible = [block for block in candidates if block not in set(selected) | protected]
    target_names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and core.block_key(name, metadata.get("block_regex", ""))
        and core.target_match(name, metadata["target"])
    ]
    paths = adaptive.infer_block_module_paths(
        target_names, eligible, core.block_key, metadata.get("block_regex", "")
    )
    return adaptive.ResidualBlockController(
        model, paths, cache_device="cpu", cache_dtype=torch.float16
    )


def load_method(method: str, spec: dict, args, device):
    run = Path(spec["run_dir"])
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    load_args = argparse.Namespace(
        model="dit4sr", run_dir=str(run), adapter_path=str(run / "lora_adapter.pt"),
        data_dir=args.data_dir, batch_size=1, num_workers=0,
        local_files_only=True, config_path="", ckpt_path="", autoencoder_ckpt="",
    )
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model, audit_controller, loader, loss_fn, candidates, selected, keepalive = \
        audit.load_experiment(load_args, metadata, device)
    unwrap_audit_controller(model)
    del audit_controller
    controller = exact_controller(
        model, candidates, selected, metadata, bool(spec["controller"])
    )
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(metadata.get("lr", 1e-5)))
    batch = next(loader)
    return {
        "method": method, "run": run, "metadata": metadata, "model": model,
        "controller": controller, "optimizer": optimizer, "params": params,
        "batch": batch, "loss_fn": loss_fn, "candidates": candidates,
        "selected": selected, "keepalive": keepalive,
    }


def policy_rows(ours_run: Path) -> list[dict]:
    rows = audit.read_csv(ours_run / "train_log.csv")
    grouped: dict[float, list[str]] = {}
    for row in rows:
        grouped.setdefault(float(row["noise_ratio"]), []).append(row.get("skipped_blocks", ""))
    policies = []
    for ratio in sorted(grouped):
        mask, count = Counter(grouped[ratio]).most_common(1)[0]
        policies.append({
            "noise_ratio": ratio,
            "weight": len(grouped[ratio]),
            "modal_occurrences": count,
            "skip_blocks": [item for item in mask.split(";") if item],
        })
    if sum(row["weight"] for row in policies) != 1000:
        raise RuntimeError("Expected a complete 1,000-step Ours log")
    return policies


def configure_controller(state, policy):
    controller = state["controller"]
    if controller is None:
        return 0
    skipped = policy["skip_blocks"] if METHODS[state["method"]]["bypass"] else []
    controller.configure(skipped)
    controller.set_mode("single_skip" if skipped else "full")
    return len(skipped)


def run_timed_step(state, policy, rng, device):
    model, optimizer = state["model"], state["optimizer"]
    params, batch, loss_fn = state["params"], state["batch"], state["loss_fn"]
    ratio = float(policy["noise_ratio"])

    torch.cuda.synchronize(device)
    wall_started = time.perf_counter()
    cpu_started = time.perf_counter()
    skipped = configure_controller(state, policy)
    controller_cpu_ms = (time.perf_counter() - cpu_started) * 1000.0
    cpu_started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    zero_grad_cpu_ms = (time.perf_counter() - cpu_started) * 1000.0
    adaptive.restore_rng(rng)

    total_start, total_end = cuda_events()
    forward_start, forward_end = cuda_events()
    backward_start, backward_end = cuda_events()
    clip_start, clip_end = cuda_events()
    optimizer_start, optimizer_end = cuda_events()
    total_start.record()
    forward_start.record()
    loss = loss_fn(batch, ratio)
    forward_end.record()
    backward_start.record()
    loss.backward()
    backward_end.record()
    clip_start.record()
    grad_norm = torch.nn.utils.clip_grad_norm_(params, float(state["metadata"].get("grad_clip", 1.0)))
    clip_end.record()
    optimizer_start.record()
    optimizer.step()
    optimizer_end.record()
    total_end.record()
    torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - wall_started) * 1000.0
    device_ms = total_start.elapsed_time(total_end)
    row = {
        "method": state["method"], "noise_ratio": ratio,
        "training_steps_at_ratio": int(policy["weight"]),
        "skipped_blocks": skipped,
        "controller_cpu_ms": controller_cpu_ms,
        "zero_grad_cpu_ms": zero_grad_cpu_ms,
        "forward_cuda_ms": forward_start.elapsed_time(forward_end),
        "backward_cuda_ms": backward_start.elapsed_time(backward_end),
        "grad_clip_cuda_ms": clip_start.elapsed_time(clip_end),
        "optimizer_cuda_ms": optimizer_start.elapsed_time(optimizer_end),
        "device_step_cuda_ms": device_ms,
        "synchronized_step_wall_ms": wall_ms,
        "unaccounted_wall_ms": wall_ms - controller_cpu_ms - zero_grad_cpu_ms - device_ms,
        "loss": float(loss.detach().cpu()), "grad_norm": float(grad_norm.detach().cpu()),
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
    }
    if state["controller"] is not None:
        stats = state["controller"].stats(0.0)
        row["fallback_blocks"] = stats.fallback_blocks
        row["max_forward_abs_diff"] = stats.max_reconstruction_abs_diff
        state["controller"].set_mode("full")
    else:
        row["fallback_blocks"] = 0
        row["max_forward_abs_diff"] = 0.0
    return row


def profile_step(state, policy, rng, device, output: Path):
    method = state["method"]
    model, optimizer = state["model"], state["optimizer"]
    params, batch, loss_fn = state["params"], state["batch"], state["loss_fn"]
    ratio = float(policy["noise_ratio"])
    optimizer.zero_grad(set_to_none=True)
    configure_controller(state, policy)
    adaptive.restore_rng(rng)
    # Warm up optimizer state and all kernels before collecting the diagnostic trace.
    loss = loss_fn(batch, ratio)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, float(state["metadata"].get("grad_clip", 1.0)))
    optimizer.step()
    torch.cuda.synchronize(device)

    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    optimizer.zero_grad(set_to_none=True)
    adaptive.restore_rng(rng)
    trace_dir = output / "operator_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"{method.lower().replace('-', '_')}_sigma{ratio:g}.json"
    with profile(activities=activities, profile_memory=True, record_shapes=False) as prof:
        with record_function("01_controller_and_mask"):
            configure_controller(state, policy)
        with record_function("02_forward_and_loss"):
            loss = loss_fn(batch, ratio)
        with record_function("03_backward"):
            loss.backward()
        with record_function("04_grad_clip"):
            torch.nn.utils.clip_grad_norm_(params, float(state["metadata"].get("grad_clip", 1.0)))
        with record_function("05_optimizer"):
            optimizer.step()
        torch.cuda.synchronize(device)
    prof.export_chrome_trace(str(trace_path))

    rows = []
    for event in prof.key_averages():
        device_us = float(
            getattr(event, "self_device_time_total", 0.0)
            or getattr(event, "self_cuda_time_total", 0.0)
            or 0.0
        )
        rows.append({
            "method": method, "noise_ratio": ratio, "operator": event.key,
            "calls": int(event.count), "self_device_time_ms": device_us / 1000.0,
            "total_device_time_ms": float(getattr(event, "device_time_total", 0.0) or 0.0) / 1000.0,
            "self_cpu_time_ms": float(event.self_cpu_time_total) / 1000.0,
            "cpu_memory_mib": float(getattr(event, "cpu_memory_usage", 0.0) or 0.0) / 2**20,
            "device_memory_mib": float(getattr(event, "device_memory_usage", 0.0) or 0.0) / 2**20,
        })
    rows.sort(key=lambda row: row["self_device_time_ms"], reverse=True)
    write_csv(trace_dir / f"{method.lower().replace('-', '_')}_operator_summary.csv", rows)
    if state["controller"] is not None:
        state["controller"].set_mode("full")
    return trace_path


def aggregate(raw: list[dict], policies: list[dict], output: Path, protocol: dict):
    keys = [
        "controller_cpu_ms", "zero_grad_cpu_ms", "forward_cuda_ms", "backward_cuda_ms",
        "grad_clip_cuda_ms", "optimizer_cuda_ms", "device_step_cuda_ms",
        "synchronized_step_wall_ms", "unaccounted_wall_ms", "peak_cuda_allocated_mib",
    ]
    by_anchor = []
    for method in METHODS:
        for policy in policies:
            ratio = float(policy["noise_ratio"])
            group = [row for row in raw if row["method"] == method and math.isclose(float(row["noise_ratio"]), ratio)]
            item = {"method": method, "noise_ratio": ratio, "weight": int(policy["weight"]),
                    "skipped_blocks": int(group[0]["skipped_blocks"]), "repeats": len(group)}
            for key in keys:
                values = [float(row[key]) for row in group]
                item[f"{key}_mean"] = statistics.mean(values)
                item[f"{key}_sample_std"] = sample_std(values)
            item["fallback_blocks_total"] = sum(int(row["fallback_blocks"]) for row in group)
            item["max_forward_abs_diff"] = max(float(row["max_forward_abs_diff"]) for row in group)
            by_anchor.append(item)
    write_csv(output / "phase_breakdown_by_anchor.csv", by_anchor)

    summary = []
    for method in METHODS:
        rows = [row for row in by_anchor if row["method"] == method]
        total_weight = sum(int(row["weight"]) for row in rows)
        weighted = lambda name: sum(float(row[name]) * int(row["weight"]) for row in rows) / total_weight
        item = {"method": method, "weighted_skipped_blocks": weighted("skipped_blocks")}
        for key in keys:
            item[key] = weighted(f"{key}_mean")
        item["fallback_blocks_total"] = sum(int(row["fallback_blocks_total"]) for row in rows)
        item["max_forward_abs_diff"] = max(float(row["max_forward_abs_diff"]) for row in rows)
        summary.append(item)
    all_step = next(row["synchronized_step_wall_ms"] for row in summary if row["method"] == "All-LoRA")
    for row in summary:
        row["step_reduction_vs_all_lora_pct"] = 100.0 * (all_step - row["synchronized_step_wall_ms"]) / all_step
        row["step_reduction_vs_controller_b0_pct"] = ""
        row["backward_reduction_vs_controller_b0_pct"] = ""
    b0 = next(row for row in summary if row["method"] == "Controller-B0")
    ours = next(row for row in summary if row["method"] == "Ours")
    ours["step_reduction_vs_controller_b0_pct"] = 100.0 * (
        b0["synchronized_step_wall_ms"] - ours["synchronized_step_wall_ms"]
    ) / b0["synchronized_step_wall_ms"]
    ours["backward_reduction_vs_controller_b0_pct"] = 100.0 * (
        b0["backward_cuda_ms"] - ours["backward_cuda_ms"]
    ) / b0["backward_cuda_ms"]
    write_csv(output / "phase_breakdown_summary.csv", summary)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    draw(summary, output)


def draw(summary: list[dict], output: Path):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/aid_device_benefit_mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    methods = [row["method"] for row in summary]
    x = np.arange(len(methods))
    components = [
        ("forward_cuda_ms", "Forward", "#4C78A8"),
        ("backward_cuda_ms", "Backward", "#E45756"),
        ("grad_clip_cuda_ms", "Grad. clip", "#F2CF5B"),
        ("optimizer_cuda_ms", "Optimizer", "#72B7B2"),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    bottom = np.zeros(len(methods))
    for key, label, color in components:
        values = np.array([float(row[key]) for row in summary])
        ax.bar(x, values, bottom=bottom, label=label, color=color, width=0.65)
        bottom += values
    for i, row in enumerate(summary):
        ax.text(i, bottom[i] + 4, f"{float(row['synchronized_step_wall_ms']):.1f} ms",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, methods)
    ax.set_ylabel("CUDA time per step (ms)")
    ax.set_title("AID short-window execution breakdown")
    ax.grid(axis="y", color="#DDE3EA", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    fig.tight_layout()
    fig.savefig(output / "aid_short_window_breakdown.pdf", bbox_inches="tight")
    fig.savefig(output / "aid_short_window_breakdown.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="data/aid2520/train_hr")
    parser.add_argument("--output_dir", type=Path, default=Path("paper_results/aid_device_benefit_20261105"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--trace_noise", type=float, default=0.05)
    parser.add_argument("--skip_traces", action="store_true")
    parser.add_argument(
        "--method_order", default=",".join(METHODS),
        help="Comma-separated permutation of the four method names.",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the real-device audit")
    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ours_run = Path(METHODS["Ours"]["run_dir"])
    policies = policy_rows(ours_run)
    trace_policy = min(policies, key=lambda row: abs(float(row["noise_ratio"]) - args.trace_noise))
    method_order = [item.strip() for item in args.method_order.split(",") if item.strip()]
    if len(method_order) != len(METHODS) or set(method_order) != set(METHODS):
        raise SystemExit(f"--method_order must be a permutation of: {', '.join(METHODS)}")
    raw = []
    traces = {}
    method_details = {}
    for method in method_order:
        spec = METHODS[method]
        print(f"[{method}] loading", flush=True)
        state = load_method(method, spec, args, device)
        method_details[method] = {
            "run_dir": str(state["run"]), "selected_lora_blocks": list(state["selected"]),
            "controller_wrapped_blocks": sorted(state["controller"].wrappers) if state["controller"] else [],
            "adapter_size_mib": (state["run"] / "lora_adapter.pt").stat().st_size / 2**20,
        }
        try:
            for policy in policies:
                configure_controller(state, policy)
                rng = adaptive.snapshot_rng(device)
                for _ in range(args.warmup):
                    run_timed_step(state, policy, rng, device)
                for repeat in range(args.repeats):
                    torch.cuda.reset_peak_memory_stats(device)
                    row = run_timed_step(state, policy, rng, device)
                    row["repeat"] = repeat
                    raw.append(row)
                print(
                    f"[{method}] sigma={policy['noise_ratio']:.2f} "
                    f"skip={raw[-1]['skipped_blocks']} wall={statistics.mean(float(r['synchronized_step_wall_ms']) for r in raw[-args.repeats:]):.2f} ms",
                    flush=True,
                )
            if not args.skip_traces and method in {"Controller-B0", "Ours"}:
                rng = adaptive.snapshot_rng(device)
                traces[method] = str(profile_step(state, trace_policy, rng, device, args.output_dir))
                print(f"[{method}] operator trace written", flush=True)
        finally:
            del state
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
    write_csv(args.output_dir / "phase_breakdown_raw.csv", raw)
    protocol = {
        "status": "measured on CUDA device", "device": torch.cuda.get_device_name(device),
        "dataset": "AID train1680", "batch": "one fixed training image, batch size 1",
        "methods": method_details, "noise_anchor_weighting": policies,
        "warmup_per_method_anchor": args.warmup, "measured_repeats_per_method_anchor": args.repeats,
        "measurement_order": method_order,
        "trace_noise_anchor": float(trace_policy["noise_ratio"]), "operator_traces": traces,
        "timing_definition": {
            "synchronized_step_wall_ms": "Host wall time after a pre-step and post-step CUDA synchronization; includes controller setup and Python launch overhead.",
            "cuda_components": "CUDA-event durations for forward/loss, backward, gradient clipping, and optimizer update.",
            "controller_cpu_ms": "Host time for cached-mask configuration and controller mode selection.",
        },
        "trace_note": "PyTorch profiler traces are diagnostic and excluded from non-profiled timing statistics.",
    }
    aggregate(raw, policies, args.output_dir, protocol)
    print(f"Completed: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
