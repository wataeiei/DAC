#!/usr/bin/env python3
"""Measure CUDA-ready reloads; join with existing adaptation measurements.

No SR images are generated. Results are staged sums, not continuous reruns.
Power is the gross GPU+SoC rail; readiness excludes warmup and teardown.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

from run_dac_end_to_end_benchmark import PowerMonitor, ROOT, write_csv


def integrate(samples, start, end):
    """Piecewise linear power integral with constant endpoint extension."""
    points = sorted((float(s["elapsed_s"]), float(s["gpu_soc_power_w"]))
                    for s in samples if s.get("gpu_soc_power_w") != "")
    if not points:
        raise RuntimeError("No usable power samples")
    def power(t):
        if t <= points[0][0]:
            return points[0][1]
        for (a, p), (b, q) in zip(points, points[1:]):
            if a <= t <= b:
                return p + (q-p)*(t-a)/(b-a) if b > a else q
        return points[-1][1]
    times = [start] + [t for t, _ in points if start < t < end] + [end]
    return sum((power(a)+power(b))*.5*(b-a)/3600
               for a, b in zip(times, times[1:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--all-lora-source",
        type=Path,
        default=ROOT / "outputs/dac_end_to_end_dit4sr_aid/full",
    )
    parser.add_argument(
        "--ours-source",
        type=Path,
        default=ROOT / "outputs/dac_end_to_end_dit4sr_aid/full",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sources = {
        "all_lora": args.all_lora_source.resolve(),
        "ours": args.ours_source.resolve(),
    }
    tasks = {
        method: list(csv.DictReader((source / "task_summary.csv").open()))
        for method, source in sources.items()
    }
    rows = []
    env = dict(os.environ, HF_HOME=".cache/huggingface",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for repeat in range(args.repeats):
        for seed in (42, 43, 44):
            order = ("all_lora", "ours") if (repeat+seed) % 2 == 0 else ("ours", "all_lora")
            for method in order:
                label = "All-LoRA" if method == "all_lora" else "Ours"
                source = sources[method]
                original = source / f"seed{seed}" / method
                record = json.loads((original / ".stage_reload_and_sr.json").read_text())
                adapt = json.loads((original / ".stage_adapt_and_save.json").read_text())
                task = next(
                    t for t in tasks[method]
                    if t["method"] == label and int(t["seed"]) == seed
                )
                dest = args.output / f"repeat{repeat+1}" / f"seed{seed}" / method
                dest.mkdir(parents=True)
                command = list(record["command"])
                command[command.index("--output_dir")+1] = str(dest)
                # Skip evaluation dataset work; benchmark only startup and loading.
                for flag in ("--baseline_results_csv", "--train_dir_for_overlap_check"):
                    if flag in command:
                        i = command.index(flag)
                        del command[i:i+2]
                command[command.index("--max_images")+1] = "1"
                command += ["--ready_only"]
                monitor = PowerMonitor(dest / "power.csv", interval_ms=100)
                monitor.start()
                started_epoch = time.time()
                started = time.perf_counter()
                try:
                    with (dest / "reload.log").open("w") as log:
                        subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, check=True)
                finally:
                    monitor.stop(time.time()-monitor._started)
                ready = json.loads((dest / "ready.json").read_text())
                reload_s = ready["ready_monotonic_s"]-started
                energy = integrate(monitor.samples, started_epoch-monitor._started,
                                   ready["ready_epoch_s"]-monitor._started)
                row = dict(method=label, seed=seed, repeat=repeat+1,
                           train_compute_s=float(task["train_compute_s"]),
                           adapter_save_s=float(task["adapter_checkpoint_s"]),
                           adapt_save_s=float(adapt["wall_s"]),
                           adapt_save_energy_wh=float(adapt["gpu_soc_energy_wh"]),
                           reload_to_ready_s=reload_s,
                           reload_to_ready_energy_wh=energy,
                           staged_adapt_to_ready_s=float(adapt["wall_s"])+reload_s,
                           staged_adapt_to_ready_energy_wh=float(adapt["gpu_soc_energy_wh"])+energy)
                rows.append(row)
                write_csv(args.output / "per_run.csv", rows, list(row))
                print(json.dumps(row), flush=True)
    metrics = list(rows[0])[3:]
    per_seed = []
    for method in ("All-LoRA", "Ours"):
        for seed in (42, 43, 44):
            matches = [r for r in rows if r["method"] == method and r["seed"] == seed]
            per_seed.append(dict(method=method, seed=seed,
                                 **{k: statistics.mean(r[k] for r in matches) for k in metrics}))
    write_csv(args.output / "per_seed.csv", per_seed, list(per_seed[0]))
    summary = []
    for method in ("All-LoRA", "Ours"):
        group = [r for r in per_seed if r["method"] == method]
        row = dict(method=method, num_seeds=3, reload_repeats_per_seed=args.repeats)
        for k in metrics:
            row[k+"_mean"] = statistics.mean(r[k] for r in group)
            row[k+"_sample_std"] = statistics.stdev(r[k] for r in group)
        summary.append(row)
    write_csv(args.output / "summary.csv", summary, list(summary[0]))
    (args.output / "protocol.json").write_text(json.dumps({
        "sources": {k: str(v) for k, v in sources.items()},
        "cache": "uncontrolled OS page cache; offline local model cache",
        "order": "alternating methods by seed and repeat",
        "boundary": "subprocess launch to CUDA-synchronized ready, no warmup or SR",
        "power": "gross VDD_GPU_SOC, trapezoidal integration, 100ms samples",
        "adaptation": "reused existing 1000-step runs; totals are staged sums",
        "save": "existing checkpoint_time_s, no fsync durability guarantee",
        "std": "sample std over three seeds after averaging reload repeats per seed",
    }, indent=2))


if __name__ == "__main__":
    main()
