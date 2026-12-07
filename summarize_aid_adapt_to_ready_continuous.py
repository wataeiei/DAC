#!/usr/bin/env python3
"""Merge the interrupted AID continuous adapt-to-ready measurements."""

import csv
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCES = [
    ROOT / "outputs/aid_adapt_to_ready_continuous_final_20261101/per_seed.csv",
    ROOT / "outputs/aid_adapt_to_ready_continuous_seed44_20261101/per_seed.csv",
]
OUTPUT = ROOT / "paper_results/aid_adapt_to_ready_continuous_20261101"


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


rows = read(SOURCES[0]) + read(SOURCES[1])
rows.sort(key=lambda row: (row["method"], int(row["seed"])))
assert len(rows) == 6
assert {(row["method"], int(row["seed"])) for row in rows} == {
    (method, seed) for method in ("All-LoRA", "Ours") for seed in (42, 43, 44)
}
write(OUTPUT / "per_seed.csv", rows)

metrics = [
    "adapt_to_ready_s", "adapt_and_save_subprocess_s", "reload_to_ready_s",
    "gpu_soc_energy_wh", "mean_gpu_soc_power_w", "peak_gpu_soc_power_w",
    "adapter_size_mib", "peak_process_cuda_mem_mib", "train_compute_s",
    "adapter_checkpoint_s", "ready_peak_cuda_allocated_mib",
]
summary = []
for method in ("All-LoRA", "Ours"):
    selected = [row for row in rows if row["method"] == method]
    out = {"method": method, "num_seeds": len(selected)}
    for metric in metrics:
        values = [float(row[metric]) for row in selected]
        out[f"{metric}_mean"] = statistics.fmean(values)
        out[f"{metric}_sample_std"] = statistics.stdev(values)
    summary.append(out)
write(OUTPUT / "summary.csv", summary)

indexed = {row["method"]: row for row in summary}
base, ours = indexed["All-LoRA"], indexed["Ours"]
comparison = [{
    "adapt_to_ready_reduction_pct": 100 * (
        1 - ours["adapt_to_ready_s_mean"] / base["adapt_to_ready_s_mean"]
    ),
    "energy_reduction_pct": 100 * (
        1 - ours["gpu_soc_energy_wh_mean"] / base["gpu_soc_energy_wh_mean"]
    ),
    "peak_cuda_reduction_pct": 100 * (
        1 - ours["peak_process_cuda_mem_mib_mean"]
        / base["peak_process_cuda_mem_mib_mean"]
    ),
    "adapter_reduction_pct": 100 * (
        1 - ours["adapter_size_mib_mean"] / base["adapter_size_mib_mean"]
    ),
}]
write(OUTPUT / "comparison.csv", comparison)
print(summary)
print(comparison)
