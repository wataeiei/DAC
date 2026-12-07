#!/usr/bin/env python3
"""Run the reproducible DiT4SR-Q/AID end-to-end DAC benchmark.

The timed online task is deliberately fixed to:

    load/adapt/save -> reload/SR -> IQA -> frozen-classifier evaluation

Layer selection and bypass-policy discovery are offline design decisions and are
therefore not included in the online task.  Every subprocess is measured from
the outside, while the existing training/evaluation programs retain their own
fine-grained CUDA and inference measurements.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
METHOD_LABELS = {"all-lora": "All-LoRA", "ours": "Ours"}
NOISE_RATIOS = ["0.05", "0.2", "0.4", "0.6", "0.8", "0.95"]
DEFAULT_BYPASS_SCHEDULE = ["0.05:11", "0.2:9", "0.4:6", "0.6:7", "0.8:8", "0.95:7"]
SUMMARY_FIELDS = [
    "method", "seed", "train_steps", "num_eval_images",
    "adapt_and_save_s", "train_compute_s", "adapter_checkpoint_s",
    "train_framework_overhead_s", "reload_and_sr_s", "sr_inference_s",
    "sr_per_image_s", "iqa_s", "semantic_s", "end_to_end_s",
    "gpu_soc_energy_wh", "mean_gpu_soc_power_w", "peak_gpu_soc_power_w",
    "peak_system_ram_used_mib", "peak_process_cuda_mem_mib",
    "adapter_size_mib", "trainable_params", "psnr", "ssim", "lpips",
    "musiq", "maniqa", "clipiqa", "liqe", "top1_pct", "macro_f1_pct",
    "training_speedup_vs_all", "training_time_saved_pct_vs_all",
    "end_to_end_speedup_vs_all", "end_to_end_time_saved_pct_vs_all",
    "tasks_per_24h", "deadline_s", "deadline_met", "deadline_slack_s",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = fields or list(rows[0])
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def command_output(command: list[str]) -> str:
    try:
        result = subprocess.run(
            command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=30, check=False,
        )
        return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {exc}"


class PowerMonitor:
    """Sample Jetson GPU+SoC power (preferred) or discrete-GPU power."""

    def __init__(self, output_path: Path, interval_ms: int = 500):
        self.output_path = output_path
        self.interval_ms = interval_ms
        self.backend = "unavailable"
        self.power_scope = "unavailable"
        self.samples: list[dict[str, Any]] = []
        self._process: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._started = 0.0

    def start(self) -> None:
        self._started = time.time()
        if shutil.which("tegrastats"):
            try:
                self.backend = "tegrastats"
                self.power_scope = "VDD_GPU_SOC (combined GPU+SoC rail)"
                self._process = subprocess.Popen(
                    ["tegrastats", "--interval", str(self.interval_ms)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1,
                )
                self._thread = threading.Thread(target=self._read_tegrastats, daemon=True)
                self._thread.start()
                return
            except OSError:
                self._process = None
        if shutil.which("nvidia-smi"):
            self.backend = "nvidia-smi"
            self.power_scope = "GPU board power.draw"
            self._thread = threading.Thread(target=self._poll_nvidia_smi, daemon=True)
            self._thread.start()

    def _append(self, **values: Any) -> None:
        self.samples.append({
            "timestamp_utc": utc_now(),
            "elapsed_s": time.time() - self._started,
            "backend": self.backend,
            **values,
        })

    def _read_tegrastats(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            power = re.search(r"VDD_GPU_SOC\s+(\d+)mW/", line)
            cpu_power = re.search(r"VDD_CPU_CV\s+(\d+)mW/", line)
            ram = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
            util = re.search(r"GR3D_FREQ\s+(\d+)%", line)
            if not any((power, ram, util)):
                continue
            self._append(
                gpu_soc_power_w=float(power.group(1)) / 1000 if power else "",
                cpu_cv_power_w=float(cpu_power.group(1)) / 1000 if cpu_power else "",
                system_ram_used_mib=float(ram.group(1)) if ram else "",
                system_ram_total_mib=float(ram.group(2)) if ram else "",
                gpu_util_pct=float(util.group(1)) if util else "",
            )
            if self._stop.is_set():
                break

    def _poll_nvidia_smi(self) -> None:
        while not self._stop.is_set():
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi", "--query-gpu=power.draw,memory.used,memory.total,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ], text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    timeout=5, check=False,
                )
                if result.returncode == 0 and result.stdout.strip():
                    values = [part.strip() for part in result.stdout.splitlines()[0].split(",")]
                    self._append(
                        gpu_soc_power_w=safe_float(values[0]) or "",
                        cpu_cv_power_w="",
                system_ram_used_mib="",
                system_ram_total_mib="",
                gpu_memory_used_mib=safe_float(values[1]) or "",
                gpu_memory_total_mib=safe_float(values[2]) or "",
                        gpu_util_pct=safe_float(values[3]) or "",
                    )
            except (OSError, subprocess.TimeoutExpired):
                pass
            self._stop.wait(self.interval_ms / 1000)

    def stop(self, stage_wall_s: float) -> dict[str, Any]:
        self._stop.set()
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=3)
        if self._thread is not None:
            self._thread.join(timeout=3)
        fields = [
            "timestamp_utc", "elapsed_s", "backend", "gpu_soc_power_w",
            "cpu_cv_power_w", "system_ram_used_mib", "system_ram_total_mib", "gpu_util_pct",
            "gpu_memory_used_mib", "gpu_memory_total_mib",
        ]
        write_csv(self.output_path, self.samples, fields) if self.samples else None
        powers = [safe_float(row.get("gpu_soc_power_w")) for row in self.samples]
        powers = [value for value in powers if value is not None]
        energy_wh = 0.0
        for previous, current in zip(self.samples, self.samples[1:]):
            p0 = safe_float(previous.get("gpu_soc_power_w"))
            p1 = safe_float(current.get("gpu_soc_power_w"))
            if p0 is not None and p1 is not None:
                energy_wh += (p0 + p1) * 0.5 * (
                    float(current["elapsed_s"]) - float(previous["elapsed_s"])
                ) / 3600
        if powers:
            first_elapsed = max(0.0, float(self.samples[0]["elapsed_s"]))
            last_elapsed = min(stage_wall_s, float(self.samples[-1]["elapsed_s"]))
            energy_wh += powers[0] * first_elapsed / 3600
            energy_wh += powers[-1] * max(0.0, stage_wall_s - last_elapsed) / 3600
        ram_values = [safe_float(row.get("system_ram_used_mib")) for row in self.samples]
        ram_values = [value for value in ram_values if value is not None]
        return {
            "power_backend": self.backend,
            "power_scope": self.power_scope,
            "num_power_samples": len(self.samples),
            "gpu_soc_energy_wh": energy_wh if powers else "",
            "mean_gpu_soc_power_w": statistics.fmean(powers) if powers else "",
            "peak_gpu_soc_power_w": max(powers) if powers else "",
            "peak_system_ram_used_mib": max(ram_values) if ram_values else "",
        }


def run_stage(
    stage: str,
    command: list[str],
    method_dir: Path,
    expected: Path,
    seed: int,
    method: str,
    interval_ms: int,
    resume: bool,
    dry_run: bool,
) -> dict[str, Any]:
    marker = method_dir / f".stage_{stage}.json"
    log_path = method_dir / "logs" / f"{stage}.log"
    power_path = method_dir / "power" / f"{stage}.csv"
    if resume and marker.is_file() and expected.exists():
        record = read_json(marker)
        record["resumed"] = True
        print(f"[{method} seed {seed}] {stage}: already complete")
        return record
    print(f"[{method} seed {seed}] {stage}")
    print("  " + shlex.join(command))
    if dry_run:
        return {
            "stage": stage, "method": method, "seed": seed, "status": "dry-run",
            "wall_s": 0.0, "gpu_soc_energy_wh": "", "command": command,
        }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    power_path.parent.mkdir(parents=True, exist_ok=True)
    monitor = PowerMonitor(power_path, interval_ms)
    started_utc = utc_now()
    started = time.perf_counter()
    monitor.start()
    returncode = 1
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                log.write(line)
                log.flush()
            returncode = process.wait()
    finally:
        wall_s = time.perf_counter() - started
        power = monitor.stop(wall_s)
    record = {
        "stage": stage, "method": method, "seed": seed,
        "started_utc": started_utc, "ended_utc": utc_now(),
        "wall_s": wall_s, "returncode": returncode,
        "status": "complete" if returncode == 0 and expected.exists() else "failed",
        "expected_output": str(expected), "log": str(log_path),
        "power_samples": str(power_path), "command": command, **power,
    }
    atomic_json(marker, record)
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, command)
    if not expected.exists():
        raise RuntimeError(f"{stage} finished but did not create {expected}")
    return record


def count_images(path: Path) -> int:
    return sum(1 for item in path.rglob("*") if item.suffix.lower() in IMAGE_SUFFIXES)


def subset_manifest(source: Path, destination: Path, limit: int) -> Path:
    if limit <= 0:
        return source
    rows = read_csv(source)
    rows = [row for row in rows if row.get("exclude_from_eval", "false").lower() != "true"][:limit]
    if len(rows) != limit:
        raise RuntimeError(f"Requested {limit} manifest rows but found {len(rows)}")
    write_csv(destination, rows)
    return destination


def find_row(path: Path, label: str) -> dict[str, str]:
    rows = read_csv(path)
    try:
        return next(row for row in rows if row.get("method") == label)
    except StopIteration as exc:
        raise RuntimeError(f"No method={label!r} row in {path}") from exc


def method_commands(args: argparse.Namespace, method: str, seed: int, method_dir: Path, manifest: Path):
    label = METHOD_LABELS[method]
    train_dir = method_dir / "train"
    sr_dir = method_dir / "sr"
    iqa_dir = method_dir / "iqa"
    semantic_dir = method_dir / "semantic"
    train = [
        args.python, str(ROOT / "train_hf_dit4sr_all_lora_importance.py"),
        "--model_id", args.model_id, "--base_model_id", args.base_model_id,
        "--variant", "dit4sr_q", "--loss_mode", "official_flow",
        "--data_dir", str(args.train_dir), "--output_dir", str(train_dir),
        "--image_size", "256", "--max_images", str(args.train_max_images),
        "--sr_scale", "4", "--dtype", "bf16", "--target", "qv",
        "--rank", "8", "--alpha", "16", "--batch_size", "1",
        "--num_workers", "0", "--seed", str(seed), "--train_steps", str(args.train_steps),
        "--disable_profiling", "--train_noise_ratios", *NOISE_RATIOS,
        "--lr", "1e-5", "--grad_clip", "1.0", "--profile_seed", "2026",
        "--checkpoint_every", "0", "--log_every", "10",
    ]
    if args.reset_seed_after_lora_injection:
        train.append("--reset_seed_after_lora_injection")
    if method == "all-lora":
        train += ["--lora_selection", "all"]
    else:
        train += [
            "--lora_selection", "metadata", "--lora_block_budget", "8",
            "--lora_selection_file", str(args.selection_file),
            "--blockskip_importance_csv", str(args.importance_csv),
            "--blockskip_importance_step", "0", "--protect_selected_lora_blocks",
            "--blockskip_protected_blocks", "transformer_blocks.18",
            "--blockskip_schedule", *args.bypass_schedule,
            "--blockskip_min_run", "1", "--blockskip_max_run", "24",
            "--blockskip_max_runs", "24", "--residual_execution", args.residual_execution,
            "--residual_cache_device", "cpu", "--residual_cache_dtype", "fp16",
        ]
    adapter = train_dir / "lora_adapter.pt"
    sr = [
        args.python, str(ROOT / "eval_hf_dit4sr_sr_metrics.py"),
        "--model_id", args.model_id, "--base_model_id", args.base_model_id,
        "--variant", "dit4sr_q", "--data_dir", str(args.eval_dir),
        "--train_dir_for_overlap_check", str(args.train_dir), "--output_dir", str(sr_dir),
        "--baseline_results_csv", str(args.baseline_results_csv),
        "--adapter", f"{label}={adapter}", "--image_size", "256",
        "--max_images", str(args.eval_max_images), "--sr_scale", "4",
        "--num_inference_steps", "20", "--eval_seed", "4242",
        "--eval_seed_from_filename_index", "--warmup_images", "1",
        "--crop_border", "4", "--color_fix", "adain", "--dtype", "bf16",
        "--target", "qv", "--rank", "8", "--alpha", "16", "--save_images",
    ]
    if method == "ours":
        sr.append("--allow_sparse_adapter")
    source_dir = sr_dir / "images" / label
    iqa = [
        args.iqa_python, str(ROOT / "eval_sr_iqa.py"),
        "--eval_manifest", str(manifest), "--hr_dir", str(args.eval_dir),
        "--source", f"{label}={source_dir}", "--output_dir", str(iqa_dir),
        "--metrics", "lpips", "musiq", "maniqa", "clipiqa", "liqe",
        "--reference_size", "256", "--device", "cuda", "--batch_size", "1",
        "--log_every", "25", "--no-resume",
    ]
    semantic = [
        args.python, str(ROOT / "ucmerced_semantic_classifier.py"), "eval",
        "--checkpoint", str(args.classifier), "--eval_manifest", str(manifest),
        "--source", f"{label}={source_dir}", "--output_dir", str(semantic_dir),
        "--batch_size", "64", "--image_size", "224", "--dtype", "bf16",
        "--num_workers", "2", "--seed", "2026",
    ]
    return {
        "adapt_and_save": (train, adapter),
        "reload_and_sr": (sr, sr_dir / "sr_metrics_summary.csv"),
        "iqa": (iqa, iqa_dir / "iqa_metrics_summary.csv"),
        "semantic": (semantic, semantic_dir / "semantic_metrics_summary.csv"),
    }


def collect_summary(method: str, seed: int, method_dir: Path, records: list[dict[str, Any]], args):
    label = METHOD_LABELS[method]
    train_meta = read_json(method_dir / "train" / "metadata.json")
    sr_summary = find_row(method_dir / "sr" / "sr_metrics_summary.csv", label)
    iqa_summary = find_row(method_dir / "iqa" / "iqa_metrics_summary.csv", label)
    semantic = find_row(method_dir / "semantic" / "semantic_metrics_summary.csv", label)
    per_image = read_csv(method_dir / "sr" / "sr_metrics_per_image.csv")
    inference_s = sum(
        float(row["inference_time_s"]) for row in per_image if row.get("method") == label
    )
    record_map = {record["stage"]: record for record in records}
    wall_total = sum(float(record.get("wall_s", 0)) for record in records)
    energy_values = [safe_float(record.get("gpu_soc_energy_wh")) for record in records]
    energy_values = [value for value in energy_values if value is not None]
    peak_power = [safe_float(record.get("peak_gpu_soc_power_w")) for record in records]
    peak_power = [value for value in peak_power if value is not None]
    peak_ram = [safe_float(record.get("peak_system_ram_used_mib")) for record in records]
    peak_ram = [value for value in peak_ram if value is not None]
    train_peak = safe_float(train_meta.get("peak_cuda_mem_mb")) or 0.0
    sr_peak = safe_float(sr_summary.get("peak_cuda_mem_mb")) or 0.0
    energy = sum(energy_values) if energy_values else None
    row: dict[str, Any] = {
        "method": label, "seed": seed, "train_steps": args.train_steps,
        "num_eval_images": int(float(sr_summary["num_images"])),
        "adapt_and_save_s": record_map["adapt_and_save"]["wall_s"],
        "train_compute_s": train_meta.get("train_step_time_s", ""),
        "adapter_checkpoint_s": train_meta.get("checkpoint_time_s", ""),
        "train_framework_overhead_s": train_meta.get("non_train_overhead_s", ""),
        "reload_and_sr_s": record_map["reload_and_sr"]["wall_s"],
        "sr_inference_s": inference_s,
        "sr_per_image_s": sr_summary.get("mean_inference_time_s", ""),
        "iqa_s": record_map["iqa"]["wall_s"],
        "semantic_s": record_map["semantic"]["wall_s"],
        "end_to_end_s": wall_total,
        "gpu_soc_energy_wh": energy if energy is not None else "",
        "mean_gpu_soc_power_w": energy * 3600 / wall_total if energy is not None and wall_total else "",
        "peak_gpu_soc_power_w": max(peak_power) if peak_power else "",
        "peak_system_ram_used_mib": max(peak_ram) if peak_ram else "",
        "peak_process_cuda_mem_mib": max(train_peak, sr_peak),
        "adapter_size_mib": train_meta.get("adapter_size_mb", ""),
        "trainable_params": train_meta.get("trainable_lora_params", ""),
        "psnr": sr_summary.get("mean_psnr", ""), "ssim": sr_summary.get("mean_ssim", ""),
        "lpips": iqa_summary.get("mean_lpips", ""), "musiq": iqa_summary.get("mean_musiq", ""),
        "maniqa": iqa_summary.get("mean_maniqa", ""),
        "clipiqa": iqa_summary.get("mean_clipiqa", ""), "liqe": iqa_summary.get("mean_liqe", ""),
        "top1_pct": float(semantic["top1_accuracy"]) * 100,
        "macro_f1_pct": float(semantic["macro_f1"]) * 100,
        "tasks_per_24h": 86400 / wall_total if wall_total else "",
        "deadline_s": args.deadline_s if args.deadline_s > 0 else "",
        "deadline_met": wall_total <= args.deadline_s if args.deadline_s > 0 else "",
        "deadline_slack_s": args.deadline_s - wall_total if args.deadline_s > 0 else "",
    }
    return row


def add_comparisons(rows: list[dict[str, Any]]) -> None:
    for seed in sorted({int(row["seed"]) for row in rows}):
        selected = [row for row in rows if int(row["seed"]) == seed]
        baseline = next((row for row in selected if row["method"] == "All-LoRA"), None)
        if baseline is None:
            continue
        for row in selected:
            train_base = float(baseline["train_compute_s"])
            train_value = float(row["train_compute_s"])
            task_base = float(baseline["end_to_end_s"])
            task_value = float(row["end_to_end_s"])
            row["training_speedup_vs_all"] = train_base / train_value
            row["training_time_saved_pct_vs_all"] = 100 * (train_base - train_value) / train_base
            row["end_to_end_speedup_vs_all"] = task_base / task_value
            row["end_to_end_time_saved_pct_vs_all"] = 100 * (task_base - task_value) / task_base


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = [
        "adapt_and_save_s", "train_compute_s", "reload_and_sr_s", "sr_per_image_s",
        "end_to_end_s", "gpu_soc_energy_wh", "peak_process_cuda_mem_mib",
        "adapter_size_mib", "psnr", "ssim", "lpips", "musiq", "maniqa",
        "clipiqa", "liqe", "top1_pct", "training_speedup_vs_all",
        "end_to_end_speedup_vs_all", "tasks_per_24h",
    ]
    result = []
    for method in METHOD_LABELS.values():
        selected = [row for row in rows if row["method"] == method]
        if not selected:
            continue
        output: dict[str, Any] = {"method": method, "num_seeds": len(selected)}
        for metric in metrics:
            values = [safe_float(row.get(metric)) for row in selected]
            values = [value for value in values if value is not None]
            output[f"{metric}_mean"] = statistics.fmean(values) if values else ""
            output[f"{metric}_sample_std"] = statistics.stdev(values) if len(values) > 1 else ""
        result.append(output)
    return result


def python_device_info(executable: str) -> dict[str, Any]:
    code = (
        "import json,torch; d={'python':__import__('sys').version,'torch':torch.__version__,"
        "'cuda_available':torch.cuda.is_available(),'cuda_version':torch.version.cuda};"
        "d['device_count']=torch.cuda.device_count();"
        "d['devices']=[{'name':torch.cuda.get_device_name(i),'total_memory_bytes':"
        "torch.cuda.get_device_properties(i).total_memory} for i in range(d['device_count'])];"
        "print(json.dumps(d))"
    )
    output = command_output([executable, "-c", code])
    try:
        return json.loads(output.splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"error": output}


def validate(args: argparse.Namespace, device: dict[str, Any]) -> None:
    required = [
        args.train_dir, args.eval_dir, args.eval_manifest, args.classifier,
        args.selection_file, args.importance_csv, args.baseline_results_csv,
        Path(args.python), Path(args.iqa_python),
    ]
    missing = [str(path) for path in required if not Path(path).exists()]
    if missing:
        raise SystemExit("Missing required paths:\n  " + "\n  ".join(missing))
    train_count, eval_count = count_images(args.train_dir), count_images(args.eval_dir)
    if train_count != 1680 or eval_count != 420:
        raise SystemExit(f"AID protocol requires train=1680 and val=420; found {train_count}, {eval_count}")
    selection = read_json(args.selection_file)
    selected = selection.get("selected_blocks") or selection.get("selected_lora_blocks")
    if not selected or len(selected) != 8:
        raise SystemExit(f"Expected a frozen 8-block selection in {args.selection_file}")
    if not args.dry_run and not device.get("cuda_available", False):
        raise SystemExit(
            "CUDA is unavailable in the selected training environment. Nothing was started; "
            "restore the Jetson CUDA driver/runtime, then rerun the same command."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--methods", nargs="+", choices=list(METHOD_LABELS), default=list(METHOD_LABELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/dac_end_to_end_dit4sr_aid")
    parser.add_argument("--python", default=os.environ.get("DIT4SR_PYTHON", sys.executable))
    parser.add_argument("--iqa-python", default=os.environ.get("IQA_PYTHON", sys.executable))
    parser.add_argument(
        "--hf-home", type=Path,
        default=Path(os.environ.get("HF_HOME", ".cache/huggingface")),
        help="Hugging Face cache containing the gated SD3.5 components.",
    )
    parser.add_argument("--model-id", default="acceptee/DiT4SR")
    parser.add_argument("--base-model-id", default="stabilityai/stable-diffusion-3.5-medium")
    parser.add_argument("--train-dir", type=Path, default=ROOT / "data/aid2520/train_hr")
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "data/aid2520/val_hr")
    parser.add_argument("--eval-manifest", type=Path, default=ROOT / "data/aid2520/val_eval_manifest.csv")
    parser.add_argument("--classifier", type=Path, default=ROOT / "outputs/aid2520_resnet18_classifier/best_classifier.pt")
    parser.add_argument("--selection-file", type=Path, default=ROOT / "outputs/dit4sr_fixed_ucm_k8_policy/selection.json")
    parser.add_argument("--importance-csv", type=Path, default=ROOT / "outputs/dit4sr_aid2520_all_lora_1000_seed42/lora_importance_evolution.csv")
    parser.add_argument("--baseline-results-csv", type=Path, default=ROOT / "outputs/dit4sr_aid2520_alllora_threshold_bypass_val420/sr_metrics_per_image.csv")
    parser.add_argument("--bypass-schedule", nargs="+", default=DEFAULT_BYPASS_SCHEDULE)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--train-max-images", type=int, default=None)
    parser.add_argument("--eval-max-images", type=int, default=None)
    parser.add_argument("--power-interval-ms", type=int, default=500)
    parser.add_argument(
        "--residual-execution", choices=["two_pass", "single_pass", "single_pass_run"],
        default="single_pass",
    )
    parser.add_argument(
        "--reset-seed-after-lora-injection",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--deadline-s", type=float, default=0.0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.hf_home.is_dir():
        os.environ["HF_HOME"] = str(args.hf_home.resolve())
    if args.seeds is None:
        args.seeds = [42] if args.mode == "smoke" else [42, 43, 44]
    if args.train_steps is None:
        args.train_steps = 20 if args.mode == "smoke" else 1000
    if args.train_max_images is None:
        args.train_max_images = 32 if args.mode == "smoke" else 0
    if args.eval_max_images is None:
        args.eval_max_images = 10 if args.mode == "smoke" else 0
    device_info = python_device_info(args.python)
    validate(args, device_info)
    run_root = args.output_root / args.mode
    run_root.mkdir(parents=True, exist_ok=True)
    manifest = subset_manifest(
        args.eval_manifest, run_root / f"val_eval_manifest_first{args.eval_max_images}.csv",
        args.eval_max_images,
    )
    metadata = {
        "created_utc": utc_now(), "repository": str(ROOT), "mode": args.mode,
        "methods": args.methods, "seeds": args.seeds, "train_steps": args.train_steps,
        "train_max_images": args.train_max_images, "eval_max_images": args.eval_max_images,
        "online_task_boundary": "adapt_and_save -> reload_and_sr -> iqa -> frozen_classifier",
        "offline_not_timed": "frozen UCM Top-8 selection and frozen bypass schedule discovery",
        "selection_file": str(args.selection_file), "importance_csv": str(args.importance_csv),
        "bypass_schedule": args.bypass_schedule, "eval_manifest": str(manifest),
        "residual_execution": args.residual_execution,
        "reset_seed_after_lora_injection": args.reset_seed_after_lora_injection,
        "classifier": str(args.classifier), "power_semantics": (
            "On Jetson, VDD_GPU_SOC is a combined GPU+SoC rail and is never described as isolated GPU power."
        ),
        "hf_home": os.environ.get("HF_HOME", ""),
        "platform": platform.platform(), "machine": platform.machine(),
        "tegra_release": command_output(["cat", "/etc/nv_tegra_release"]),
        "training_python_device": device_info,
        "iqa_python_device": python_device_info(args.iqa_python),
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_dirty_entry_count": len(command_output(["git", "status", "--porcelain"]).splitlines()),
    }
    atomic_json(run_root / "run_metadata.json", metadata)
    all_rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        for method in args.methods:
            method_dir = run_root / f"seed{seed}" / method.replace("-", "_")
            commands = method_commands(args, method, seed, method_dir, manifest)
            records = []
            for stage, (command, expected) in commands.items():
                records.append(run_stage(
                    stage, command, method_dir, expected, seed, METHOD_LABELS[method],
                    args.power_interval_ms, args.resume, args.dry_run,
                ))
            if not args.dry_run:
                all_rows.append(collect_summary(method, seed, method_dir, records, args))
                add_comparisons(all_rows)
                write_csv(run_root / "task_summary.csv", all_rows, SUMMARY_FIELDS)
                write_csv(run_root / "aggregate_summary.csv", aggregate(all_rows))
    if args.dry_run:
        print("Dry-run complete: paths, fixed policy, commands, and AID split are valid.")
    else:
        add_comparisons(all_rows)
        write_csv(run_root / "task_summary.csv", all_rows, SUMMARY_FIELDS)
        write_csv(run_root / "aggregate_summary.csv", aggregate(all_rows))
        print(f"Completed. Per-run results: {run_root / 'task_summary.csv'}")
        print(f"Seed aggregate: {run_root / 'aggregate_summary.csv'}")


if __name__ == "__main__":
    main()
