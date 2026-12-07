#!/usr/bin/env python3
"""Unified quick, formal, and target-calibration reproducer."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from repro_common import ROOT, dataset_config, expand, load_config, path_value


NOISE = [0.05, 0.2, 0.4, 0.6, 0.8, 0.95]


class Runner:
    def __init__(self, output_root: Path, dry_run: bool, env: dict[str, str]):
        self.output_root = output_root
        self.dry_run = dry_run
        self.env = env
        self.command_log = output_root / "commands.jsonl"
        output_root.mkdir(parents=True, exist_ok=True)

    def run(self, label: str, command: list[str], *, expected: Path | None = None) -> None:
        if expected is not None and expected.exists():
            print(f"[resume] {label}: {expected}")
            return
        rendered = shlex.join(command)
        print(f"[{label}] {rendered}", flush=True)
        record = {
            "time_utc": datetime.now(timezone.utc).isoformat(), "label": label,
            "cwd": str(ROOT), "command": command, "expected_output": str(expected or ""),
            "dry_run": self.dry_run,
        }
        with self.command_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if self.dry_run:
            return
        log = self.output_root / "logs" / f"{label.replace('/', '_')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(
                command, cwd=ROOT, env=self.env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            code = process.wait()
        if code:
            raise SystemExit(f"{label} failed with exit code {code}; see {log}")
        if expected is not None and not expected.exists():
            raise SystemExit(f"{label} finished but did not create {expected}")


def configured_environment(config: dict[str, Any]) -> dict[str, str]:
    env = dict(os.environ)
    runtime = config.get("runtime", {})
    hf_home = runtime.get("hf_home")
    if hf_home:
        env["HF_HOME"] = str(expand(hf_home))
    if bool(runtime.get("local_files_only", False)):
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def python_executable(config: dict[str, Any], iqa: bool = False) -> str:
    runtime = config.get("runtime", {})
    key = "iqa_python" if iqa else "python"
    return str(runtime.get(key) or runtime.get("python") or sys.executable)


def common_model_args(config: dict[str, Any]) -> list[str]:
    model = config.get("model", {})
    args = [
        "--model_id", str(model.get("model_id", "acceptee/DiT4SR")),
        "--base_model_id", str(model.get("base_model_id", "stabilityai/stable-diffusion-3.5-medium")),
        "--variant", str(model.get("variant", "dit4sr_q")),
    ]
    code_dir = model.get("dit4sr_code_dir")
    if code_dir:
        args += ["--dit4sr_code_dir", str(expand(code_dir))]
    return args


def local_only_args(config: dict[str, Any]) -> list[str]:
    return ["--local_files_only"] if bool(config.get("runtime", {}).get("local_files_only", False)) else []


def schedule_for(
    entry: dict[str, Any], dataset: str, policy_root: Path | None,
) -> tuple[list[int], Path]:
    importance = path_value(entry, "importance_csv")
    if policy_root is None:
        return [int(value) for value in entry["schedule"]], importance
    policy_file = policy_root / dataset / "policy.json"
    probe_file = policy_root / dataset / "probe" / "lora_importance_evolution.csv"
    if not policy_file.is_file() or not probe_file.is_file():
        raise SystemExit(f"Recalibrated policy is incomplete for {dataset}: {policy_file}")
    policy = json.loads(policy_file.read_text(encoding="utf-8"))
    return [int(value) for value in policy["schedule"]], probe_file


def training_command(
    config: dict[str, Any], entry: dict[str, Any], method: str, seed: int,
    output: Path, steps: int, max_images: int, importance: Path, schedule: list[int],
    checkpoint_every: int,
) -> list[str]:
    command = [
        python_executable(config), "train_hf_dit4sr_all_lora_importance.py",
        *common_model_args(config), "--loss_mode", "official_flow",
        "--data_dir", str(path_value(entry, "train_dir")), "--output_dir", str(output),
        "--image_size", "256", "--max_images", str(max_images), "--sr_scale", "4",
        "--dtype", "bf16", "--target", "qv", "--rank", "8", "--alpha", "16",
        "--batch_size", "1", "--num_workers", "0", "--train_steps", str(steps),
        "--disable_profiling", "--train_noise_ratios", *[str(value) for value in NOISE],
        "--lr", "1e-5", "--grad_clip", "1.0", "--seed", str(seed),
        "--profile_seed", "2026", "--checkpoint_every", str(checkpoint_every),
        "--log_every", str(min(10, max(1, steps))), *local_only_args(config),
    ]
    if method == "all_lora":
        command += ["--lora_selection", "all"]
    elif method == "ours":
        selection = path_value(config.get("policy", {}), "selection_file")
        command += [
            "--lora_selection", "metadata", "--lora_block_budget", "8",
            "--lora_selection_file", str(selection),
            "--blockskip_schedule", *[f"{anchor}:{count}" for anchor, count in zip(NOISE, schedule)],
            "--blockskip_min_run", "1", "--blockskip_max_run", "24",
            "--blockskip_max_runs", "24", "--blockskip_importance_csv", str(importance),
            "--blockskip_importance_step", "0", "--protect_selected_lora_blocks",
            "--blockskip_protected_blocks", "transformer_blocks.18",
            "--residual_execution", "single_pass",
        ]
    else:
        raise ValueError(method)
    return command


def sr_command(
    config: dict[str, Any], entry: dict[str, Any], method: str, seed: int,
    adapter: Path, output: Path, max_images: int, inference_steps: int,
    include_baselines: bool,
) -> tuple[list[str], str]:
    label = f"{'All-LoRA' if method == 'all_lora' else 'Ours'}-S{seed}"
    command = [
        python_executable(config), "eval_hf_dit4sr_sr_metrics.py", *common_model_args(config),
        "--data_dir", str(path_value(entry, "eval_dir")),
        "--train_dir_for_overlap_check", str(path_value(entry, "train_dir")),
        "--output_dir", str(output), "--adapter", f"{label}={adapter}",
        "--merge_lora_for_eval", "--image_size", "256", "--max_images", str(max_images),
        "--sr_scale", "4", "--num_inference_steps", str(inference_steps),
        "--eval_seed", "4242", "--warmup_images", "1", "--crop_border", "4",
        "--color_fix", "adain", "--target", "qv", "--rank", "8", "--alpha", "16",
        "--dtype", "bf16", "--lpips", *local_only_args(config),
    ]
    if method == "ours":
        command.append("--allow_sparse_adapter")
    if not include_baselines:
        command.append("--skip_baselines")
    return command, label


def run_iqa_and_semantic(
    runner: Runner, config: dict[str, Any], entry: dict[str, Any], dataset_root: Path,
    sources: list[tuple[str, Path]], stages: set[str], max_images: int,
) -> None:
    source_args: list[str] = []
    for label, path in sources:
        source_args += ["--source", f"{label}={path}"]
    if "iqa" in stages:
        manifest = path_value(entry, "eval_manifest")
        hr_dir = path_value(entry, "hr_dir")
        output = dataset_root / "iqa"
        command = [
            python_executable(config, iqa=True), "eval_sr_iqa.py",
            "--eval_manifest", str(manifest), "--hr_dir", str(hr_dir), *source_args,
            "--output_dir", str(output), "--metrics", "lpips", "musiq", "maniqa",
            "clipiqa", "liqe", "--max_images", str(max_images), "--device", "cuda",
            "--log_every", "25",
        ]
        runner.run(f"{dataset_root.name}/iqa", command, expected=output / "iqa_metrics_summary.csv")
    if "semantic" in stages:
        checkpoint = path_value(entry, "classifier_checkpoint")
        manifest = path_value(entry, "eval_manifest")
        output = dataset_root / "semantic"
        command = [
            python_executable(config), "ucmerced_semantic_classifier.py", "eval",
            "--checkpoint", str(checkpoint), "--eval_manifest", str(manifest),
            *source_args, "--output_dir", str(output), "--batch_size", "64",
            "--image_size", "224", "--dtype", "bf16", "--num_workers", "2",
            "--seed", "2026",
        ]
        runner.run(
            f"{dataset_root.name}/semantic", command,
            expected=output / "semantic_metrics_summary.csv",
        )


def summarize_sr(output_root: Path) -> None:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for summary in output_root.glob("*/sr/*/seed*/sr_metrics_summary.csv"):
        dataset = summary.parts[-5]
        method = summary.parts[-3]
        with summary.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        wanted = "All-LoRA" if method == "all_lora" else "Ours"
        for row in rows:
            if row.get("method", "").startswith(wanted):
                groups.setdefault((dataset, wanted), []).append(row)
    records: list[dict[str, object]] = []
    for (dataset, method), rows in sorted(groups.items()):
        record: dict[str, object] = {"dataset": dataset, "method": method, "seeds": len(rows)}
        for key in ("mean_psnr", "mean_ssim", "mean_lpips", "mean_inference_time_s"):
            values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
            if values:
                record[f"{key}_mean"] = statistics.mean(values)
                record[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        records.append(record)
    if records:
        with (output_root / "sr_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def run_experiment(args: argparse.Namespace, config: dict[str, Any], quick: bool) -> None:
    mode = "quick" if quick else "formal"
    base_output = expand(config.get("runtime", {}).get("output_root", "outputs/reproduction")) / mode
    runner = Runner(base_output, args.dry_run, configured_environment(config))
    stages = set(args.stages)
    seeds = [42] if quick else args.seeds
    steps = args.steps if args.steps is not None else (10 if quick else 1000)
    train_images = args.train_images if args.train_images is not None else (8 if quick else 0)
    eval_images_override = args.eval_images if args.eval_images is not None else (2 if quick else None)
    inference_steps = args.inference_steps if args.inference_steps is not None else (4 if quick else 20)
    checkpoint_every = 0 if quick else 250
    policy_root = expand(args.policy_root) if args.policy_root else None

    for dataset in args.datasets:
        entry = dataset_config(config, dataset)
        schedule, importance = schedule_for(entry, dataset, policy_root)
        dataset_root = base_output / dataset
        sources: list[tuple[str, Path]] = []
        include_baselines = True
        for method in args.methods:
            for seed in seeds:
                train_output = dataset_root / "train" / method / f"seed{seed}"
                adapter = train_output / "lora_adapter.pt"
                if "train" in stages:
                    command = training_command(
                        config, entry, method, seed, train_output, steps,
                        train_images, importance, schedule, checkpoint_every,
                    )
                    runner.run(f"{dataset}/train/{method}/seed{seed}", command, expected=adapter)
                sr_output = dataset_root / "sr" / method / f"seed{seed}"
                label = f"{'All-LoRA' if method == 'all_lora' else 'Ours'}-S{seed}"
                if "sr" in stages:
                    eval_n = int(entry["num_eval"]) if eval_images_override is None else eval_images_override
                    command, label = sr_command(
                        config, entry, method, seed, adapter, sr_output, eval_n,
                        inference_steps, include_baselines,
                    )
                    runner.run(
                        f"{dataset}/sr/{method}/seed{seed}", command,
                        expected=sr_output / "sr_metrics_summary.csv",
                    )
                    include_baselines = False
                if stages & {"sr", "iqa", "semantic"}:
                    sources.append((label, sr_output / "images" / label))
        if sources and stages & {"iqa", "semantic"}:
            eval_n = int(entry["num_eval"]) if eval_images_override is None else eval_images_override
            run_iqa_and_semantic(runner, config, entry, dataset_root, sources, stages, eval_n)
    if not args.dry_run:
        summarize_sr(base_output)


def run_calibration(args: argparse.Namespace, config: dict[str, Any]) -> None:
    output_root = expand(args.output or config.get("runtime", {}).get("output_root", "outputs/reproduction")) / "calibration"
    runner = Runner(output_root, args.dry_run, configured_environment(config))
    policy = config.get("policy", {})
    selection = path_value(policy, "selection_file")
    costs = path_value(policy, "cost_file")
    for dataset in args.datasets:
        entry = dataset_config(config, dataset)
        target = output_root / dataset
        importance = path_value(entry, "importance_csv")
        if args.probe:
            probe = target / "probe"
            importance = probe / "lora_importance_evolution.csv"
            command = [
                python_executable(config), "train_hf_dit4sr_all_lora_importance.py",
                *common_model_args(config), "--loss_mode", "official_flow",
                "--data_dir", str(path_value(entry, "train_dir")), "--output_dir", str(probe),
                "--image_size", "256", "--max_images", str(args.max_images), "--sr_scale", "4",
                "--dtype", "bf16", "--target", "qv", "--rank", "8", "--alpha", "16",
                "--lora_selection", "all", "--train_steps", "0", "--profile_steps", "0",
                "--profile_batches", "5", "--profile_noise_ratios", *[str(v) for v in NOISE],
                "--batch_size", "1", "--num_workers", "0", "--seed", "42",
                "--profile_seed", "2026", *local_only_args(config),
            ]
            runner.run(f"{dataset}/calibration/probe", command, expected=importance)
        command = [
            python_executable(config), "scripts/calibrate_policy.py",
            "--importance", str(importance), "--selection", str(selection),
            "--costs", str(costs), "--output", str(target),
        ]
        if args.use_recorded_threshold:
            command += ["--threshold-override", str(entry["threshold"])]
        runner.run(f"{dataset}/calibration/compile", command, expected=target / "policy.json")


def add_experiment_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/paths.yaml")
    parser.add_argument("--datasets", nargs="+", choices=["ucm", "aid", "nwpu"], default=["ucm"])
    parser.add_argument("--methods", nargs="+", choices=["all_lora", "ours"], default=["all_lora", "ours"])
    parser.add_argument("--stages", nargs="+", choices=["train", "sr", "iqa", "semantic"], default=["train", "sr"])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--train-images", type=int, default=None)
    parser.add_argument("--eval-images", type=int, default=None)
    parser.add_argument("--inference-steps", type=int, default=None)
    parser.add_argument("--policy-root", default="", help="Use policies created by the calibrate subcommand.")
    parser.add_argument("--dry-run", action="store_true")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Validate environment and data paths.")
    check.add_argument("--config", default="configs/paths.yaml")
    check.add_argument("--datasets", nargs="+", choices=["ucm", "aid", "nwpu"], default=["ucm"])
    check.add_argument("--mode", choices=["quick", "formal"], default="quick")
    quick = sub.add_parser("quick", help="Run a small execution smoke test.")
    add_experiment_options(quick)
    formal = sub.add_parser("formal", help="Run the paper's three-seed protocol.")
    add_experiment_options(formal)
    formal.set_defaults(datasets=["ucm", "aid", "nwpu"])
    formal.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    calibrate = sub.add_parser("calibrate", help="Probe and compile a target-domain policy.")
    calibrate.add_argument("--config", default="configs/paths.yaml")
    calibrate.add_argument("--datasets", nargs="+", choices=["ucm", "aid", "nwpu"], default=["ucm"])
    calibrate.add_argument("--probe", action="store_true", help="Recompute target importance instead of using the compact released record.")
    calibrate.add_argument("--max-images", type=int, default=0)
    calibrate.add_argument("--use-recorded-threshold", action="store_true")
    calibrate.add_argument("--output", default="")
    calibrate.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    _, config = load_config(args.config)
    if args.command == "check":
        command = [
            python_executable(config), "scripts/check_environment.py", "--config", args.config,
            "--datasets", *args.datasets, "--mode", args.mode,
        ]
        raise SystemExit(subprocess.run(command, cwd=ROOT, env=configured_environment(config)).returncode)
    if args.command == "quick":
        run_experiment(args, config, quick=True)
    elif args.command == "formal":
        run_experiment(args, config, quick=False)
    elif args.command == "calibrate":
        run_calibration(args, config)


if __name__ == "__main__":
    main()
