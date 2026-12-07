#!/usr/bin/env python3
"""Relate calibration scores to the local error of identity-Jacobian bypass.

For each eligible frozen block and noise anchor, a standard backward pass
records the gradient entering and leaving the block.  With upstream gradient
v, these are J_b^T v and v, so their difference is exactly the local gradient
error introduced by replacing J_b with the identity.  The audit never changes
the forward graph and evaluates all blocks from the same paired backward pass.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

import adaptive_grad_blockskip as adaptive
import profile_dit_gradskip_compute as audit


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_scores(path: Path, step: int) -> dict[tuple[str, float], float]:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    result = {}
    for row in rows:
        if int(float(row["train_step"])) != step:
            continue
        score = row.get("normalized_grad_score", row.get("grad_score", ""))
        result[(row["block"], float(row["noise_ratio"]))] = float(score)
    if not result:
        raise SystemExit(f"No scores at train_step={step} in {path}")
    return result


def tensor_items(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensor_items(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensor_items(item)


def paired_residual_gradients(grad_input, grad_output):
    inputs = [value.detach().float().flatten() for value in tensor_items(grad_input) if value is not None]
    outputs = [value.detach().float().flatten() for value in tensor_items(grad_output) if value is not None]
    used = set()
    true_parts, identity_parts = [], []
    for input_grad in inputs:
        match = next(
            (
                index
                for index, output_grad in enumerate(outputs)
                if index not in used and output_grad.numel() == input_grad.numel()
            ),
            None,
        )
        if match is None:
            continue
        used.add(match)
        true_parts.append(input_grad)
        identity_parts.append(outputs[match])
    if not true_parts:
        return None
    return torch.cat(true_parts), torch.cat(identity_parts)


class GradientCapture:
    def __init__(self, controller, eligible):
        self.values = {}
        self._input_gradients = {}
        self._output_gradients = {}
        self.handles = []
        for block in eligible:
            module = controller.wrappers[block].block

            def forward_hook(_module, inputs, kwargs, output, name=block):
                ordered_inputs = list(tensor_items(inputs))
                if "hidden_states" in kwargs and torch.is_tensor(kwargs["hidden_states"]):
                    ordered_inputs.insert(0, kwargs["hidden_states"])
                input_tensors = [value for value in ordered_inputs if value.requires_grad]
                output_tensors = [value for value in tensor_items(output) if value.requires_grad]
                if not input_tensors or not output_tensors:
                    return
                # The residual stream is the first differentiable input.  Pair
                # it with the output tensor of identical shape, avoiding full
                # backward hooks that can conflict with in-place residual ops.
                input_tensor = input_tensors[0]
                output_tensor = next((value for value in output_tensors if value.shape == input_tensor.shape), None)
                if output_tensor is None:
                    return
                input_tensor.register_hook(lambda grad, n=name: self._input_gradients.__setitem__(n, grad.detach().float().flatten()))
                output_tensor.register_hook(lambda grad, n=name: self._output_gradients.__setitem__(n, grad.detach().float().flatten()))

            self.handles.append(module.register_forward_hook(forward_hook, with_kwargs=True))

    def reset(self):
        self.values.clear()
        self._input_gradients.clear()
        self._output_gradients.clear()

    def finalize(self):
        for name in self._input_gradients.keys() & self._output_gradients.keys():
            self.values[name] = (self._input_gradients[name], self._output_gradients[name])

    def close(self):
        for handle in self.handles:
            handle.remove()


def metrics(true_gradient: torch.Tensor, identity_gradient: torch.Tensor) -> dict:
    true_norm = torch.linalg.vector_norm(true_gradient)
    identity_norm = torch.linalg.vector_norm(identity_gradient)
    difference = torch.linalg.vector_norm(true_gradient - identity_gradient)
    denominator = true_norm * identity_norm
    cosine = float(torch.dot(true_gradient, identity_gradient) / denominator) if float(denominator) else math.nan
    return {
        "input_gradient_cosine": cosine,
        "relative_input_gradient_error": float(difference / true_norm) if float(true_norm) else math.nan,
        "identity_to_true_norm_ratio": float(identity_norm / true_norm) if float(true_norm) else math.nan,
        "true_input_gradient_norm": float(true_norm),
        "identity_gradient_norm": float(identity_norm),
        "matched_gradient_elements": int(true_gradient.numel()),
    }


def safe_correlation(x, y, function):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return math.nan, math.nan
    result = function(x, y)
    coefficient = getattr(result, "statistic", getattr(result, "correlation", result[0]))
    p_value = getattr(result, "pvalue", result[1])
    return float(coefficient), float(p_value)


def aggregate(rows: list[dict], output: Path) -> None:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["block"], row["noise_ratio"])].append(row)
    summary = []
    for (block, noise), values in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0])):
        result = {
            "block": block,
            "block_index": values[0]["block_index"],
            "noise_ratio": noise,
            "importance_score": values[0]["importance_score"],
            "num_batches": len(values),
        }
        for key in (
            "input_gradient_cosine",
            "relative_input_gradient_error",
            "identity_to_true_norm_ratio",
            "true_input_gradient_norm",
        ):
            numbers = [float(row[key]) for row in values if math.isfinite(float(row[key]))]
            result[f"mean_{key}"] = statistics.mean(numbers) if numbers else math.nan
            result[f"sample_std_{key}"] = statistics.stdev(numbers) if len(numbers) > 1 else 0.0
        summary.append(result)
    write_csv(output / "score_jacobian_per_block_noise.csv", summary)

    correlations = []
    scopes = [("all", summary)] + [
        (f"sigma={noise:g}", [row for row in summary if row["noise_ratio"] == noise])
        for noise in sorted({row["noise_ratio"] for row in summary})
    ]
    for scope, values in scopes:
        score = [float(row["importance_score"]) for row in values]
        error = [float(row["mean_relative_input_gradient_error"]) for row in values]
        cosine = [float(row["mean_input_gradient_cosine"]) for row in values]
        for target, target_values in (("relative_error", error), ("cosine", cosine)):
            for test, fn in (("spearman", spearmanr), ("kendall", kendalltau)):
                coefficient, p_value = safe_correlation(score, target_values, fn)
                correlations.append(
                    {
                        "scope": scope,
                        "target": target,
                        "test": test,
                        "coefficient": coefficient,
                        "p_value": p_value,
                        "num_block_conditions": len(values),
                    }
                )
    write_csv(output / "score_jacobian_correlations.csv", correlations)

    # Compare transparent block-selection heuristics using the same local
    # Jacobian-error measurements.  These are set-level proxies (mean marginal
    # error), not substitutes for a joint multi-block backward audit.
    strategy_rows = []
    rng = np.random.default_rng(2026)
    for noise in sorted({row["noise_ratio"] for row in summary}):
        values = [row for row in summary if row["noise_ratio"] == noise]
        values.sort(key=lambda row: int(row["block_index"]))
        budget = min(8, len(values))
        by_score = sorted(values, key=lambda row: (float(row["importance_score"]), int(row["block_index"])))
        by_error = sorted(values, key=lambda row: (float(row["mean_relative_input_gradient_error"]), int(row["block_index"])))
        uniform_indices = np.linspace(0, len(values) - 1, budget).round().astype(int).tolist()
        strategies = {
            "Proposed-low-score": by_score[:budget],
            "High-score-control": by_score[-budget:],
            "Uniform": [values[index] for index in uniform_indices],
            "Shallow": values[:budget],
            "Deep": values[-budget:],
            "Oracle-low-error": by_error[:budget],
        }
        random_error, random_cosine = [], []
        for _ in range(1000):
            indices = rng.choice(len(values), size=budget, replace=False)
            chosen = [values[int(index)] for index in indices]
            random_error.append(statistics.mean(float(row["mean_relative_input_gradient_error"]) for row in chosen))
            random_cosine.append(statistics.mean(float(row["mean_input_gradient_cosine"]) for row in chosen))
        for name, selected in strategies.items():
            strategy_rows.append({
                "noise_ratio": noise,
                "strategy": name,
                "budget": budget,
                "blocks": ";".join(row["block"] for row in selected),
                "mean_marginal_relative_error": statistics.mean(float(row["mean_relative_input_gradient_error"]) for row in selected),
                "mean_marginal_cosine": statistics.mean(float(row["mean_input_gradient_cosine"]) for row in selected),
                "random_reference_std_error": "",
                "interpretation": "mean of single-block local metrics",
            })
        strategy_rows.append({
            "noise_ratio": noise,
            "strategy": "Random-1000",
            "budget": budget,
            "blocks": "",
            "mean_marginal_relative_error": statistics.mean(random_error),
            "mean_marginal_cosine": statistics.mean(random_cosine),
            "random_reference_std_error": statistics.stdev(random_error),
            "interpretation": "mean over 1000 uniformly sampled block sets",
        })
    write_csv(output / "selection_heuristic_comparison.csv", strategy_rows)

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
        cmap = plt.get_cmap("viridis")
        noises = sorted({row["noise_ratio"] for row in summary})
        for index, noise in enumerate(noises):
            values = [row for row in summary if row["noise_ratio"] == noise]
            color = cmap(index / max(len(noises) - 1, 1))
            axes[0].scatter(
                [row["importance_score"] for row in values],
                [row["mean_relative_input_gradient_error"] for row in values],
                s=18, alpha=0.8, color=color, label=fr"$\sigma={noise:g}$",
            )
            axes[1].scatter(
                [row["importance_score"] for row in values],
                [row["mean_input_gradient_cosine"] for row in values],
                s=18, alpha=0.8, color=color,
            )
        axes[0].set_ylabel("Relative local gradient error")
        axes[1].set_ylabel("Local gradient cosine")
        for axis in axes:
            axis.set_xlabel("Calibration importance score")
            axis.grid(alpha=0.2)
        axes[0].legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(output / "score_vs_jacobian_error.pdf")
        fig.savefig(output / "score_vs_jacobian_error.png", dpi=300)
        plt.close(fig)
    except ImportError:
        pass


def ranking_stability(score_csv: Path, output: Path, top_k: int) -> None:
    rows = list(csv.DictReader(score_csv.open(newline="", encoding="utf-8")))
    steps = sorted({int(float(row["train_step"])) for row in rows})
    if len(steps) < 2:
        return
    first = steps[0]
    records = []
    for noise in sorted({float(row["noise_ratio"]) for row in rows}):
        rankings = {}
        for step in steps:
            values = [
                row for row in rows
                if int(float(row["train_step"])) == step
                and math.isclose(float(row["noise_ratio"]), noise)
            ]
            values.sort(key=lambda row: (-float(row["normalized_grad_score"]), int(row["block_index"])))
            rankings[step] = values
        blocks = [row["block"] for row in rankings[first]]
        top_first = {row["block"] for row in rankings[first][:top_k]}
        for comparison_step in steps[1:]:
            comparison_rank = {row["block"]: index for index, row in enumerate(rankings[comparison_step])}
            tau, p_value = safe_correlation(
                list(range(len(blocks))), [comparison_rank[block] for block in blocks], kendalltau
            )
            top_comparison = {row["block"] for row in rankings[comparison_step][:top_k]}
            records.append(
                {
                    "noise_ratio": noise,
                    "first_step": first,
                    "comparison_step": comparison_step,
                    "kendall_tau": tau,
                    "kendall_p": p_value,
                    "topk": top_k,
                    "topk_overlap": len(top_first & top_comparison),
                    "topk_jaccard": len(top_first & top_comparison) / len(top_first | top_comparison),
                }
            )
    write_csv(output / "importance_ranking_stability.csv", records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", default="outputs/fig3_dit4sr_ucm_threshold_bypass_1000_seed42")
    parser.add_argument("--data_dir", default="data/ucmerced/train_hr")
    parser.add_argument("--importance_csv", default="outputs/dit4sr_q_ucm_all_lora_1000_seed42/lora_importance_evolution.csv")
    parser.add_argument("--importance_step", type=int, default=0)
    parser.add_argument("--output_dir", default="paper_results/score_jacobian_audit")
    parser.add_argument("--probe_batches", type=int, default=5)
    parser.add_argument("--noise_ratios", nargs="+", type=float, default=[0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
    parser.add_argument("--protected_block", action="append", default=[])
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    load_args = argparse.Namespace(
        model="dit4sr", run_dir=str(run_dir), adapter_path="",
        data_dir=args.data_dir, batch_size=1, num_workers=0,
        local_files_only=args.local_files_only, config_path="", ckpt_path="",
        autoencoder_ckpt="",
    )
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    model, controller, loader, loss_fn, candidates, selected, keepalive = audit.load_experiment(load_args, metadata, device)
    selected_set = set(selected) | set(args.protected_block)
    eligible = [block for block in candidates if block not in selected_set]
    scores = read_scores(Path(args.importance_csv), args.importance_step)
    capture = GradientCapture(controller, eligible)
    batches = []
    for _ in range(args.probe_batches):
        batches.append(next(loader))
    rows = []
    try:
        for noise_index, noise in enumerate(args.noise_ratios):
            for batch_index, batch in enumerate(batches):
                capture.reset()
                controller.configure([])
                controller.set_mode("full")
                audit.clear_grads(model)
                torch.manual_seed(args.seed + 10000 * noise_index + batch_index)
                torch.cuda.manual_seed_all(args.seed + 10000 * noise_index + batch_index)
                loss = loss_fn(batch, noise)
                loss.backward()
                torch.cuda.synchronize()
                capture.finalize()
                for block in eligible:
                    if block not in capture.values:
                        continue
                    true_gradient, identity_gradient = capture.values[block]
                    rows.append(
                        {
                            "noise_ratio": noise,
                            "batch_index": batch_index,
                            "block": block,
                            "block_index": candidates.index(block),
                            "importance_score": scores[(block, noise)],
                            "loss": float(loss.detach().cpu()),
                            **metrics(true_gradient, identity_gradient),
                        }
                    )
                print(f"sigma={noise:g} batch={batch_index}: captured {len(capture.values)}/{len(eligible)} eligible blocks", flush=True)
    finally:
        capture.close()
    output = Path(args.output_dir)
    write_csv(output / "score_jacobian_per_batch.csv", rows)
    aggregate(rows, output)
    ranking_stability(Path(args.importance_csv), output, top_k=len(selected))
    protocol = {
        "definition": "For the same upstream gradient v, compare the full block input gradient J_b^T v with the identity-bypass gradient v.",
        "run_dir": str(run_dir),
        "importance_csv": args.importance_csv,
        "importance_step": args.importance_step,
        "eligible_blocks": eligible,
        "protected_blocks": sorted(selected_set),
        "probe_batches": args.probe_batches,
        "noise_ratios": args.noise_ratios,
        "seed": args.seed,
        "forward_modified": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    del model, controller, loader, loss_fn, keepalive
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
