#!/usr/bin/env python3
"""Run fair Base, All-LoRA, and GradSkip-LoRA experiments on Inf-DiT.

The official Inf-DiT model is kept frozen.  LoRA is applied to the Q and V
thirds of every selected fused QKV projection.  ``ours`` additionally uses
gradient profiling to choose eight blocks and the noise-aware backward-only
block bypass implemented in third_party/Inf-DiT/dit/model.py.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
INFDIT_ROOT = ROOT / "third_party" / "Inf-DiT"
if str(INFDIT_ROOT) not in sys.path:
    sys.path.insert(0, str(INFDIT_ROOT))
os.environ.setdefault("INFDIT_OPENCLIP_FROM_CHECKPOINT", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

from sat import get_args as get_sat_args  # noqa: E402
from sat.model.base_model import get_model  # noqa: E402
from dit.model import DiffusionEngine  # noqa: E402

from adaptive_grad_blockskip import select_low_score_runs  # noqa: E402


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
NOISE_ANCHORS = (0.05, 0.20, 0.40, 0.60, 0.80, 0.95)
SKIP_COUNTS = {0.05: 8, 0.20: 4, 0.40: 4, 0.60: 4, 0.80: 6, 0.95: 8}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", required=True, choices=("inspect", "profile", "train", "generate"))
    parser.add_argument("--method", choices=("base", "all", "ours"), default="base")
    parser.add_argument("--checkpoint", type=Path, default=INFDIT_ROOT / "ckpt" / "mp_rank_00_model_states.pt")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--selection", type=Path, default=ROOT / "outputs" / "infdit_ucm" / "profile" / "selection.json")
    parser.add_argument(
        "--bypass-policy",
        type=Path,
        default=None,
        help="Exact noise-conditioned masks from the frozen global-threshold policy.",
    )
    parser.add_argument("--train-dir", type=Path, default=ROOT / "data" / "ucmerced" / "train_hr")
    parser.add_argument("--eval-manifest", type=Path, default=ROOT / "data" / "ucmerced" / "val_eval_manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "infdit_ucm")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-sampling-steps", type=int, default=20)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--profile-images-per-anchor", type=int, default=1)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_args(image_size: int, seed: int) -> argparse.Namespace:
    """Build the same SAT argument set used by the official inference script."""
    specific_parser = argparse.ArgumentParser(add_help=False)
    specific_parser = DiffusionEngine.add_model_specific_args(specific_parser)
    fixed = [
        "--mode", "inference",
        "--image-size", str(image_size),
        "--image-block-size", "128",
        "--input-time", "adaln",
        "--nogate", "--no-crossmask", "--bf16",
        "--num-layers", "28",
        "--vocab-size", "1",
        "--hidden-size", "1280",
        "--num-attention-heads", "16",
        "--hidden-dropout", "0.0",
        "--attention-dropout", "0.0",
        "--in-channels", "6",
        "--out-channels", "3",
        "--cross-attn-hidden-size", "640",
        "--patch-size", "4",
        "--config-path", str(INFDIT_ROOT / "configs" / "text2image-sr.yaml"),
        "--max-sequence-length", "256",
        "--layernorm-epsilon", "1e-6",
        "--layernorm-order", "pre",
        "--model-parallel-size", "1",
        "--tokenizer-type", "fake",
        "--random-position", "--qk-ln", "--image-condition",
        "--vector-dim", "768", "--re-position", "--cross-lr",
        "--seed", str(seed),
    ]
    known, remaining = specific_parser.parse_known_args(fixed)
    base = get_sat_args(remaining)
    return argparse.Namespace(**vars(base), **vars(known))


def build_model(checkpoint: Path, image_size: int, seed: int) -> tuple[nn.Module, dict]:
    if not torch.cuda.is_available():
        raise SystemExit("Inf-DiT requires a CUDA GPU; CUDA is not available in this process")
    if not checkpoint.is_file():
        raise SystemExit(f"Official checkpoint not found: {checkpoint}")
    # The official weights contain rotary caches created for 512px. Runtime
    # forward/sample position IDs are dynamic, so UCM can still use 256px.
    args = model_args(512, seed)
    net = get_model(args, DiffusionEngine)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["module"] if isinstance(payload, dict) and "module" in payload else payload
    incompatible = net.load_state_dict(state, strict=False)
    del payload, state
    gc.collect()
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    report = {
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "parameter_count": sum(parameter.numel() for parameter in net.parameters()),
    }
    return net, report


class QVLoRA(nn.Module):
    """LoRA update for the Q and V thirds of a frozen fused QKV module."""

    def __init__(self, base: nn.Module, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        in_features = int(base.input_size)
        output_features = int(base.output_size_per_partition)
        if output_features % 3:
            raise ValueError(f"Fused QKV output is not divisible by three: {output_features}")
        self.third = output_features // 3
        device = base.weight.device
        self.lora_down = nn.Parameter(torch.empty(self.rank, in_features, dtype=torch.float32, device=device))
        self.lora_up_q = nn.Parameter(torch.zeros(self.third, self.rank, dtype=torch.float32, device=device))
        self.lora_up_v = nn.Parameter(torch.zeros(self.third, self.rank, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        fused = self.base(inputs)
        low_rank = F.linear(inputs.float(), self.lora_down)
        delta_q = F.linear(low_rank, self.lora_up_q) * self.scaling
        delta_v = F.linear(low_rank, self.lora_up_v) * self.scaling
        q, k, v = fused.split(self.third, dim=-1)
        return torch.cat((q + delta_q.to(q.dtype), k, v + delta_v.to(v.dtype)), dim=-1)


def inject_lora(net: nn.Module, blocks: list[int], rank: int, alpha: float) -> dict[int, QVLoRA]:
    wrappers = {}
    for index in blocks:
        attention = net.transformer.layers[index].attention
        if isinstance(attention.query_key_value, QVLoRA):
            wrapper = attention.query_key_value
        else:
            wrapper = QVLoRA(attention.query_key_value, rank, alpha)
            attention.query_key_value = wrapper
        wrappers[index] = wrapper
    return wrappers


def adapter_state(wrappers: dict[int, QVLoRA]) -> dict[str, torch.Tensor]:
    state = {}
    for index, wrapper in wrappers.items():
        state[f"blocks.{index}.lora_down"] = wrapper.lora_down.detach().cpu()
        state[f"blocks.{index}.lora_up_q"] = wrapper.lora_up_q.detach().cpu()
        state[f"blocks.{index}.lora_up_v"] = wrapper.lora_up_v.detach().cpu()
    return state


def load_adapter(net: nn.Module, path: Path) -> tuple[dict[int, QVLoRA], dict]:
    if not path or not path.is_file():
        raise SystemExit(f"Adapter not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    blocks = [int(value) for value in metadata["blocks"]]
    wrappers = inject_lora(net, blocks, int(metadata["rank"]), float(metadata["alpha"]))
    state = payload["state_dict"]
    with torch.no_grad():
        for index, wrapper in wrappers.items():
            wrapper.lora_down.copy_(state[f"blocks.{index}.lora_down"])
            wrapper.lora_up_q.copy_(state[f"blocks.{index}.lora_up_q"])
            wrapper.lora_up_v.copy_(state[f"blocks.{index}.lora_up_v"])
    return wrappers, metadata


def image_to_tensor(path: Path, size: int) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(127.5).sub_(1.0)


class ImageFolderDataset(Dataset):
    def __init__(self, root: Path, image_size: int):
        self.paths = sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
        if not self.paths:
            raise SystemExit(f"No images found under {root}")
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return image_to_tensor(self.paths[index], self.image_size)


def sr_triplet(hr: torch.Tensor, scale: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hr = hr.cuda(non_blocking=True).to(dtype)
    lr = F.interpolate(hr, scale_factor=1.0 / scale, mode="bicubic", align_corners=False, antialias=True)
    concat = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False, antialias=True)
    return concat.clamp(-1, 1), lr.clamp(-1, 1), hr


def exact_loss(net: nn.Module, triplet, sigmas: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    concat, lr, hr = triplet
    if sigmas is None:
        sigmas = net.loss_func.sigma_sampler(hr.shape[0]).to(device=hr.device, dtype=hr.dtype)
    noise = torch.randn_like(hr)
    noised = hr + noise * sigmas.view(-1, 1, 1, 1)
    kwargs = {}
    if net.image_encoder:
        kwargs["vector"] = net.image_encoder(lr)
    prediction = net(images=noised, sigmas=sigmas, concat_lr_imgs=concat, lr_imgs=lr, **kwargs)
    weights = net.loss_func.weighting(sigmas).view(-1, 1, 1, 1)
    loss = ((weights * (prediction - hr).square()).reshape(hr.shape[0], -1).mean(dim=1)).mean()
    return loss, sigmas


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_profile_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_bypass_policy(path: Path) -> dict[float, list[int]]:
    rows = read_profile_csv(path)
    if not rows or not {"noise_ratio", "skip_blocks"}.issubset(rows[0]):
        raise SystemExit(f"Invalid bypass policy: {path}")
    policy = {}
    for row in rows:
        anchor = float(row["noise_ratio"])
        blocks = [
            int(value.rsplit(".", 1)[1])
            for value in str(row["skip_blocks"]).split(";") if value.strip()
        ]
        expected = row.get("bypass_budget", "")
        if expected != "" and int(float(expected)) != len(blocks):
            raise SystemExit(f"Bypass count mismatch at noise={anchor:g}")
        policy[anchor] = blocks
    if set(policy) != set(NOISE_ANCHORS):
        raise SystemExit(f"Bypass anchors do not match: {sorted(policy)}")
    return policy


def nearest_anchor(ratio: float) -> float:
    return min(NOISE_ANCHORS, key=lambda value: abs(value - ratio))


def set_gradskip(
    net: nn.Module, rows: list[dict] | None, selected_blocks: list[int],
    sigmas: torch.Tensor, exact_policy: dict[float, list[int]] | None = None,
) -> list[int]:
    ratio = float((sigmas.float() / (1.0 + sigmas.float())).mean().item())
    anchor = nearest_anchor(ratio)
    if exact_policy is not None:
        indices = list(exact_policy[anchor])
        overlap = set(indices) & set(selected_blocks)
        if overlap:
            raise RuntimeError(f"Frozen policy bypasses LoRA blocks: {sorted(overlap)}")
    else:
        protected = [f"transformer.layers.{index}" for index in selected_blocks]
        chosen = select_low_score_runs(
            rows,
            train_step=0,
            noise_ratio=anchor,
            skip_count=SKIP_COUNTS[anchor],
            min_run=2,
            max_run=4,
            max_runs=3,
            excluded_blocks=protected,
        )
        indices = [int(name.rsplit(".", 1)[1]) for name in chosen]
    net.mixins["adaln_layer"]._gradskip_layers = set(indices)
    return indices


def profile(args: argparse.Namespace) -> None:
    output = args.output_dir / "profile"
    output.mkdir(parents=True, exist_ok=True)
    net, load_report = build_model(args.checkpoint, args.image_size, args.seed)
    wrappers = inject_lora(net, list(range(28)), args.rank, args.alpha)
    dataset = ImageFolderDataset(args.train_dir, args.image_size)
    rows = []
    dtype = torch.bfloat16
    for anchor_index, ratio in enumerate(NOISE_ANCHORS):
        totals = {index: 0.0 for index in wrappers}
        for offset in range(args.profile_images_per_anchor):
            image = dataset[(anchor_index * args.profile_images_per_anchor + offset) % len(dataset)].unsqueeze(0)
            triplet = sr_triplet(image, args.scale, dtype)
            sigma_value = ratio / (1.0 - ratio)
            sigma = torch.full((1,), sigma_value, device="cuda", dtype=dtype)
            net.zero_grad(set_to_none=True)
            loss, _ = exact_loss(net, triplet, sigma)
            loss.backward()
            for index, wrapper in wrappers.items():
                score = wrapper.lora_up_q.grad.float().norm().item() + wrapper.lora_up_v.grad.float().norm().item()
                totals[index] += score
        maximum = max(totals.values()) or 1.0
        for index in range(28):
            raw = totals[index] / args.profile_images_per_anchor
            rows.append({
                "train_step": 0,
                "noise_ratio": ratio,
                "block_index": index,
                "block": f"transformer.layers.{index}",
                "grad_score": raw,
                "normalized_grad_score": raw / maximum,
            })
        print(f"profile anchor={ratio:.2f} loss={loss.item():.6f}", flush=True)
    aggregates = {
        index: float(np.mean([float(row["normalized_grad_score"]) for row in rows if int(row["block_index"]) == index]))
        for index in range(28)
    }
    selected = sorted(sorted(aggregates, key=aggregates.get, reverse=True)[: args.top_k])
    write_csv(output / "importance.csv", rows)
    selection = {
        "method": "GradSkip-LoRA",
        "blocks": selected,
        "top_k": args.top_k,
        "rank": args.rank,
        "alpha": args.alpha,
        "noise_anchors": list(NOISE_ANCHORS),
        "aggregate_scores": {str(key): value for key, value in aggregates.items()},
        "importance_csv": str((output / "importance.csv").resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "load_report": load_report,
    }
    args.selection.parent.mkdir(parents=True, exist_ok=True)
    args.selection.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"selected Top-{args.top_k} blocks: {selected}", flush=True)


def train(args: argparse.Namespace) -> None:
    if args.method not in {"all", "ours"}:
        raise SystemExit("--action train requires --method all or --method ours")
    net, load_report = build_model(args.checkpoint, args.image_size, args.seed)
    profile_rows = None
    exact_policy = None
    if args.method == "all":
        blocks = list(range(28))
    else:
        if not args.selection.is_file():
            raise SystemExit(f"Run --action profile first; selection missing: {args.selection}")
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        raw_blocks = selection.get("blocks", selection.get("selected_lora_blocks", selection.get("selected_blocks")))
        if not raw_blocks:
            raise SystemExit(f"Selection contains no blocks: {args.selection}")
        blocks = [int(str(value).rsplit(".", 1)[-1]) for value in raw_blocks]
        profile_rows = read_profile_csv(Path(selection["importance_csv"]))
        if args.bypass_policy is not None:
            exact_policy = read_bypass_policy(args.bypass_policy)
    wrappers = inject_lora(net, blocks, args.rank, args.alpha)
    trainable = [parameter for wrapper in wrappers.values() for parameter in (wrapper.lora_down, wrapper.lora_up_q, wrapper.lora_up_v)]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    dataset = ImageFolderDataset(args.train_dir, args.image_size)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True, generator=generator)
    iterator = iter(loader)
    output = args.output_dir / args.method
    output.mkdir(parents=True, exist_ok=True)
    logs = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps + 1):
        try:
            hr = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            hr = next(iterator)
        triplet = sr_triplet(hr, args.scale, torch.bfloat16)
        sigmas = net.loss_func.sigma_sampler(hr.shape[0]).to(device="cuda", dtype=torch.bfloat16)
        skipped = []
        if args.method == "ours":
            skipped = set_gradskip(net, profile_rows, blocks, sigmas, exact_policy)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = exact_loss(net, triplet, sigmas)
        loss.backward()
        optimizer.step()
        elapsed = time.perf_counter() - started
        logs.append({
            "step": step,
            "loss": float(loss.item()),
            "sigma": float(sigmas.float().mean().item()),
            "noise_ratio": float((sigmas.float() / (1 + sigmas.float())).mean().item()),
            "skipped_blocks": " ".join(map(str, skipped)),
            "elapsed_seconds": elapsed,
            "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        })
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            write_csv(output / "train_log.csv", logs)
            print(f"{args.method} step={step}/{args.steps} loss={loss.item():.6f} elapsed={elapsed:.1f}s", flush=True)
    metadata = {
        "method": "All-LoRA" if args.method == "all" else "GradSkip-LoRA",
        "blocks": blocks,
        "rank": args.rank,
        "alpha": args.alpha,
        "steps": args.steps,
        "learning_rate": args.lr,
        "seed": args.seed,
        "image_size": args.image_size,
        "scale": args.scale,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "train_seconds": time.perf_counter() - started,
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "checkpoint": str(args.checkpoint.resolve()),
        "load_report": load_report,
        "selection": str(args.selection) if args.method == "ours" else None,
        "bypass_policy": str(args.bypass_policy) if args.bypass_policy else None,
    }
    adapter_path = output / "adapter.pt"
    torch.save({"metadata": metadata, "state_dict": adapter_state(wrappers)}, adapter_path)
    metadata["adapter_bytes"] = adapter_path.stat().st_size
    (output / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


def manifest_rows(path: Path, max_images: int) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("exclude_from_eval", "").lower() != "true"]
    return rows[:max_images] if max_images > 0 else rows


def generate(args: argparse.Namespace) -> None:
    net, load_report = build_model(args.checkpoint, args.image_size, args.seed)
    adapter_metadata = None
    if args.method != "base":
        _, adapter_metadata = load_adapter(net, args.adapter)
    output = args.output_dir / args.method / "images"
    output.mkdir(parents=True, exist_ok=True)
    rows = manifest_rows(args.eval_manifest, args.max_images)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    completed = 0
    for batch_start in range(0, len(rows), args.batch_size):
        batch_rows = rows[batch_start : batch_start + args.batch_size]
        if all((output / row["filename"]).is_file() for row in batch_rows):
            completed += len(batch_rows)
            print(f"{args.method} already complete {completed}/{len(rows)}", flush=True)
            continue
        hr = torch.stack([
            image_to_tensor(ROOT / row["relative_path"], args.image_size)
            for row in batch_rows
        ])
        concat, lr, _ = sr_triplet(hr, args.scale, torch.bfloat16)
        # The exact same ordered batches and seeds are used by all methods.
        torch.manual_seed(args.seed + int(batch_rows[0]["split_position"]))
        with torch.inference_mode():
            sample = net.sample(
                shape=concat.shape,
                images=concat,
                lr_imgs=lr,
                dtype=torch.bfloat16,
                device=torch.device("cuda"),
                init_noise=True,
                num_steps=args.num_sampling_steps,
            )
        arrays = ((sample.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        for row, array in zip(batch_rows, arrays):
            Image.fromarray(array, mode="RGB").save(output / row["filename"])
        completed += len(batch_rows)
        print(f"{args.method} generated {completed}/{len(rows)} (batch={len(batch_rows)})", flush=True)
    summary = {
        "method": args.method,
        "num_images": len(rows),
        "sampling_steps": args.num_sampling_steps,
        "batch_size": args.batch_size,
        "seconds": time.perf_counter() - started,
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "load_report": load_report,
        "adapter_metadata": adapter_metadata,
    }
    (args.output_dir / args.method / "generation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def inspect(args: argparse.Namespace) -> None:
    net, report = build_model(args.checkpoint, args.image_size, args.seed)
    details = {
        **report,
        "layers": len(net.transformer.layers),
        "qkv_shapes": [list(layer.attention.query_key_value.weight.shape) for layer in net.transformer.layers],
        "dtype": str(next(net.parameters()).dtype),
    }
    print(json.dumps(details, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    if args.action == "inspect":
        inspect(args)
    elif args.action == "profile":
        profile(args)
    elif args.action == "train":
        train(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
