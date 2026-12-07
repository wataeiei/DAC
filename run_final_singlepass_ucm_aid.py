#!/usr/bin/env python3
"""Run the frozen UCM/AID policies with the final single-pass implementation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import run_ucm_aid_conservative_ours as base


OUTPUTS = {
    "UCM": (
        Path("outputs/dit4sr_ucm_final_singlepass_train_20261101"),
        Path("outputs/dit4sr_ucm_final_singlepass_eval419_20261101"),
        Path("outputs/dit4sr_ucm_final_singlepass_comparison_20261101"),
    ),
    "AID": (
        Path("outputs/dit4sr_aid_final_singlepass_train_20261101"),
        Path("outputs/dit4sr_aid_final_singlepass_eval420_20261101"),
        Path("outputs/dit4sr_aid_final_singlepass_comparison_20261101"),
    ),
}


_original_train_command = base.train_command


def single_pass_train_command(cfg: base.Config, seed: int, output: Path) -> list[str]:
    command = _original_train_command(cfg, seed, output)
    command.extend(["--residual_execution", "single_pass"])
    return command


def main() -> None:
    base.train_command = single_pass_train_command
    configs = tuple(
        replace(
            cfg,
            train_root=OUTPUTS[cfg.key][0],
            eval_root=OUTPUTS[cfg.key][1],
            result_root=OUTPUTS[cfg.key][2],
        )
        for cfg in base.CONFIGS
    )
    for cfg in configs:
        for required in (
            cfg.train_dir,
            cfg.eval_dir,
            cfg.manifest,
            cfg.hr_dir,
            cfg.classifier,
            cfg.importance,
            base.SELECTION,
        ):
            if not required.exists():
                raise SystemExit(f"Missing required input for {cfg.key}: {required}")
        print(f"=== {cfg.key}: final single-pass policy ===", flush=True)
        base.train(cfg)
        base.evaluate_sr(cfg)
        base.post_eval(cfg)
    print("UCM and AID final single-pass experiments complete.", flush=True)


if __name__ == "__main__":
    main()
