#!/usr/bin/env python3
"""Run the frozen NWPU policy with the final single-pass implementation."""

from __future__ import annotations

from pathlib import Path

import run_nwpu2520_maxb8_ours_pipeline as base


_original_train_command = base.train_command


def single_pass_train_command(seed: int, output: Path) -> list[str]:
    command = _original_train_command(seed, output)
    command.extend(["--residual_execution", "single_pass"])
    return command


def main() -> None:
    base.TRAIN = Path("outputs/dit4sr_nwpu_final_singlepass_train_20261101")
    base.EVAL = Path("outputs/dit4sr_nwpu_final_singlepass_test420_20261101")
    base.RESULT = Path("outputs/dit4sr_nwpu_final_singlepass_comparison_20261101")
    base.train_command = single_pass_train_command
    for required in (
        base.DATA / "train_hr",
        base.DATA / "test_hr",
        base.SELECTION,
        base.CLASSIFIER,
        base.IMPORTANCE,
    ):
        if not required.exists():
            raise SystemExit(f"Missing required input: {required}")
    base.train()
    base.evaluate_sr()
    base.post_eval()
    print("NWPU final single-pass experiments complete.", flush=True)


if __name__ == "__main__":
    main()
