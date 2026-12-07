#!/usr/bin/env python3
"""Run all finalized single-pass main experiments sequentially."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = os.environ.get("DAC_PYTHON", sys.executable)


def run(script: str) -> None:
    env = dict(
        os.environ,
        HF_HOME=os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    subprocess.run([PYTHON, script], cwd=ROOT, env=env, check=True)


def main() -> None:
    run("run_final_singlepass_ucm_aid.py")
    run("run_final_singlepass_nwpu.py")
    print("All final single-pass main experiments complete.", flush=True)


if __name__ == "__main__":
    main()
