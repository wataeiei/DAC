#!/usr/bin/env python3
"""Combine forward/reverse AID timing passes into the paper-facing result."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from profile_aid_device_benefit import aggregate, write_csv


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--reverse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    forward_protocol = json.loads((args.forward / "protocol.json").read_text())
    reverse_protocol = json.loads((args.reverse / "protocol.json").read_text())
    raw = []
    for pass_name, directory in (("forward", args.forward), ("reverse", args.reverse)):
        for row in read_csv(directory / "phase_breakdown_raw.csv"):
            row["measurement_pass"] = pass_name
            raw.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "phase_breakdown_raw.csv", raw)
    protocol = {
        **reverse_protocol,
        "status": "clean order-balanced CUDA measurement",
        "measurement_passes": [
            {"name": "forward", "directory": str(args.forward), "order": forward_protocol["measurement_order"]},
            {"name": "reverse", "directory": str(args.reverse), "order": reverse_protocol["measurement_order"]},
        ],
        "warmup_per_method_anchor_per_pass": forward_protocol["warmup_per_method_anchor"],
        "measured_repeats_per_method_anchor_per_pass": forward_protocol["measured_repeats_per_method_anchor"],
        "measured_repeats_per_method_anchor_combined": (
            int(forward_protocol["measured_repeats_per_method_anchor"])
            + int(reverse_protocol["measured_repeats_per_method_anchor"])
        ),
        "operator_traces": reverse_protocol.get("operator_traces", {}),
        "contamination_control": "Both passes started only after the prior GPU audit exited; a 120-s cool-down preceded the forward pass and 60 s separated the two passes.",
    }
    aggregate(raw, forward_protocol["noise_anchor_weighting"], args.output, protocol)
    print(args.output)


if __name__ == "__main__":
    main()
