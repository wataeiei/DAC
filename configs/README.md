# Configuration assets

`paths.example.yaml` is the only file a new user needs to copy and edit. Local
`configs/paths.yaml` files are ignored by Git.

The `dit4sr/` directory contains the compact assets used by the final policy:

- `selection_top8.json`: reusable eight-block LoRA placement selected on the
  UCM adaptation split during offline development;
- `importance_{ucm,aid,nwpu}.csv`: step-zero, six-anchor target-training probes;
- `block_backward_costs.csv`: DiT4SR block backward-cost profile measured once
  on the target device;
- `reference_policy.json`: exact thresholds and schedules frozen for the paper;
- `frozen_strategy_protocol.json`: policy rules and cost boundaries.

The compact importance CSVs reproduce the selected masks and bypass counts.
Because several adjacent thresholds can produce exactly the same masks, a fresh
scan may return a different endpoint of an equivalent threshold interval. Use
`--use-recorded-threshold` when an exact audit of the paper configuration is
required.
