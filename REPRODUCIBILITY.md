# Reproducing the final experiments

This document maps the final paper measurements to the checked-in code. It
does not redistribute datasets or pretrained weights.

For a clean clone, begin with [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md).
It provides the editable path configuration, environment checker, quick run,
formal three-seed commands, expected values, and troubleshooting. The commands
below are the lower-level experiment map.

## 1. Prepare target splits

- UCM: `prepare_ucmerced_split.py` and `build_ucmerced_split_manifest.py`
- AID: `build_aid_2100_split.py` with the fixed 1,680/420/420 protocol
- NWPU: `build_nwpu2520_split.py`, `build_nwpu_balanced45_train.py`, and
  `build_policy_monitor_split.py`
- DOTA: `prepare_dota_pilot.py` and `prepare_dota_formal_v1_eval_views.py`

Keep adaptation, monitoring, and evaluation images disjoint. The evaluation
scripts perform overlap checks unless an explicitly labelled diagnostic run
requests otherwise.

## 2. Calibrate a target policy

The reusable primitives are:

1. `scripts/reproduce.py calibrate --probe` runs the six target-training probes.
2. `scripts/calibrate_policy.py` applies the final conservative fixed-placement
   rule: no clipping or padding, at most B_ref blocks at every anchor, saved
   compute no greater than the target B8 reference, and nonconstant counts.
3. `run_dac_calibration_ledger.py` measures the calibration timing/energy ledger.

`run_cross_target_global_threshold_calibration.py` and
`configs/dit4sr/cross_target_calibration_protocol.json` record an earlier,
pre-conservative experiment and are not the final paper policy.

The final DiT4SR launchers are `run_final_singlepass_main.py`,
`run_ucm_global_threshold_multiseed.py`, and
`run_nwpu_balanced45_target_calibrated_multiseed.py`. Each run should record
the seed, split manifest, LoRA locations, protected blocks, noise anchors,
threshold scan, selected masks, software versions, and device metadata.

## 3. Train and evaluate

`train_hf_dit4sr_all_lora_importance.py` implements All-LoRA, sparse LoRA,
zero-bypass controller, fixed masks, and calibrated masks. Final quality is
computed with:

- `eval_hf_dit4sr_sr_metrics.py` for PSNR/SSIM and SR generation;
- `eval_sr_iqa.py` for LPIPS and no-reference IQA metrics;
- `ucmerced_semantic_classifier.py` for scene classification;
- `compare_paired_sr_methods.py` for paired comparisons.

The AID mechanism controls are launched by
`run_aid_ablation_singlepass_20261102.py`. The external LCSB port and its
protocol are in `experiments/lcsb_aid_20261102/`.

## 4. Measure device cost

- `profile_aid_device_benefit.py` records synchronized forward, backward,
  other, total-step, allocation, and operator-call measurements.
- `run_aid_adapt_to_ready_continuous_singlepass.py` and
  `measure_dac_reload_boundaries.py` measure adaptation, saving, and reload.
- `run_dac_end_to_end_benchmark.py` records calibration and update stages in
  one ledger.

Training time means the 1,000 adaptation updates. Post-calibration
update-to-ready means adaptation plus adapter saving and reload. Cold-start
time additionally includes target calibration; there is no separate safety-check
stage in the released protocol.

## 5. Reproduce DOTA downstream results

Run `train_dota_formal_v1_detector.py`, then
`run_dota_formal_v1_after_detector.py`. Use
`evaluate_dota_formal_v1_extended.py` for the frozen detector evaluation,
`bootstrap_dota_formal_v1_official.py` for the parent-level paired bootstrap,
and `finalize_dota_formal_v1.py` for the compact result summary. Device cost is
measured by `run_dota_formal_v1_adapt_to_ready.py`.

## 6. Rebuild figures

The final figure builders and their compact input tables are stored in
`paper_results/reproducible_figures/`. Generated PDFs and PNGs are not the
source of record and can be rebuilt locally. Additional plotting entry points
at the repository root produce the calibration, quality-time, device, and
DOTA figures.

## Validation before reporting

Run Python syntax checks over the checked-in scripts and execute the existing
unit tests that do not require model downloads. Before a full run, verify the
dataset hashes/manifests and checkpoint identifiers recorded by each launcher.
Raw outputs remain below `outputs/` and must not be committed.
