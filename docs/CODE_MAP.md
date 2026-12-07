# Code map

This index groups the release by experimental purpose. Scripts remain at their original repository-relative locations so recorded commands and imports continue to work.

## Core method

- `adaptive_grad_blockskip.py`: autograd implementation for numerical-forward-preserving identity backward.
- `dit4sr_parallel_adapter.py`: DiT4SR adapter utilities.
- `train_hf_dit4sr_all_lora_importance.py`: unified All-LoRA, sparse placement, controller, static/dynamic bypass, and final-policy trainer.
- `profile_hf_dit4sr_grad.py`: target-training gradient probes at six noise anchors.
- `build_threshold_bypass_candidates.py`: global-threshold candidate masks.
- `select_threshold_bypass_final.py`: conservative count/compute-constrained selection.
- `configs/dit4sr/`: frozen reference policy, target-calibration protocol, and audit records.

## Data preparation

- `build_ucmerced_split_manifest.py`: UCM manifest and duplicate audit.
- `build_aid_2100_split.py`: AID split construction.
- `build_nwpu2520_split.py`: balanced NWPU train/validation/test split.
- `build_nwpu_balanced45_train.py`: NWPU balanced adaptation set.
- `build_policy_monitor_split.py`: classifier-monitoring split.
- `prepare_dota_pilot.py`: DOTA crop construction with parent-image isolation.

## Main training and evaluation

- `run_final_singlepass_main.py`: final UCM, AID, and NWPU sequence.
- `run_final_singlepass_ucm_aid.py`, `run_final_singlepass_nwpu.py`: dataset-specific final launchers.
- `eval_hf_dit4sr_sr_metrics.py`: SR generation and distortion metrics.
- `eval_sr_iqa.py`: LPIPS, MUSIQ, MANIQA, CLIP-IQA, and LIQE.
- `ucmerced_semantic_classifier.py`: frozen HR-trained scene classifier.
- `compare_paired_sr_methods.py`, `analyze_iqa_significance.py`: paired aggregation and significance analysis.

## Calibration and transfer analysis

- `run_cross_target_global_threshold_calibration.py`: UCM/AID/NWPU target calibration.
- `run_dac_calibration_ledger.py`: calibration time and energy ledger.
- `run_dac_transfer_calibration_ledger.py`: transferred-policy calibration accounting.
- `build_cross_domain_transfer_report.py`: cross-domain placement consistency.
- `audit_global_threshold_consistency.py`: selection-rule audit.
- `build_dit4sr_backward_evidence.py`: supporting importance and policy evidence.

## Ablations and external baseline

- `run_aid_ablation_singlepass_20261102.py`: Grad-Top8, Controller-B0, Static-B8, Dynamic-B8, and final-policy ablations.
- `build_static_bypass_policy.py`, `build_compute_matched_noise_budget.py`: matched control policies.
- `experiments/lcsb_aid_20261102/`: LCSB port, CPU test, launchers, and provenance.
- `experiments/noise_gradient_mechanism_20261105/`: gradient-error mechanism audit.
- `experiments/aid_quality_wallclock_seed42_20261105/`: quality--wall-clock curve.

## Runtime, memory, and operator audits

- `profile_aid_device_benefit.py`: short-window forward/backward/other timing and allocation.
- `profile_dac_unified_backward_cost.py`: unified per-block backward-cost audit.
- `profile_dit4sr_block_backward_paths.py`: operator-path inspection.
- `profile_dit4sr_block_marginal_backward.py`: marginal block costs.
- `run_dac_single_block_bypass_audit.sh`: single-block audit launcher.
- `run_dac_unified_ablation.sh`: unified device ablation launcher.
- `measure_dac_reload_boundaries.py`: save/reload readiness boundaries.
- `run_dac_end_to_end_benchmark.py`: cold/post-calibration benchmark orchestration.

## DOTA downstream experiment

- `train_dota_formal_v1_detector.py`: frozen YOLO11n-OBB detector training.
- `eval_dota_formal_v1_detector.py`: common detector evaluation.
- `evaluate_dota_formal_v1_extended.py`: extended AP and count metrics.
- `bootstrap_dota_formal_v1_official.py`: parent-level paired bootstrap.
- `run_dota_formal_v1_adapt_to_ready.py`: time and energy stages.
- `finalize_dota_formal_v1.py`: final aggregation.

## Auxiliary backbones

- `train_tsdsr_lora.py`, `profile_tsdsr_grad.py`, `profile_tsdsr_bypass_costs.py`: TSD-SR port.
- `run_infdit_lora_experiment.py`, `run_infdit_ucm.sh`: Inf-DiT port.
- `experiments/tsdsr_infdit_final_multiseed_20261106/`: frozen auxiliary-backbone protocols and launchers.

## Paper figures

`paper_results/reproducible_figures/` contains only compact CSV/JSON sources, plotting scripts, and LaTeX figure sources. Generated media are excluded and can be regenerated locally.

