# Noise-Conditioned Backward Scheduling for On-Device DiT Adaptation

This repository contains the code and compact reproducibility assets for our DAC work on sparse, noise-conditioned LoRA adaptation of diffusion Transformers for remote-sensing super-resolution.

The method keeps the numerical forward path unchanged. It places LoRA modules in a reusable subset of Transformer blocks, then calibrates target- and noise-specific masks that bypass eligible **frozen-block backward operators** with an identity input Jacobian. Trainable and structurally protected blocks always use standard backpropagation.

## What is included

- DiT4SR training with All-LoRA, sparse placement, and calibrated backward bypass.
- Target-domain gradient probing and conservative threshold calibration.
- UCM, AID, NWPU-RESISC45, and DOTA data preparation and evaluation utilities.
- Quality, semantic, detection, timing, memory, energy, and operator-count evaluation.
- AID ablations, LCSB comparison, TSD-SR and Inf-DiT auxiliary-backbone experiments.
- Compact CSV/JSON sources and plotting scripts for the paper figures.
- CPU unit tests for policy construction and adapter initialization.

Datasets, pretrained weights, generated images, adapters, checkpoints, profiler traces, and full experiment outputs are intentionally excluded.

## Repository map

| Area | Main entry points |
| --- | --- |
| Core backward bypass | `adaptive_grad_blockskip.py` |
| DiT4SR training | `train_hf_dit4sr_all_lora_importance.py` |
| Gradient probing | `profile_hf_dit4sr_grad.py` |
| Policy construction | `build_threshold_bypass_candidates.py`, `select_threshold_bypass_final.py` |
| Final main experiments | `run_final_singlepass_main.py` |
| SR and IQA evaluation | `eval_hf_dit4sr_sr_metrics.py`, `eval_sr_iqa.py` |
| Semantic evaluation | `ucmerced_semantic_classifier.py` |
| Runtime and operator audit | `profile_aid_device_benefit.py`, `profile_dac_unified_backward_cost.py` |
| DOTA evaluation | `prepare_dota_pilot.py`, `train_dota_formal_v1_detector.py`, `finalize_dota_formal_v1.py` |
| Auxiliary backbones | `train_tsdsr_lora.py`, `run_infdit_lora_experiment.py` |
| External baseline | `experiments/lcsb_aid_20261102/` |
| Figure reproduction | `paper_results/reproducible_figures/` |

See [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md) for the complete
from-scratch workflow, [`docs/CODE_MAP.md`](docs/CODE_MAP.md) for a detailed
map, and [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the experiment-to-script
index.

## Environment

The recorded main environment used Python 3.10, PyTorch 2.8.0 with CUDA 12.6, Diffusers 0.39.0, Transformers 5.13.0, and Accelerate 1.14.0 on a 64-GB NVIDIA Jetson AGX Orin.

Install the NVIDIA-supported PyTorch and torchvision builds for the target Jetson/JetPack release first. Then install the remaining packages:

```bash
python -m pip install -r requirements.txt
```

TSD-SR and Inf-DiT also require their official repositories and pretrained weights. Their local modules (`models`, `sat`, `dit`, and project-specific `utils`) are not vendored here.

Useful environment variables:

```bash
export DAC_ROOT="$PWD"
export DAC_PYTHON="python"
export DAC_IQA_PYTHON="python"
export HF_HOME="$HOME/.cache/huggingface"
```

The released launchers use repository-relative paths where possible. Dataset roots, external-model repositories, and model checkpoints can be supplied through their command-line arguments or the variables documented in the scripts.

## Data layout

After running the split builders, the main launchers expect this layout:

```text
data/
├── ucmerced/{train_hr,val_hr,...}
├── aid2520/{train_hr,val_hr,...}
├── nwpu2520/{train_hr,val_hr,test_hr,...}
└── dota_pilot_256_v1/{train_hr,test_hr,...}
```

The split builders record seeds, class labels, source-relative paths, and hashes. Original datasets must be obtained under their respective licenses.

## Quick start

```bash
cp configs/paths.example.yaml configs/paths.yaml
# Edit local paths, then verify the machine and data.
python scripts/reproduce.py check --config configs/paths.yaml --datasets ucm --mode quick
# Ten updates and two evaluation images; validates execution, not paper metrics.
bash scripts/run_quick_demo.sh configs/paths.yaml
```

The complete three-dataset, three-seed workflow is:

```bash
python scripts/reproduce.py check \
  --config configs/paths.yaml --datasets ucm aid nwpu --mode formal
bash scripts/run_main_experiment.sh configs/paths.yaml
```

Commands are logged and completed stages are resumed automatically. The frozen
placement, target importance tables, cost profile, thresholds, and schedules
are included under [`configs/dit4sr/`](configs/dit4sr/).

## Reproduction workflow

1. **Prepare a split.** Use the appropriate `build_*_split.py` or `prepare_dota_pilot.py` script.
2. **Probe block importance.** Run `profile_hf_dit4sr_grad.py` on target training images.
3. **Compile the policy.** Build threshold candidates and select the feasible policy using `select_threshold_bypass_final.py`.
4. **Train.** Run All-LoRA and Ours for seeds 42, 43, and 44 with `train_hf_dit4sr_all_lora_importance.py`, or use a recorded launcher.
5. **Evaluate.** Generate SR outputs, compute IQA and semantic metrics, and aggregate paired results.
6. **Measure device cost.** Use the runtime, reload-boundary, and energy-ledger utilities on an otherwise idle device.

The frozen DiT4SR reference policy and calibration records are in
[`configs/dit4sr/`](configs/dit4sr/). Full commands, data preparation, expected
metrics, resumption behavior, and troubleshooting are in
[`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md). Stage ordering and
cost boundaries are also described in
[`DAC_END_TO_END_BENCHMARK.md`](DAC_END_TO_END_BENCHMARK.md).

## Validation

Run the portable checks with:

```bash
python -m compileall -q .
python -m unittest -v test_final_conservative_policy.py
python -m pytest -q \
  test_auto_select_lora_bypass.py \
  test_build_dit_sr_threshold_lora.py \
  test_build_dit_sr_threshold_policy.py \
  test_select_compute_budget_bypass.py \
  test_threshold_bypass_pipeline.py \
  experiments/lcsb_aid_20261102/test_cpu.py
```

GPU tests require the DiT4SR checkpoint and prepared datasets.

## Reproducibility notes

- All reported adapted results use seeds 42--44 unless the corresponding protocol says otherwise.
- Backward bypass is disabled during inference.
- Main training times exclude calibration, evaluation, and save/reload stages; scripts for the paper's post-calibration and cold-start boundaries are included separately.
- Compact figure sources are provided to audit reported numbers without distributing large generated artifacts.

