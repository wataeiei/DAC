# Complete reproduction guide

This guide has two goals. The **quick run** verifies model loading, All-LoRA
training, sparse LoRA training, single-pass backward bypass, adapter reload,
and SR evaluation on a few images. The **formal run** reproduces the paper
protocol with 1,000 updates and seeds 42, 43, and 44. A quick run is an
execution check; its quality numbers are not expected to match the paper.

## 1. What can be reproduced

The repository includes the implementation, exact DiT4SR placement, compact
target-importance tables, block cost profile, final schedules, split builders,
evaluators, and figure source tables. It excludes licensed datasets, Hugging
Face checkpoints, trained adapters, classifier checkpoints, generated SR
images, and large profiler traces.

Quality can be reproduced on a CUDA GPU with BF16 support. The reported time,
energy, and memory values are device measurements from a 64-GB Jetson AGX Orin;
another GPU should reproduce the algorithm and quality trend but is not an
equivalent timing or energy platform.

## 2. Clone and create the environment

```bash
git clone https://github.com/wataeiei/DAC.git
cd DAC
```

The recorded environment used Python 3.10, NVIDIA's Jetson build of PyTorch
2.8.0/CUDA 12.6, Diffusers 0.39.0, Transformers 5.13.0, and Accelerate 1.14.0.
On Jetson, install the PyTorch and torchvision wheels recommended for the
installed JetPack release first. Then run:

```bash
python -m pip install -r requirements.txt
```

DiT4SR loads `acceptee/DiT4SR` and components from
`stabilityai/stable-diffusion-3.5-medium`. Accept any applicable Hugging Face
model terms and authenticate before the first run:

```bash
huggingface-cli login
```

After the files have been cached, set `runtime.local_files_only: true` in the
path configuration for an offline run.

## 3. Prepare the datasets

Original images must be obtained under the UCM, AID, NWPU-RESISC45, and DOTA
licenses. Main experiments use RGB HR images resized to 256 x 256 during
loading and a shared synthetic bicubic x4 degradation.

### UCM

This exports the exact seed-42 1,680/420 split from the public Hugging Face
copy, audits duplicate pixels, and creates the 419-image clean evaluation view:

```bash
python prepare_ucmerced_split.py --output data/ucmerced
```

Expected counts are 1,680 training images, 420 validation images, and 419
evaluation images after excluding the recorded duplicate.

### AID

Arrange the original data as one folder per class and run:

```bash
python build_aid_2100_split.py \
  --source_dir /path/to/AID \
  --output_dir data/aid2520 \
  --seed 2026 \
  --samples_per_class 84 \
  --train_per_class 56 \
  --test_per_class 14
```

This creates 1,680 training, 420 validation, and 420 test images. The paper's
main AID table uses the fixed 420-image `val_hr` view recorded in the final
launcher; the test split remains available for independent checks.

### NWPU-RESISC45

Arrange the source as one directory per class and run:

```bash
python build_nwpu2520_split.py \
  --source /path/to/NWPU-RESISC45 \
  --output data/nwpu2520 \
  --seed 2026
```

The result contains 1,680 training, 420 validation, and 420 test images across
all 45 classes. The main table evaluates `test_hr`.

### Required layout

```text
data/
├── ucmerced/{train_hr,val_hr,val419_clean_hr,val_eval_manifest.csv}
├── aid2520/{train_hr,val_hr,test_hr,val_eval_manifest.csv}
└── nwpu2520/{train_hr,val_hr,test_hr,test_eval_manifest.csv}
```

## 4. Configure local paths

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

Edit `configs/paths.yaml`. Set the Python executables, Hugging Face cache,
dataset directories, and classifier checkpoint paths. Relative paths are
resolved from the repository root. This local file is ignored by Git.

Check one dataset before spending GPU time:

```bash
python scripts/reproduce.py check \
  --config configs/paths.yaml --datasets ucm --mode quick
```

For the full run:

```bash
python scripts/reproduce.py check \
  --config configs/paths.yaml --datasets ucm aid nwpu --mode formal
```

The checker verifies Python packages, CUDA/BF16, image counts, the eight-block
placement, importance-table columns, and block-cost data.

## 5. Run the quick end-to-end check

```bash
bash scripts/run_quick_demo.sh configs/paths.yaml
```

The default quick run uses UCM, seed 42, eight training images, ten updates,
two evaluation images, and four diffusion steps. It trains All-LoRA and Ours,
then reloads each adapter and runs PSNR/SSIM/LPIPS evaluation. Results are
written below `outputs/reproduction/quick/`.

To inspect every command without starting the GPU workload:

```bash
python scripts/reproduce.py quick \
  --config configs/paths.yaml --datasets ucm --dry-run
```

Successful quick execution means the software path is working. It does not
validate final quality because optimization and sampling are shortened.

## 6. Reproduce or audit target calibration

The released compact records audit policy construction without loading a model:

```bash
python scripts/reproduce.py calibrate \
  --config configs/paths.yaml \
  --datasets ucm aid nwpu \
  --use-recorded-threshold
```

This must recover the final schedules:

| Dataset | Frozen threshold | Counts at noise 0.05/0.20/0.40/0.60/0.80/0.95 |
| --- | ---: | --- |
| UCM | 0.0635 | 8, 4, 6, 6, 5, 6 |
| AID | 0.0632 | 8, 8, 5, 4, 6, 6 |
| NWPU | 0.0634 | 8, 5, 5, 5, 5, 6 |

To recompute six target-gradient probes from training images first:

```bash
python scripts/reproduce.py calibrate \
  --config configs/paths.yaml --datasets ucm aid nwpu --probe
```

The probe uses all training images, five batches per anchor, seed 2026, and no
optimizer update. A candidate is invalid if any anchor contains more than
`B_ref=8` blocks, mean saved compute exceeds the target's fixed-B8 reference,
or all six counts are identical. Masks are never clipped or padded. The scan
maximizes feasible saved compute from below and breaks ties toward the smaller
threshold.

Several adjacent thresholds can produce the same masks. Compact CSV rounding
can therefore make a fresh scan return another endpoint of an equivalent
interval while recovering the same masks and counts. The recorded-threshold
flag validates the exact paper configuration.

Recalibrated policies are stored in
`outputs/reproduction/calibration/<dataset>/`. Use them with:

```bash
python scripts/reproduce.py formal \
  --config configs/paths.yaml --datasets ucm \
  --policy-root outputs/reproduction/calibration
```

## 7. Run the formal main experiments

Training and SR/LPIPS evaluation for all datasets and seeds:

```bash
python scripts/reproduce.py formal \
  --config configs/paths.yaml \
  --datasets ucm aid nwpu \
  --methods all_lora ours \
  --stages train sr
```

The formal configuration is 1,000 updates, batch size 1, AdamW at 1e-5,
gradient clipping 1.0, BF16, rank/alpha 8/16, Q/V projections, six sampled
noise anchors, 20 SR steps, AdaIN color correction, crop border 4, and
evaluation seed 4242. Ours uses blocks `0,1,5,12,13,14,15,17`, protects all
LoRA blocks and block 18, and executes the final `single_pass` residual path.
Bypass is disabled at inference.

The runner resumes completed stages by checking expected output files. Every
expanded command is recorded in `commands.jsonl`.

To run IQA and semantic evaluation after SR images exist:

```bash
python scripts/reproduce.py formal \
  --config configs/paths.yaml \
  --datasets ucm aid nwpu \
  --methods all_lora ours \
  --stages sr iqa semantic
```

The convenience wrapper runs every main stage:

```bash
bash scripts/run_main_experiment.sh configs/paths.yaml
```

## 8. Train the frozen semantic classifiers

Semantic classifiers use only HR adaptation images, never SR outputs. For NWPU:

```bash
python ucmerced_semantic_classifier.py train \
  --train_manifest data/nwpu2520/train_manifest.csv \
  --output_dir outputs/nwpu2520_resnet18_classifier \
  --pretrained_weights /path/to/resnet18-f37072fd.pth \
  --epochs 40 --batch_size 32 --image_size 224 \
  --monitor_fraction 0.1 --freeze_backbone_epochs 2 \
  --lr 1e-4 --weight_decay 1e-4 --label_smoothing 0.1 \
  --grad_clip 1.0 --dtype bf16 --num_workers 2 --seed 2026
```

Use the corresponding UCM/AID train manifests. The split is stratified; NWPU
has four monitoring images per class. Put each `best_classifier.pt` path in
`configs/paths.yaml`.

## 9. Expected main results

Values are mean +/- sample standard deviation over seeds 42--44. Minor quality
differences can arise from CUDA kernels and model-cache revisions. Timing is
only comparable on the recorded Orin software and power mode without competing
GPU processes.

| Data | Method | PSNR | SSIM | LPIPS | CLIP-IQA | Top-1 (%) | Train time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UCM | All-LoRA | 23.993 +/- 0.089 | 0.6051 +/- 0.0061 | 0.2682 +/- 0.0035 | 0.4487 +/- 0.0134 | 94.43 +/- 0.28 | 919.2 +/- 28.9 |
| UCM | Ours | 23.696 +/- 0.034 | 0.5915 +/- 0.0019 | 0.2714 +/- 0.0012 | 0.4930 +/- 0.0051 | 93.72 +/- 0.50 | 634.2 +/- 9.1 |
| AID | All-LoRA | 23.885 +/- 0.064 | 0.5505 +/- 0.0029 | 0.2728 +/- 0.0034 | 0.6275 +/- 0.0056 | 83.41 +/- 0.73 | 978.2 +/- 25.2 |
| AID | Ours | 23.680 +/- 0.050 | 0.5389 +/- 0.0026 | 0.2866 +/- 0.0026 | 0.6244 +/- 0.0055 | 80.95 +/- 0.86 | 633.1 +/- 11.4 |
| NWPU | All-LoRA | 24.694 +/- 0.008 | 0.6045 +/- 0.0015 | 0.2668 +/- 0.0025 | 0.4989 +/- 0.0045 | 74.37 +/- 0.50 | 927.4 +/- 32.0 |
| NWPU | Ours | 24.602 +/- 0.075 | 0.5960 +/- 0.0038 | 0.2768 +/- 0.0003 | 0.5215 +/- 0.0084 | 72.78 +/- 0.77 | 631.1 +/- 9.1 |

Check invariants before final means: 1,000 updates, eight stored LoRA blocks for
Ours, requested and executed bypass counts equal, no count above eight, and no
bypass during inference. Investigate deviations above roughly 0.1 dB PSNR or
0.01 SSIM before reporting them.

## 10. DOTA, runtime, memory, and energy

DOTA Formal-v1 is separate because it requires original DOTA data and a newly
trained frozen detector:

1. `prepare_dota_pilot.py` builds 1,680 adaptation and 420 test crops from
   disjoint parent images.
2. `train_dota_formal_v1_detector.py` trains YOLO11n-OBB from random
   initialization on HR.
3. `run_dota_formal_v1_after_detector.py` runs SR and detector evaluation.
4. `evaluate_dota_formal_v1_extended.py` and
   `bootstrap_dota_formal_v1_official.py` produce formal AP and paired intervals.
5. `run_dota_formal_v1_adapt_to_ready.py` measures post-calibration
   update-to-ready.

The final DOTA schedule is `7,6,4,3,5,4`. Post-calibration update-to-ready
includes adaptation, saving, and reload. Cold-ready adds target calibration;
there is no separate safety-check stage.

For the AID mechanism audit, use `profile_aid_device_benefit.py`.
`run_dac_end_to_end_benchmark.py` and `measure_dac_reload_boundaries.py` produce
stage ledgers. GPU+SoC energy requires the Jetson power-rail interface and an
otherwise idle device. It is not interchangeable with discrete-GPU board power.

## 11. Ablations, LCSB, and auxiliary backbones

Final AID controls use the same 1,000-step, three-seed split:

```bash
python run_aid_ablation_singlepass_20261102.py
```

This covers Grad-Top8, Controller-B0, Static-B8, and Dynamic-B8. Keep these
controls on AID and do not combine earlier UCM or 300-step timing pilots with
the final table. Runtime/operator attribution is run separately with:

```bash
python profile_aid_device_benefit.py
```

The LCSB port is in `experiments/lcsb_aid_20261102/`. Its formal commands and
provenance are recorded in `run_primary_training_20261103.sh`,
`run_primary_evaluation.sh`, and `data_provenance.json`. LCSB uses 50 all-layer
warmup updates and then randomly updates 12 of 24 LoRA blocks per step. Ours
always updates the fixed eight adapters and only approximates eligible frozen
block propagation.

TSD-SR and Inf-DiT launchers are included, but their official repositories and
weights are external. See `experiments/tsdsr_infdit_final_multiseed_20261106/`
and run `run_full_multiseed.sh` after setting external repository and weight
paths. These backbones use separate recorded policies and must not reuse the
24-block DiT4SR placement.

## 12. Figure reproduction

Figures are rebuilt from compact tables under
`paper_results/reproducible_figures/`; generated PDF/PNG files are excluded.

## 13. Validation and troubleshooting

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

Common failures:

- **403/gated model:** accept model terms and log into Hugging Face.
- **Missing DiT4SR modules:** set `model.dit4sr_code_dir` to an official local checkout.
- **CUDA out of memory:** confirm batch size 1 and 256-pixel HR inputs.
- **Wrong evaluation count:** rebuild the split and inspect its manifest.
- **Different threshold, same masks:** compare masks/counts; use the recorded
  threshold flag for the exact frozen audit.
- **Different time, similar quality:** check device, JetPack/PyTorch, power mode,
  clocks, thermal state, and concurrent GPU work.
