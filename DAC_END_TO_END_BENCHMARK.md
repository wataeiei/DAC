# DiT4SR × AID end-to-end DAC benchmark

This benchmark measures one deployable task, not isolated training throughput:

1. load DiT4SR, adapt on AID, and serialize the adapter;
2. start a fresh process, reload the model and adapter, and super-resolve the fixed AID validation set;
3. compute PSNR, SSIM, LPIPS, MUSIQ, MANIQA, CLIP-IQA, and LIQE;
4. run the frozen AID 30-class classifier and report Top-1;
5. aggregate time, Jetson power/energy, memory, quality, and adapter size.

Sparse adapter placement is reused across compatible targets. The target-domain
gradient probe compiles the noise-aware bypass masks and is recorded as a
separate calibration stage. All-LoRA and Ours otherwise use the same data,
seed, optimizer, 20-step diffusion sampler, validation images, and classifier.

On Jetson, `tegrastats` exposes `VDD_GPU_SOC`, a combined GPU+SoC power rail.
The CSV and metadata retain that exact scope; it must not be presented as an
isolated GPU-only measurement. The script also preserves PyTorch's process CUDA
peak and the system unified-memory peak as separate columns.

## 1. Validate the protocol without using the GPU

```bash
python \
  run_dac_end_to_end_benchmark.py \
  --mode smoke \
  --python python \
  --iqa-python python \
  --dry-run
```

## 2. Run the required smoke benchmark

This executes seed 42, 20 adaptation steps, and the same first 10 AID validation
images for All-LoRA and Ours.

```bash
python \
  run_dac_end_to_end_benchmark.py \
  --mode smoke \
  --python python \
  --iqa-python python
```

## 3. Run the formal benchmark

This executes seeds 42/43/44, 1000 adaptation steps, and all 420 fixed AID
validation images. Interrupted stages resume only when their completion marker
and expected output both exist.

```bash
python \
  run_dac_end_to_end_benchmark.py \
  --mode full \
  --python python \
  --iqa-python python
```

If the paper fixes a defensible application deadline, append, for example,
`--deadline-s 3600`. The script will then report deadline success and slack;
without external justification, the deadline fields intentionally remain empty.

The primary outputs are:

- `outputs/dac_end_to_end_dit4sr_aid/<mode>/task_summary.csv`: each seed;
- `outputs/dac_end_to_end_dit4sr_aid/<mode>/aggregate_summary.csv`: mean and sample standard deviation;
- `outputs/dac_end_to_end_dit4sr_aid/<mode>/run_metadata.json`: exact protocol and hardware provenance;
- each method directory's `logs/`, `power/`, and stage completion JSON files.

`adapt_and_save_s` and `reload_and_sr_s` are externally measured wall times.
The training program separately reports actual optimization time and checkpoint
serialization time; the SR program separately reports synchronized per-image
inference time. This avoids inventing a model-load time from mixed framework,
warm-up, metric, and image-I/O overhead.

The local gated-model cache defaults to
`.cache/huggingface`. Override it with `--hf-home` if the cache is
moved; no Hugging Face token is required when that cache is complete.
