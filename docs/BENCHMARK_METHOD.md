# Benchmark method and limitations

## Controlled comparison

- OS: Windows 10 build 19042.
- CPU: Intel i9-9900K.
- GPUs: two NVIDIA RTX 3060 Ti cards, 8 GiB each; CUDA Toolkit 13.0.88.
- Model: Muse-Glimmer 1.5 30B IQ3_S RCO; Q4_K DFlash draft; Q8_0 `mmproj`.
- Image: [`../test-data/benchmark-vision-896.png`](../test-data/benchmark-vision-896.png),
  896×896 pixels. The encoder logged a 64×64 patch grid merged to 32×32 =
  **1024 vision tokens**. Protocol prompt total was 1032 tokens because it
  also included eight text tokens.
- Runtime: `--ctx 131072 --parallel 1 --kv auto --slot-cache-mib 4096 --gpus 2
  --cpu-ffn 78`; all paths reported `cpu_ffn=52/4056`.
- Three fresh-engine runs per path, interleaved in this order: CPU, Stream2Slot,
  dynamic, dynamic, Stream2Slot, CPU, CPU, dynamic, Stream2Slot.
- Each request generated one token. Request completion is a path sanity check,
  not an answer-quality or token-parity test.

Per-run results are in
[`benchmark-data/three-way-results.csv`](benchmark-data/three-way-results.csv).

## Interpreting the VRAM numbers

Stream2Slot's approximately **141 MiB** is the transient two-slot layer-weight
buffer; **0 MiB** of vision weights are kept resident after encoding. This does
not include image-dependent activation/scratch allocations, and it is not the
whole process's GPU footprint.

The observed peak/free readings are for the entire selected GPU, including
model and other allocations. In the controlled runs, Stream2Slot peaked at
5,644–5,686 MiB and left 2,339–2,381 MiB free. Resident vision held 3,661.4 MiB
of persistent vision state; dynamic lending plus resident vision peaked at
7,526 MiB and left 499 MiB free.

Dynamic total time is eviction/lending interval + resident encode + restore.
The first-use host backing operation is part of the measured lending interval.
This mode is a capacity experiment, not a speed improvement: 7.495 s mean
versus 4.554 s for Stream2Slot.

## Limits

The black square image and one-token completion do not measure OCR quality,
visual reasoning accuracy, or general answer quality. Do not generalize these
latencies or VRAM readings to different models, image sizes, quantizations,
GPU mappings, concurrent workloads, or drivers without measuring them.
