# Glimmer Stream2Slot: GPU Vision Speed and VRAM

> **Target model:** This integration is tuned and measured for **Muse-Glimmer
> 1.5 30B**. It is not a general-purpose optimization for every Strata vision
> model or projector; compatibility depends on the engine revision and weight
> format.
>
> Stream2Slot was already present in upstream Strata; this fork did **not**
> invent it. This page shows a controlled measurement of the upstream path,
> then separately reports a later fork-side Q8_0 staging optimization.

![Muse-Glimmer 1.5 1024-token encode: CPU 47.72 s; Stream2Slot 4.554 s with 5686 MiB peak selected-GPU VRAM and 2339 MiB free; dynamic lending 7.495 s with 7526 MiB peak and 499 MiB free](../assets/stream2slot-latency.svg)

## Headline result

On the same 896×896 image and Muse-Glimmer Q8_0 vision projector, GPU
Stream2Slot reduced mean vision-encoder time from **47.72 s on CPU to 4.554 s**
over three runs: **10.48× faster**. In this test, Stream2Slot also beat the
experimental resident-plus-dynamic-lending route, which averaged **7.495 s**
including eviction and restoration.

### Why Stream2Slot helps on smaller GPUs

The important difference is the vision encoder's **weight/state footprint**:

- **Stream2Slot:** about **141 MiB transient** for the two reusable layer-weight
  slots, and **0 MiB of vision weights retained on the GPU** after encoding.
- **Resident vision:** about **3,661 MiB of persistent vision state** in this
  test.

The 141 MiB is **not the encoder's complete peak allocation**: image-dependent
activations and scratch use additional VRAM, and the model itself also occupies
GPU memory. But streaming avoids keeping the full vision tower resident, which
can make image encoding practical when a smaller card cannot spare several
GiB. In the same run, whole-GPU peak use was 5,686 MiB with Stream2Slot versus
7,526 MiB with resident vision plus dynamic lending; those totals include
non-vision allocations too.

### Three-round comparison

| Vision path | Mean encode / path time | Median | Range | Relative to CPU | Peak selected-GPU VRAM / minimum free |
|---|---:|---:|---:|---:|---:|
| CPU | 47.720 s | 47.460 s | 47.170–48.530 s | 1.00× | GPU vision not used |
| GPU Stream2Slot | **4.554 s** | **4.557 s** | **4.535–4.569 s** | **10.48×** | **5686 / 2339 MiB** |
| Dynamic weight lending + resident vision | 7.495 s* | 7.498 s | 7.486–7.500 s | 6.37× | 7526 / 499 MiB |

`*` Dynamic time includes first-use host backing, GPU weight eviction, resident
vision encoding, and restoration. It is not an encoder-only number.

All three paths processed the same 1024-vision-token image and completed three
interleaved fresh-engine runs. Each request generated one token. The generation
completion is only a request-path sanity check, not a quality or parity test.
The prompt protocol's 1032 total tokens include eight text tokens; the image
encoder explicitly logged a 32×32 merged patch grid = **1024 vision tokens**.

## Why the streamed path is memory-friendly

| Path | Vision encoder weights/state on selected GPU | Observed peak selected-GPU use | Minimum free |
|---|---:|---:|---:|
| Stream2Slot | **141 MiB transient slots; 0 MiB persistent** | 5686 MiB | 2339 MiB |
| Dynamic lending + resident | **3661.4 MiB persistent vision state**; 1698.3 MiB of model weights lent to make room | 7526 MiB | 499 MiB |

The peak and free figures are the whole selected GPU's measured usage/headroom,
not VRAM used by the vision encoder alone. In this test the selected CUDA
ordinal was `1`; CUDA ordinals may map differently to `nvidia-smi` GPU numbers
(see the device-selection note below).

Stream2Slot stages two vision-layer weight buffers and reuses them as layers
are consumed. Dynamic lending can make room for resident vision, but was
slower here and left little VRAM headroom. On this machine, the dynamic path
is a capacity experiment, not the fast path.

## Later fork optimization (separate measurement)

The follow-up fork changed Q8_0-to-BF16 staging and added guarded AVX2 staging;
it also corrected the CUDA window-attention schedule. In three isolated
1024-token encoder runs, the fork candidate averaged **1.985 s**. Its flattened
output cosine similarity against the CPU encoder was **0.995624**. For an
88-token image the measured time was 1.497 s and cosine similarity was 0.998521.
The CUDA and CPU vectors for each input had matching hashes across the two
corrected fork prototypes.

Do not read 1.985 s as the result of a clean, contemporaneous CPU-vs-optimized
AB comparison: the controlled three-way table above is the comparable CPU /
Stream2Slot / dynamic dataset, while the AVX2 number is a later fork-only
follow-up measurement. Do not attribute the fork-side fixes to upstream
Stream2Slot.

## Provenance: where Stream2Slot came from

- The opt-in Glimmer CUDA fast path and its two modes were added in upstream
  Strata commit
  [`d3da74d39c9d`](https://github.com/Niko1221/Strata/commit/d3da74d39c9d)
  (`[Engine] glimmer: add opt-in two-mode cuBLAS BF16 ViT encoder`), in the
  upstream work associated with [PR #10799](https://github.com/Niko1221/Strata/pull/10799).
- That upstream code defines `VisionGpuMode::Stream2Slot`, the `d_slot[2]` and
  pinned `h_stage[2]` buffers, and the `vision_gpu (stream-2slot)` log. Those
  are the existing two-buffer CUDA pipeline, not code authored by this fork.
- The upstream implementation was already in the Strata v0.2.45 source tree
  used as this fork's base.
- Fork-side work added/changed surrounding support: explicit vision CUDA-device
  selection, Q8_0 weight staging, corrected per-block Q8_0 scale handling,
  CUDA window-attention parity, and the later AVX2 staging optimization.
- The host-backed dynamic lending experiment is separately inspired by the
  approach in [Strata #6653](https://github.com/Niko1221/Strata/issues/6653);
  it is not the upstream Stream2Slot implementation.

## How to apply it to your engine

This repository contains the integrated source for **Muse-Glimmer 1.5 30B**
on the v0.2.48 / engine 0.1.100 base. It does not include a prebuilt engine or
model weights. If you clone this integration branch, the source changes are
already present; use the [Windows build guide](INSTALL_MUSE_GLIMMER_WINDOWS.md)
to build and enable it.

If you are applying the changes to a **clean v0.2.48 checkout**, use the pinned
integration patch in [`../patches/muse-glimmer-v0.2.48-integration.patch`](../patches/muse-glimmer-v0.2.48-integration.patch):

```powershell
git switch --detach 0ad1f3d24c201765f14a0946cff9b4547b2c0daf
git apply --check patches/muse-glimmer-v0.2.48-integration.patch
git apply patches/muse-glimmer-v0.2.48-integration.patch
```

For a different Strata revision, do not assume that patch applies. Give the
[coding-agent guide](STREAM2SLOT_AGENT_GUIDE.md) to your agent with the target
checkout; it directs the agent to inspect first, reuse any existing upstream
implementation, and port/test only missing pieces.

Keep your normal install untouched until a separately built engine passes
startup, image-encoding and generation checks. The tested Q8_0 projector
requires this integration's Q8_0 staging support; do not assume an unrelated
upstream build or other projector format has the same compatibility.

## Reproduction and benchmark files

Want to reproduce the numbers below? The tested fast-path configuration is:

### Enable and check the GPU path

The tested build uses the **Glimmer CUDA fast path**. `--vision gpu` alone does
not prove this path is active; confirm `stream-2slot` in the engine log.

1. Use Muse-Glimmer 1.5 30B and its matching Q8_0 `mmproj`. Set these variables
   for the process that actually launches the Glimmer engine:

   ```powershell
   $env:GLIMMER_VISION_GPU_FAST = "1"
   $env:GLIMMER_VISION_GPU_RESIDENT = "0"
   # Optional; the benchmark used process-visible CUDA ordinal 1:
   $env:GLIMMER_VISION_GPU_DEVICE = "1"
   ```

2. For a single-GPU system, **omit** `GLIMMER_VISION_GPU_DEVICE`; the current
   CUDA device is normally ordinal `0`. Do not set it to `1` on a one-GPU
   system: an unavailable explicit ordinal returns an error rather than
   automatically falling back.
3. For a multi-GPU system, set the desired ordinal only after checking the
   process-visible CUDA mapping. It is **not necessarily the `nvidia-smi` index**:
   with `CUDA_VISIBLE_DEVICES=1,0`, process-visible CUDA device `0` maps to
   `nvidia-smi` GPU 1, and CUDA device `1` maps to `nvidia-smi` GPU 0.
4. Start the engine/server with your usual Glimmer model, mmproj, and image
   request settings. The env vars must reach the **engine child process**. On
   startup/first image, confirm the log says `stream-2slot` and the intended
   device; a `resident` or CPU log means this benchmark path was not selected.
5. For a CPU baseline, stop the engine and remove the fast-path overrides before
   restarting:

   ```powershell
   Remove-Item Env:GLIMMER_VISION_GPU_FAST -ErrorAction SilentlyContinue
   Remove-Item Env:GLIMMER_VISION_GPU_RESIDENT -ErrorAction SilentlyContinue
   Remove-Item Env:GLIMMER_VISION_GPU_DEVICE -ErrorAction SilentlyContinue
   ```

   Use the same model, image, image-token budget, and otherwise identical
   settings. Use a fresh engine process and an uncached image each run; repeated
   images can hit the RAM embedding cache and make the timing misleading.
6. Compare the Glimmer encoder timing in the engine log, not total chat
   response latency. Repeat at least three times and report hardware, engine
   commit/build, model and projector quantization, image dimensions/token
   count, and VRAM headroom.

The settings are opt-in. GPU execution needs a compatible CUDA build and
sufficient VRAM for image-dependent activations in addition to the roughly
141 MiB transient two-slot layer buffers observed here. If the fast path errors
or falls back, inspect the engine log rather than treating that run as a GPU
measurement. Do not enable `GLIMMER_VISION_GPU_RESIDENT` for this comparison:
that selects a different, persistent-weight mode.

Per-round timing and VRAM readings are in
[`benchmark-data/three-way-results.csv`](benchmark-data/three-way-results.csv);
methodology and caveats are in [`BENCHMARK_METHOD.md`](BENCHMARK_METHOD.md).
Build/test evidence and exact source revisions are in
[`INTEGRATION_VALIDATION.md`](INTEGRATION_VALIDATION.md).

**Controlled benchmark setup:** Windows 10 build 19042; two RTX 3060 Ti 8 GiB;
CUDA 13; Muse-Glimmer 1.5 30B IQ3_S RCO, Q4_K DFlash draft, Q8_0 mmproj;
`--ctx 131072 --parallel 1 --kv auto --slot-cache-mib 4096 --gpus 2
--cpu-ffn 78`. Runtime reported `cpu_ffn=52/4056` in all paths. The same
896×896 image was used for all nine runs.

These numbers describe this model, hardware, image, and engine setup; they
aren't a promise for other GPUs or workloads. The encoder-speed comparison does
not include answer generation time.
