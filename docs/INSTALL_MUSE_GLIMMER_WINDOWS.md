# Build and use the Muse-Glimmer integration (Windows)

This is a source integration for **Muse-Glimmer 1.5 30B** on Strata
v0.2.48 / engine 0.1.100. It is not a prebuilt installer and does not include
model weights.

## Get the integrated source

The integration is on the `feature/muse-glimmer-stream2slot2` branch. Until
that branch is merged into `main`, clone that branch explicitly:

```powershell
git clone --branch feature/muse-glimmer-stream2slot2 `
  https://github.com/app258369/Strata.git
```

If applying the included patch to a separate clean v0.2.48 checkout instead,
use the exact base commit and check before applying:

```powershell
git switch --detach 0ad1f3d24c201765f14a0946cff9b4547b2c0daf
git apply --check patches/muse-glimmer-v0.2.48-integration.patch
git apply patches/muse-glimmer-v0.2.48-integration.patch
```

Do not apply this pinned patch to another revision without reviewing the
result. For other versions, see the [coding-agent handoff](STREAM2SLOT_AGENT_GUIDE.md).

## Build the CUDA engine

Tested build environment: Windows x64, Visual Studio 2022 Build Tools (MSVC
19.44), CUDA Toolkit 13.0.88, CMake and Ninja, RTX 3060 Ti (`sm_86`). Open an
x64 Native Tools command prompt so the MSVC/CUDA build tools are on `PATH`.
Choose `CMAKE_CUDA_ARCHITECTURES` for your GPU; `86` is the tested value, not a
universal setting.

From the repository root, run the checked-in build-and-test script:

```powershell
.\tools\verify-glimmer-cuda.cmd
```

The script targets `sm_86`; edit `CMAKE_CUDA_ARCHITECTURES` in that script for
another GPU before building.

The tested v0.2.48 candidate built all three targets; protocol tests passed and
the filtered CUDA vision suite passed 3/3. See
[`INTEGRATION_VALIDATION.md`](INTEGRATION_VALIDATION.md) for exact scope and
what was not tested.

## Enable Stream2Slot

Use a Muse-Glimmer 1.5 30B model and its matching projector. The measured
projector is Q8_0; this integration includes Q8_0 staging support.

In the same process environment that starts the engine:

```powershell
$env:GLIMMER_VISION_GPU_FAST = "1"
$env:GLIMMER_VISION_GPU_RESIDENT = "0"
```

The environment must reach the actual Glimmer engine process. If a server or
launcher starts it as a child, pass these through the launcher's child
environment configuration. Confirm the log says `stream-2slot`; a CPU or
`resident` log is not this path. `--vision gpu` alone does not confirm that
Glimmer Stream2Slot was selected.

### Single- and multi-GPU selection

- **One GPU:** leave `GLIMMER_VISION_GPU_DEVICE` unset. The engine uses its
  current/default CUDA device (normally ordinal `0`).
- **Multiple GPUs:** set the desired **process-visible CUDA ordinal**, for
  example `$env:GLIMMER_VISION_GPU_DEVICE = "1"`. Strata's Glimmer engine
  supports `--gpus 1` or `--gpus 2`; this vision selector chooses the CUDA
  device for the vision call.
- CUDA ordinals are not necessarily `nvidia-smi` indices. If
  `CUDA_VISIBLE_DEVICES=1,0`, process-visible CUDA device `0` maps to
  `nvidia-smi` GPU 1, and device `1` maps to `nvidia-smi` GPU 0.
- Do not set device `1` on a one-GPU system. An unavailable explicit ordinal
  reports an error; it does not silently fall back to device `0`.

The benchmark used two RTX 3060 Ti cards and process-visible vision device `1`.
Check the mapping and available VRAM on your own machine; the index is not a
promise about which physical card is selected.

### Optional resident/dynamic-offload experiment

This is separate from Stream2Slot and is **not the fast path**. It can lend
model weights to make room for persistent resident vision:

```powershell
$env:GLIMMER_VISION_GPU_FAST = "1"
$env:GLIMMER_VISION_GPU_RESIDENT = "1"
$env:GLIMMER_VISION_GPU_DYNAMIC_OFFLOAD = "1"
$env:GLIMMER_VISION_GPU_DEVICE = "1" # choose a valid process-visible ordinal
```

In the measured setup it averaged 7.495 s including lending and restoration,
versus 4.554 s for Stream2Slot, and left 499 MiB free on the selected GPU. Treat
it as an experimental capacity option; concurrent GPU use can cause OOM.

## Safe first run

1. Keep your installed engine/config unchanged; use the test build and a
   separate test configuration.
2. Start with one small, uncached image.
3. Confirm the log reports `stream-2slot`, the expected device, and a successful
   CUDA encode without CPU fallback.
4. Check generation after encoding and monitor available VRAM.
5. Only then try your normal image sizes and workload.

For benchmark reproduction conditions and limitations, see
[`MUSE_GLIMMER_STREAM2SLOT_SHOWCASE.md`](MUSE_GLIMMER_STREAM2SLOT_SHOWCASE.md)
and [`BENCHMARK_METHOD.md`](BENCHMARK_METHOD.md).
