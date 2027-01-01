# Coding-agent handoff: add or adapt Glimmer Stream2Slot

Give this file to your coding agent **together with the target repository**.
It describes the desired behavior and the evidence behind this showcase; it is
not a patch and it does not assume the target is the same Strata revision.

## Task

Inspect the target checkout and make Glimmer image encoding use a low-VRAM,
two-slot CUDA streaming path where appropriate. First determine whether the
target already has this implementation. Upstream Strata added the original
opt-in Stream2Slot path in
[`d3da74d39c9d`](https://github.com/Niko1221/Strata/commit/d3da74d39c9d);
do not duplicate or replace working upstream code just to match this fork.

The goal is to adapt/enable the existing path for the target version and its
actual model/projector formats, not to copy this repository's whole fork or
change unrelated features.

## Instructions for the agent

1. **Survey before editing.** Identify the target commit/version, Glimmer CUDA
   vision entry point, existing resident/streaming modes, environment/config
   propagation to the engine child process, supported GGUF tensor types, and
   current tests. Report whether Stream2Slot already exists and is reachable.
2. **Keep the scope narrow.** If the path exists and works for the user's
   projector, explain the required runtime setting and make no unnecessary
   code changes. If absent or incomplete, implement the smallest compatible
   change in the target's existing style. Do not port dynamic weight offload:
   that is a separate experiment, not Stream2Slot.
3. **Preserve the intended behavior.** Stream weights for successive vision
   layers through two reusable device slots (with pinned host staging and
   synchronization as required by the target implementation); do not retain the
   whole vision tower on the GPU between requests. Keep it opt-in unless the
   target already has an established policy that makes GPU vision the default.
   Preserve safe fallback/error reporting and do not silently report a CPU run
   as a GPU success.
4. **Handle formats honestly.** The benchmark here used a Q8_0 `mmproj`. Check
   the target's actual tensor APIs and dequantization/scaling semantics. Add
   Q8_0 staging only if needed; decode each Q8_0 block's scale correctly, and
   do not label support as complete based only on a synthetic BF16 test.
   Keep unrelated CUDA attention/window fixes separate unless they are required
   for correctness of the requested path.
5. **Add or update focused tests.** Cover mode selection (streaming vs
   resident), two-slot layer progression/reuse, supported weight types and
   rejection/fallback for unsupported types, and correctness against the
   existing CPU/reference path. Use synthetic weights for deterministic unit
   tests where possible; run a real CUDA test on the user's hardware when
   available. Do not claim hardware validation if it was not run.
6. **Build and verify using the target repo's documented commands.** At minimum,
   run the relevant host/runtime tests and CUDA build. For hardware validation,
   use a fresh process and an uncached image; check logs show
   `stream-2slot` (not `resident` or CPU fallback), confirm the selected CUDA
   device, and record encoder-only latency, peak/free VRAM, model/projector
   quantization, image/token count, GPU, driver/toolkit, and commit/build ID.
   Compare CPU and GPU using the same image and settings, with at least three
   runs if practical. Separate encoder latency from total chat latency.
7. **Protect the user's setup.** Do not overwrite installed binaries, model
   files, launch JSON, or production config. Build in the target repo's normal
   build location or an isolated test location. Do not push, commit, or submit
   a PR unless the user explicitly asks.
8. **Finish with a concise report.** List files changed, exact build/test
   results, the runtime setting and how to pass it to the engine process,
   supported projector types, hardware-test status, and any known limitations.

## Reference behavior from this showcase

- Enable the CUDA fast path with `GLIMMER_VISION_GPU_FAST=1`.
- Leave `GLIMMER_VISION_GPU_RESIDENT` unset or set to `0` to select
  Stream2Slot; setting it to `1` selects a different persistent resident mode.
- `GLIMMER_VISION_GPU_DEVICE` is an optional fork-side device selector; verify
  whether the target has it before documenting it as available.
- The observed two-slot layer-weight buffers were about 141 MiB transiently.
  This is not the total GPU-memory requirement: image-dependent activations and
  scratch need additional headroom.
- On the measured setup, Stream2Slot averaged 4.554 s for a 1024-vision-token
  image, versus 47.720 s on CPU. These are reference measurements, not
  acceptance thresholds; hardware, image geometry, model, quantization, and
  engine revision change the result.
- Fork-side Q8_0 staging and attention fixes are not the original upstream
  Stream2Slot contribution. Adapt only the pieces the target lacks.

## Runtime example (PowerShell)

Only use these variables if the target build recognizes them. They must be
inherited by the process that actually runs the Glimmer engine:

```powershell
$env:GLIMMER_VISION_GPU_FAST = "1"
$env:GLIMMER_VISION_GPU_RESIDENT = "0"
# Optional, only if implemented by the target:
$env:GLIMMER_VISION_GPU_DEVICE = "1"
```

The agent should document the target application's actual launch command or
configuration mechanism rather than assuming this shell environment reaches a
detached service/child process.
