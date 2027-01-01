# Integration validation

## Source and scope

- Upstream source base: Strata v0.2.48 / engine 0.1.100,
  `0ad1f3d24c201765f14a0946cff9b4547b2c0daf`.
- The integrated delta is 11 Glimmer engine/test files. It includes Q8_0
  staging and per-block scale decoding, guarded AVX2 staging, CUDA
  Window Attention parity, explicit CUDA vision-device selection, and the
  experimental dynamic-lending option. The original Stream2Slot two-slot path
  was already present upstream.
- The pinned patch is
  [`../patches/muse-glimmer-v0.2.48-integration.patch`](../patches/muse-glimmer-v0.2.48-integration.patch).

## Clean v0.2.48 candidate build and tests

The complete integration was applied to clean v0.2.48 source and tested with
MSVC 19.44, CUDA Toolkit 13.0.88, `sm_86`, and an RTX 3060 Ti 8 GiB:

- Built `strata-glimmer`, `glimmer_protocol_tests`, and `glimmer_unit_tests`.
- Engine version reported `0.1.100`.
- Protocol tests passed.
- `glimmer_unit_tests.exe --filter test_vision_` passed **3/3**: CUDA parity,
  Window Attention boundary behavior in Stream2Slot and resident modes, and
  tower parity.
- Source cleanroom check `python tools/check_no_ggml.py --sources` reported
  zero issues for the candidate.

Exact Windows build commands are in
[`INSTALL_MUSE_GLIMMER_WINDOWS.md`](INSTALL_MUSE_GLIMMER_WINDOWS.md).

## End-to-end integration evidence (earlier engine build)

The following image/request test was run on the earlier integrated engine
0.1.97 build, not on the clean v0.2.48 candidate above. Keep these results
separate:

- Windows 10 build 19042, i9-9900K, two RTX 3060 Ti 8 GiB, CUDA 13.0.88.
- Muse-Glimmer 1.5 30B with Q8_0 `mmproj`; 896×896 image, 1024 vision tokens.
- Full engine request completed; encoder time was 2030.19 ms.
- GPU-vs-CPU embedding cosine similarity was 0.995624 for 1024 tokens and
  0.998521 for an 88-token image.
- The scalar and AVX2 Q8_0 reference tests covered per-block scales, negative
  values, unusual scales, row-tail padding, and existing tests.

This single-image check is functional evidence, not a broad OCR or visual
question-answering quality evaluation. The 1.985 s AVX2 result in the showcase
is a later isolated measurement and is not a clean, contemporaneous CPU/GPU A/B
comparison.

## Limits

- The performance numbers are specific to the model, projector quantization,
  image, GPU, CUDA version, engine revision, and runtime settings.
- Peak selected-GPU usage includes model and other allocations; it is not the
  vision encoder's allocation alone.
- The black benchmark image validates timing/path behavior, not recognition
  quality.
- Dynamic lending was exercised in the benchmark, but no broad recovery test
  for device-side restore failures or general quality suite was performed.
