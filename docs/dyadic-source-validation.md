# CUDA source-codec validation

The engine provides the low-level integer CUDA implementation and optional
Torch C++ adapter. The Python oracle remains here in `continuation_codec.py`;
model-specific wrappers remain in this repository. The engine is pinned by
its submodule revision. No additional Python package is required.

Build the engine's optional adapter using its documented toolchain and the
pinned environment. A separate CMake output directory such as `build-codec`
keeps an existing runtime library unchanged during frozen experiments.

Run the independent complete-byte tests with an explicit built library:

```sh
TIE_CODEC_LIBRARY="$PWD/deps/tensor-inference-engine/build-codec/libtensor_inference_engine_torch.so" \
    .venv/bin/python -m pytest -q tests/test_dyadic_source_cuda.py
```

The thirteen tests cover all65,280 finite BF16 words as cell maxima, mixed
magnitudes/signs, subnormals, integer ties, all five source-cell sizes,
global odd header packing, strict/deferred nonfinite validation, current
streams, CUDA Graph replay, empty input and Meta allocation. Three producer-grid cases also
cover channel grouping, odd global header pairing and exact receiving codes at
8, 7 and 6 bits. The independent
reference uses FP64 for original BF16 values. Code, continuation and packed
range-header bytes must agree exactly; numerical closeness is insufficient.

The native codec returns one packed side bit per source value and12-bit
range classes, globally paired into three-byte words. The oracle's ordinary
maximum-header wrapper is used to calculate source codes; range classes are
packed globally in the test to match the low-level contract. Per-pixel odd
header padding would produce a different representation and is rejected.

These tests validate packed source encoding and the Python producer/receiver
integration. They do not validate a native indexed-im2col/receiving kernel,
persistent buffer liveness, arbitrary BF16 reconstruction, model quality or
hardware energy. Complete-model replay is recorded as separate evidence. GPU throughput describes research implementation
performance and must not be reported as target-chip cycles.
