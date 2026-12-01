# Native receiving-grid validation

The pinned engine provides generic indexed gathering from the packed source
format. Model-specific source grids, convolution indices and numerical policies
remain in this repository. No new Python dependency is required.

Use a separate native build directory, preserving existing libraries during
frozen experiments. Run the independent tests with an explicit built library:

```sh
TIE_GATHER_LIBRARY="$PWD/deps/tensor-inference-engine/build-recode/libtensor_inference_engine_torch.so" \
    .venv/bin/python -m pytest -q tests/test_dyadic_gather_cuda.py
```

Thirty-five primitive tests compare returned integer codes and binary exponents against
direct FP64 rounding of original BF16 source values. Every finite BF16 word
appears as a source-cell maximum; all supported group/K combinations and
INT6/7/8 receiver widths are covered. Other cases include nonmonotonic/repeated
indices, complete implicit-zero cells, odd source-header pairing, mixed
magnitudes, ties, multiple K blocks, empty/Meta shapes, invalid indices/headers/
codes, current streams and CUDA Graph count reset.

These tests use the independent Python source encoder. They do not generate
expected receiving codes by re-rounding the stored INT8 values, which would
miss double-rounding errors. Existing codec and native-GEMM tests passed in
the same library process. Three additional producer-grid integration tests
verify all receiving candidates and exact temporary-index capacities: 56 tests
in total. Tests record numerical contracts;
CUDA duration does not measure target-chip timing or energy.

Producer-grid integration uses `use_source_receiver_backend` and keeps
coordinate generation in the experiments repository. The Wan runner exposes
`--source-receiver-backend engine` for producer continuation9 placement;
header-selected mixed receiving grids retain their separate Torch path.

The native interface reads an explicit INT64 cell-index tensor. Its temporary
storage and reads must be counted by integrations; a structured hardware
address generator is a separate implementation choice. Complete native
receiver model replays and physical bank/pipeline validation remain separate
from this primitive-level result.
