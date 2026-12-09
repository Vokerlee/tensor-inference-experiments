# Carry and normalization observation evidence

The hash-bound ZIP retains all numerical prototypes and public replays for the
finite-product bounds, simple carry controls and paired normalization separator.
It includes original weak/indistinguishable controls as well as the separating
case. No model or activation download is required.

`manifest.json` identifies every member and dataset, pins the public code
revision and hashes all nine source/helper files. The complete capsule keeps
all exact rational predictions, product-row maxima, width arrays, launch input
registers, output words, generated CUDA/PTX and resource profiles. The first
packaging attempt assumed an `arrays` field absent from one report schema;
its failure record is retained. Explicit member mapping fixed packaging without
changing numerical data. Original logs and prototype sources remain preserved.
The first exhaustive-cover launch was rejected by the clean-source guard before
computation; the unchanged-source retry and its complete masks are also retained.

## Independent CPU audit

From the repository root in the existing pinned NumPy environment:

```sh
python reports/statistics/2026-12-09-normalization-observability/audit.py
```

The audit imports no producer or Torch. It reconstructs source-product bounds
by exact predecessor search, all 10,240 width cases and all 96 rounding-model
comparisons. For rounding it uses an independent host-RNE plus adjacent-float
reference and verifies that the rational inputs first fit binary64 exactly.
It reconstructs the native matrices from retained packed registers according
to the PTX fragment layout and checks every one of the 4,992 output words.
It also compares original and public numerical arrays, including the first
two-case separator prototype and its three-case extension.
For all 8,388,608 FP32 addends in [1,2), it checks every retained match-mask byte
using an independently derived exact period and the independent IEEE reference.

The register-layout source is NVIDIA's
[m16n8k16 fragment specification](https://docs.nvidia.com/cuda/parallel-thread-execution/#matrix-fragments-for-mma-m16n8k16-with-floating-point-type).
Register fields are recorded immediately before the kernel launch; the audit
does not infer their values from matching output numbers.

## Producer replay

Use the source revision in `manifest.json`, with the existing requirements.
The arithmetic probes require no CUDA; the two instruction probes require a
compatible NVIDIA device and the already pinned NVRTC runtime.

```sh
python scripts/probe_finite_product_carry.py --output results/carry-bounds-replay
python scripts/normalization_separator.py --output results/paired-math-replay
python scripts/probe_separator_query_count.py --output results/query-count-replay
python scripts/probe_carry_instructions.py --output results/carry-controls-replay
python scripts/probe_normalization_separator.py --output results/paired-native-replay
```

Actual runs used 3 GiB maximum memory, a 2560 MiB high watermark, no swap,
two CPU equivalents and a live host-space guard. Native probes allocate only
512 bytes of output storage, in addition to the CUDA context/compiler state.
All input matrices are constructed; no network, weights or simulator is run.
Existing dependency pins are inherited from the engine requirements and are
not duplicated here.

## Observation scope

The native device is an RTX 4070, SM89, with driver version 13030 and NVRTC
12.8. The 36 simple controls cover FP16/BF16; the three paired/control cases use
FP16. Larger fused groups in the parametric construction are exact mathematical
models, not native hardware measurements. Templates use the engine's four-space
CUDA formatting rules.

The paired signature excludes a fixed IEEE binary32 intermediate family.
An adequately wider intermediate remains observationally equivalent. No
physical-width identification, simulator acceleration, chip-energy saving or
neural-quality result is claimed.
