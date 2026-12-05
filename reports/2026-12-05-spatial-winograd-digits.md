# Exact wide-plane execution changes the spatial F2 opportunity

On the same two SANA/DC-AE inputs and48 frozen operators, executing wide
transformed values as explicit INT8 digits avoids the near-total rejection of
the [affine-only path](2026-12-05-spatial-affine-winograd.md). The simpler
endpoint-factored variant without offsets saves32.438%/31.464% of sampled
matrix vectors against the **same quantized** direct convolution. Independent
replay confirms all912 cases and1488 selected integer-output column witnesses.
This is worth a quality and memory-cost follow-up, not a measured energy gain.

## Algorithm and arithmetic contract

Keep the existing regional A8/W8 source/weight encodings: current containing
POT scales, a common source scale per6×6 region/live K group, and a prepared
weight scale per output column/K group shared over nine taps. No activation
calibration or further transform quantization is performed. The source contract
is coarse regional encoding, not an already demonstrated global producer grid.

Factor known endpoint powers of two out of H=2G before forming weight banks.
Their per-plane factors1/2/4 return in the inverse. This is a stronger known
integer basis, not an optimization that learns new weights. Optional affine
offsets use the previously tested scalar/vector corrections.

For each transformed integer v, form two signed INT8 digits:

```text
|v|<=127: low=v, high=0.
otherwise: high=floor((v+64)/128), low=v-128*high.
v=low+128*high exactly.
```

A product is the sum of low×low,128·low×high,128·high×low and16384·high×high.
Every nonzero operand-digit pair costs another INT8/K256/N128 product. The
selector uses current source-digit presence and prepared weight-digit presence,
compares this count with packed direct convolution and falls back when it does
not save vectors. These are counted **main computation terms**; no receiving
GEMM is issued merely to make a controller decision. Weight/source zero planes
and actual output panels are included.

After integer reconstruction and the spatial inverse, the result equals direct
convolution of the declared integer codes. The audit uses INT64 for its exact
output witnesses. FP32 alone cannot represent all reconstructed integers;
native FP32/BF16 bit identity, cross-group dequantization order and analog MAC
accuracy are separate contracts. A physical implementation needs a suitable
integer reconstruction/inverse and explicitly priced conversions. Proposed
INT8/K256/N128 is distinct from the existing FP8 mode.

## Work and strong controls

Each input has284778 zero-aware direct sampled vectors. The direct comparator
packs nine live taps before K256 padding; it does not pad each tap separately.

| Source / weight offsets | Uniform basis: saved vectors0 /1 | Endpoint-factored basis: saved vectors0 /1 |
|---|---:|---:|
| None /none | 62548 /59210 | 92376 /89603 |
| DC plane /none | 64832 /61716 | 95094 /92399 |
| All overflowing source planes /none | 68458 /66850 | 98889 /97431 |

Both-operand offset variants are also retained. Even after endpoint factoring,
requiring every transformed operand to fit a single INT8 plane saves zero
original-panel vectors here. The wide digit terms, rather than factoring alone,
enable this path. This does not make generic digit arithmetic a new method.

More complex offsets offer modest extra count reductions. The factored/DC
source variant requires851734/836253 source-offset scalar multiplications;
all source planes require1283225/1486627. The no-offset control needs neither
these products nor dynamic midpoint offsets and is the first implementation
candidate for further evaluation.

### Most savings do not require fine-row compaction

The stronger coarse control executes every live digit pair for **all** rows of
a cohort, then chooses direct or F2 for that whole cohort/output panel. It
does not compact individual high-digit rows within that cohort. Both choices
are free vector-count admissions; their collection/setup is not priced here.
For the factored/no-offset case:

| Recorded cohort rows | Result vectors0 /1 | Saved vs direct0 /1 |
|---|---:|---:|
| 1, fine-row control | 192402 /195175 | 32.438% /31.464% |
| 4, one actual adjacent region | 200152 /205486 | 29.716% /27.843% |
| 8 | 208346 /215596 | 26.839% /24.293% |
| 16 | 218720 /225510 | 23.196% /20.812% |
| 32 | 231214 /237826 | 18.809% /16.487% |
| 64 | 242312 /244468 | 14.912% /14.155% |

Fine rows add only7750/10311 saved vectors over cohort4:2.72/3.62 percentage
points of direct work. Crediting all32% to a sophisticated adaptive controller
would be incorrect. Larger cohorts concatenate recorded, potentially distant
regions and are diagnostic orders, not proved physical schedules. Small
cohorts may instead require frequent weight programming; that is not free.
All5472 cohort comparisons remain in the evidence.

## Memory and quality gates still required

The factored/no-offset representation has10635/11490 nonzero source high
digits out of8945664 values, and1225268 weight high digits out of65536000.
Scalar sparsity does not imply equally sparse matrix vectors, transactions or
bank programming. Full-plane source recentering can increase high-digit
population while still reducing some row/plane counts; tail count alone is
not a sufficient objective.

All prepared nonzero digit-bank payloads total119472128 bytes across the
sampled layer/group alternatives, versus36864000 direct quantized weight
bytes. These aggregate payloads are **not simultaneous residency or compulsory
traffic**. Unused banks may be omitted, while direct fallbacks still require
original weights. The additional banks, source transforms/quantization, digit
construction, shifts/adds, inverse state, ports, compaction and programming
must be compared at finite cohort sizes. SRAM residency does not imply that
a digital/photonic multiplier has already programmed those weights.

Next compare complete frozen operator outputs against existing FP64 references
and post-transform F2 linear/POT controls, then check bank/capacity amortization.
Exactness relative to coarse A8/W8 codes does not establish their fidelity to
original BF16 activations or final image quality. Broader neural models and
whole-network tests should follow a favorable inexpensive gate.

Existing alternatives include [RNS Winograd](https://arxiv.org/abs/2007.12216v1),
[WRA-MF bit-decomposed Winograd](https://www.mdpi.com/2079-9292/12/24/4943),
[Bit-Pragmatic live bit skipping](https://arxiv.org/abs/1610.06920v1) and
[two-sided affine MAC hardware](https://patents.google.com/patent/US10977001B2/en).
Their distinct range, arithmetic and hardware contracts need matched controls;
generic splitting, zero bypass, exact integer Winograd or affine correction
is not a novelty conclusion. No published results are reproduced by this screen.

## Retained evidence and reproduction

[Capsule](statistics/2026-12-05-spatial-winograd-digits) preserves48 logical operator attachments (42 unique NPZ files),
all three reports and logs, including weak/uniform modes. Parent sources and
the pinned checkpoint are hash-bound rather than copied. Public run revisions:
27f356db producer,396ddd99 independent audit,86447a50 cohort controls.
The producer's frozen limitation says independent replay was pending when it
ran; the separately retained completed audit resolves that pending check.
Twenty-nine relevant tests pass. NumPy2.5.4, Torch2.11.0+cu128 and
safetensors0.8.0 reuse the existing pinned environment; all work here is CPU.
Maximum RSS:785384/975984/40168KiB for probe/audit/cohort reporting.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_spatial_winograd_digits.py \
  --capture results/sana-discovery-common-winograd-observer-20261202/report.json \
            results/sana-followup-common-winograd-observer-20261202/report.json \
  --output results/spatial-winograd-digits-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_spatial_affine_winograd.py --digits \
  --source results/spatial-winograd-digits-replay/report.json \
  --output results/spatial-winograd-digits-audit-replay
.venv/bin/python scripts/report_spatial_winograd_digits.py \
  --source results/spatial-winograd-digits-replay/report.json \
  --audit results/spatial-winograd-digits-audit-replay/report.json \
  --output results/spatial-winograd-digits-cohorts-replay
```
