# Source-only overflow certificates and exact INT32 compatible replay

A cheap sufficient source check admits INT32 reconstruction for every tested
window in the shared direct/one-axis/Winograd operator. Actual INT32 partial
arrays reproduce all historical INT64 integer groups and final FP32 outputs.
This removes a wide-reference storage penalty, without changing the selected
activation codes or prepared approximate filters.

## Check before receiving products

One source-scale/K group has C<=256 channels and 4×4 source positions, with
integer code magnitudes<=8128. Its compatible transformed weight coefficients
are bounded by 127; recovered spatial and one-axis coefficients are bounded by
508 and 254. These are representation guarantees, not fitted activation data.

For each source window, sum absolute source codes with three position weights:
unweighted for direct execution, weights [1, 3, 3, 1] along the transformed axis for
one-axis execution, and their outer product for full Winograd. These are the
absolute column sums of the input-transform matrix and bound the corresponding
transformed absolute sums before computing that transform.

Compare the positive sums with fixed quotients of 2^31−1 by 508/254/127. Separate
universal packet bounds cover every intermediate weighted INT8 digit term;
the completed packet/inverse prefix bounds then cover all later reconstruction.
No receiving GEMM, square root, runtime wide multiplication or error oracle
selects the width. Full-domain source counters need 25/26/27 unsigned bits;
fixed factors 3/9 use shifts/additions. Controller throughput and retained source
still require implementation and service accounting.

| Mode | Fixed sum threshold | Maximum observed source weighted sum | Certified windows |
|---|---:|---:|---:|
| Direct | 4,227,330 | 294,250 | 4,864 / 4,864 |
| One axis | 8,454,660 | 589,698 | 4,864 / 4,864 |
| Winograd | 16,909,320 | 1,186,146 | 4,864 / 4,864 |

These sufficient bounds can reject a safe input. Failure requires a wider or
otherwise validated path; it does not prove overflow. A constructed actual
4,228,120,576 result is rejected for all three modes. Bounds apply to the stated
reconstruction order and one completed source-scale group, before the existing
FP32 scaling and ordered K summation.

## Actual narrow replay

The replay uses all 48 old convolution operator inputs and 270 receiving groups.
A certificate is computed before any receiving validation product and reused
across output panels. All 8,847,360 integer group values per mode match the wide
reference. All three final FP32 modes match the historical output identities
and error metrics: 4,521,984 output words per mode. Source/grid/weight/scale
identities remain unchanged. The largest historical integer prefix is 2,638,809.

`execute(..., accumulator_bits=32)` now stores required reconstructed packets,
partial matrices, inverse stages and integer outputs in NumPy INT32 arrays.
The validator uses INT64 temporaries to detect overflow before narrowing; those
checks are instrumentation, not a deployed policy. Every typed replay work
record matches the parent except its declared accumulator width. This is a
functional reference implementation, not a faster production kernel or chip
measurement. No new tensor archives or model downloads are created.

## Memory and arithmetic boundary

A 2×2 output tile over 64 windows/N128 uses 131,072 bytes at 32 bits versus 262,144
at 64 bits. Tests verify actual output-array dtypes and byte sizes. This concerns
integer partial storage; it is not a measured reduction of total host RSS or
native hardware SRAM traffic. Existing four-byte FP32 buffer witnesses cannot
be halved again. The certificate makes a four-byte integer-partial contract
valid for these inputs; typed vector operations, stores, conversion and tags
still need the declared ISA/dataflow.

The matrix core continues to return exact small integer digit dots through the
FP32 interface before integer reconstruction. A noisy analog result or different
arithmetic contract requires separate validation. Final FP32 layer outputs
retain the existing scaling and rounding order. There is no new decoded-image
or full-model quality result: exact replay preserves the previously selected
approximate operator, not native BF16 inference.

Absolute-sum overflow bounds are established prior art, including
[A2Q](https://openaccess.thecvf.com/content/ICCV2023/papers/Colbert_A2Q_Accumulator-Aware_Quantization_with_Guaranteed_Overflow_Avoidance_ICCV_2023_paper.pdf).
Here they provide a conservative current-input guard for a compatible execution
reference; a new bounding theorem or PhD novelty is not claimed. A useful next
comparison must include source observers, scale barriers, result lifetimes and
strong four-byte baselines. [Spatial residual results](2026-12-07-cross-domain-winograd-digits.md)
show why fewer array products alone do not select a useful architecture.

## Evidence

The [immutable capsule](statistics/2026-12-07-compatible-int32-receiver/README.md)
retains all per-window certificates, complete narrow replay and bounded resource
records. 342 combined tests and Ruff on 12 changed Python files pass. All Torch
runs in this capsule use 3GiB/no swap and live host-space guards, with zero OOM.
One old input family/two captures does not establish a population certification
rate. Positive certificates remain conditional guarantees for each admitted
input under the specified format and arithmetic assumptions.
