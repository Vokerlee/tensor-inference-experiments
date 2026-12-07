# Spatial source digits versus transformed Winograd digits

The tested spatial-residual variant is a weak current candidate. It preserves
the encoded integer operator and can reduce array work, but replaces a small
number of transformed sparse updates with millions of spatial weight-row uses.
Its apparent gain depends strongly on omitting those data movements.

## Matched inputs and controls

Reuse all 48 frozen SANA decoder operators, two earlier inputs and 76 current K
source groups. Producer codes, common exponents and compatible quantized weights
are unchanged. Independent per-coordinate Winograd quantization is excluded:
its coefficients need not represent a spatial3×3 filter, so it would not define
the same operator in both paths.

The hybrid splits each source code into balanced LOW6/7/8 and an exact integer
residual. LOW uses Winograd; the residual uses spatial weight-row contributions.
All393,216 sampled original channel/filter contribution values match direct
integer references for each variant. Unit tests additionally execute complete
multi-channel/multi-output products. This is not a full modified decoder run.

Strong transformed-domain controls include exact common-power-of-two removal
and fixed sparse limits 0/1/2/4. The independent audit checks all 2,432 controls,
2,490,368 transformed rows and spatial fanout counts without importing the
candidate split/transform/count routines. It reproduces historical source hashes
and unnormalized dense work. All reported alternatives remain in the capsule.

## Work and traffic tradeoff

The table pools both inputs and repeats receiving work over the actual N128
output panels. The baseline uses exact dyadic normalization and sparse limit 4.
Hybrid main paths use the same normalization/limit. Spatial row uses are extra.

| Control | Array vectors | Transformed W8-row uses | Spatial weight-row uses |
|---|---:|---:|---:|
| Strong transformed baseline | 277,380 | 158,792 | 0 |
| LOW6 + spatial residual | 221,824 | 0 | 24,856,606 |
| LOW7 + spatial residual | 249,130 | 143,150 | 7,927,917 |
| LOW8 + spatial residual | 277,125 | 201,631 | 2,071,957 |

A signed LOW6 range [-32, 31] maps through these F2 input matrices into [-128, 126],
so one full signed byte suffices. All 65,536 endpoint assignments verify the
range. That removes a possible transformed HIGH plane but does not make the
spatial residual cheap. LOW7/8 can still require transformed HIGH work. Source
modular splitting can also disrupt spatial cancellation.

An isolated F2 window contributes 36 source-to-output/tap incidences, rather than
144: one 4×4 source window produces 2×2 spatial outputs. The independent audit
uses the corresponding position multiplicities. Coefficients other than+/-1,
residual accumulation, merging, INT64 state and both weight representations
remain additional costs, not free sparse execution.

## Conditional cost ratios

A diagnostic two-resource model assigns cost R to each array vector and unit
cost to one 128-byte W8 row use. It compares every fixed baseline, including
normalization choices. It excludes vector arithmetic, integer width, setup,
classifier, CTZ and buffer/port costs on both sides. Equal array-vector costs
are assumed; real digit activity can change their energy. These are conditional
model thresholds, not necessary physical-energy bounds or chip timing.

| Hybrid | Minimum R to beat every fixed baseline, optimistic 128B spatial rows | With unpacked 256B I16 spatial rows |
|---|---:|---:|
| LOW6 | >444.56 | >891.97 |
| LOW7 | >280.08 | >560.71 |
| LOW8 | >8,293.32 | >16,418.64 |

Compatible spatial weights can need more than eight bits. The 128B alternative
is an optimistic payload scenario, not an implemented format. LOW8 never
minimizes this model across the complete tested baseline/hybrid set. All points,
intervals and the earlier summary revision are retained. The model cannot rule
out every architecture; it does justify deprioritizing this current variant
until a concrete cost advantage survives weight, vector and memory service.

The complete operator remains a useful comparison invariant. These negative
results constrain an execution choice, not every Winograd or quantization idea.
The separate [INT32 receiver study](2026-12-07-compatible-int32-receiver.md)
removes an unnecessary wide-storage assumption for these same inputs.

## Evidence and resources

The [immutable capsule](statistics/2026-12-07-cross-domain-winograd-digits/README.md)
contains the complete screen, independent audit, both conditional summaries and
resource records. No model or activation/output tensor copies were written.
Torch/source probes use 3GiB/no-swap/two CPU cores and live 4GiB Windows-free-space
guards. The initial mixed test mistakenly received a 200MiB NumPy budget before
a lazy Torch import; its live cap was corrected to 512MiB without restart or OOM.
Affected tests and the final 342-test integration suite passed under 3GiB. Pure
NumPy summaries used 200MiB. Counter values are not accelerator clock estimates.
