# Compatible integer Winograd weights: first distortion gate

The constrained preparation preserves one spatial3×3 operator while keeping
its16 F(2,3) transformed coefficients in symmetric INT8. It improves on a
common-scale independently rounded control, but loses accuracy to ordinary
spatial INT8 and independently scaled transformed INT8. This is an enabling
control for exact mode comparisons, not a selected optimization or task result.

## Mechanism and established work

For the standard4×3 weight transform G, z=(-1,1,1,-1) satisfies z^T G=0.
A compatible transformed filter U therefore satisfies U z=0 and z^T U=0.
With L selecting the first row, the difference of the middle rows, and the last
row, L G=I and Q=L U L^T recovers an integer spatial filter. Conversely the
validated null constraints give U=G Q G^T. A common prepared step s represents
the same kernel sQ in both domains. Q can require10 bits even when U is INT8.

Conjugating U by diag(z) turns the constraints into zero row/column totals.
The prototype floors normalized transformed coefficients and chooses a binary
round-up mask preserving those totals. All65536 binary4×4 masks form16145 margin
classes; the largest has90 candidates. Choose minimum spatial-kernel SSE within
this floor/ceil family. Resolve ambiguous floating boundaries exactly and forbid
rounding integral entries upwards. This is not a global optimum over scales or
all integer filters.

Controlled rounding is established mathematics:
[Knuth1995](https://arxiv.org/abs/math/9504228v1). Cross-domain model preparation
is also established:
[Choi et al.2018](https://arxiv.org/abs/1805.08303v2) use joint regularization,
quantization/codebook fine-tuning and domain-specific pruning. Neither rounding
nor spatial/Winograd compatibility alone is a novelty claim.

## Measured sample

Use the existing pinned BF16 SANA decoder weights. Select1024 filters without
replacement from each of24 layers,24576 total, with a fixed seed. All ranges
are computed over complete O/K256 groups. Compare each filter as an exact
linear map from16 source positions to4 output positions, covering all input
impulses. No activation calibration or retraining is used.

| Preparation | Sample-pooled operator relative L2 | Filters inconsistent with recovered3×3 kernel |
|---|---:|---:|
| Spatial INT8 | 0.01396994 | 0 |
| Coarse spatial limit14, scaled integer transform | 0.12430865 | 0 |
| Independent transformed INT8, common step | 0.02567893 | 22377 |
| Independent transformed INT8, coordinate steps | 0.01516098 | 24576 |
| Constrained transformed INT8, common step | 0.01940732 | 0 |

The coarse limit14 control guarantees narrow transformed codes but is much less
accurate. Ordinary spatial INT8 remains compatible algebraically, with a wider
scaled transformed kernel. Coordinate-scale INT8 has better distortion than the
new control; its recovered spatial filter generally represents a different
operator. Inconsistency here is not a statement that its inference is invalid.

The pooled sample weights layers equally by sampled filters and reference
coefficient energy. It is not a whole-layer/execution-weighted estimate. No
ranking against previous captured-activation L2 values is valid from this table.

## Independent checks and next decision

The checker imports neither quantizer nor screen. It reconstructs all393216
floors with integer/rational arithmetic, enumerates admissible masks through
row subsets, verifies minimum spatial SSE, reconstructs all impulse coefficients
through explicit signed loops, and checks all120 case records and pooled values.
Unit tests include all16 input impulses, exhaustive mask margins, zero/range
boundaries, corruption and feasible-but-inferior rounding rejection.

The first audit's pooled summation mismatch and corrected successful replay are
retained in the [complete evidence](statistics/2026-12-06-compatible-winograd-weights/README.md).
The native screen peaked at751404KiB RSS; these CPU resources are unrelated to
target cycles or energy.

Next compare current activation views and actual digit work for direct,1D and2D
Winograd under the same prepared operator. Charge wide spatial weights, source
alignment, intermediate integer ranges, conversions, reconstruction and memory
lifetime. Continue only if this enables a useful work/quality/resource frontier;
exact compatibility does not guarantee such a frontier. Final network quality
and real hardware energy remain separate checks.

## Reproduction

At source6a9f42f2, with the existing hash-bound inputs and checkpoint available:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_compatible_winograd_weights.py --work results/spatial-winograd-digits-20261205/report.json --output results/compatible-filter-screen-20261206
```

At source62e6f945:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/audit_compatible_winograd_weights.py --source results/compatible-filter-screen-20261206/report.json --output results/compatible-filter-audit-v2-20261206
```

Use fresh output paths; bounded process invocations and the initial failed audit
remain in the capsule. No download is performed by either driver.
