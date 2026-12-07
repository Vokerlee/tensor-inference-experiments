# Bounded sparse correction preserves the FP32 array-output interface

The new receiver can carry its exact integer-valued correction through FP32
without an external I32 result port. A full replay preserves every previously
recorded call dictionary, including partial/final hashes, six old baselines,
source fields, BF16/native/gate metrics and work counts. This closes a
numerical interface requirement, not a physical throughput or energy claim.

## Explicit arithmetic domain

For one K group, let `l_k` be a signed-byte LOW code, `h_k` its sparse HIGH
coefficient, `w_k` a signed-byte weight, and `c` the row center. The selected
integer value is `q_k=l_k+256*h_k+c`. The existing source contract enforces
K<=256, |l_k|<=128, |w_k|<=128, at most4 nonzero HIGH coefficients with
|h_k|<=2, |c|<=383 and |q_k|<=510.

For one output coordinate, define `B=sum(l_k*w_k)`, `H=sum(h_k*w_k)` and
`S_W=sum(w_k)`. Then:

| Integer quantity | Maximum absolute value |
| --- | ---: |
| B | 4,194,304 =2^22 |
| H | 1,024 |
| 256H | 262,144 =2^18 |
| c*S_W | 12,550,144 <2^24 |
| B+256H | 4,456,448 <2^23 |
| B+256H+c*S_W=sum(q_k*w_k) | 16,711,680 <2^24 |

Binary32 represents all integers through2^24 exactly. Given an exact I8 LOW
dot encoded as FP32, HIGH's at most four small integer products/additions,
the power-of-two shift, offset product and ordered additions therefore remain
exact under RNE binary32 arithmetic. Source/weight scaling still follows the
original FP32 order, then K-group accumulation and bias addition. Do not merge
all K16384 integers before scaling: the stated bound would no longer apply.

The port uses positive zero for an integer-zero LOW result. That convention
is explicit and tested; negative-zero LOW is rejected by the reference guard.
The guard scans and final I32 hashes are offline validation, not additional
live precision observers or an I32 output-port requirement.

These are established binary32 integer-exactness properties, not a new theorem.
The useful outcome is compatibility with the specified128-FP32/512B array
result interface under this bounded query/weight contract.

## Implemented live arithmetic and actual verification

`fp32_integer_retirement.merge` returns FP32. The optional FP32 receiver path
keeps the LOW port value in that type, forms HIGH correction and center*SUMW
in FP32, merges them and uses the result directly for source scaling. The
previous I32 reference remains the default. Prepared weight sums may originate
as I16 metadata; their exact FP32 conversion is separate from the result port.

All twelve frozen real-weight LTX calls reproduce their entire prior call
records exactly. The unchanged independent auditor imports no producer or
sparse receiver: all196,608 new-policy output words,7,864,320 integer words,
partial chains, BF16/native/gate metrics and service counters match. Six entire
native weight tensors and their prepared W8 banks are reverified. Thirty-eight
focused tests include the16,711,680 limit, cancellation, simultaneous offset/
HIGH, canonical zeros, nonintegral/invalid input and final-bound rejection.

The [immutable capsule](statistics/2026-12-07-fp32-retirement/README.md) contains
all statistics, source snapshots, tests and resource records. Both actual runs
use200MiB/no swap/one CPU, with zero OOM events and no Torch/downloads/tensor
copies.

## Limits and next research gate

Correct I8 arithmetic is a proposed core contract. FP8 cannot generally encode
all signed-byte integers exactly; analog/photonic dot products have a separate
error budget. A custom device that deviates from the assumed product/addition
arithmetic needs its own validation. This replay is not a hardware experiment.

The [preceding FFN quality/work tradeoff](2026-12-07-header-endpoint-receiver.md)
is unchanged, including the stronger affine9 comparator and extra sparse work.
Conversion-free numerical compatibility does not price FP32 versus I32 ALUs,
correction ports, tags, bank pins, holding buffers or partial-sum SRAM.
The earlier [early-join analysis](2026-12-07-early-join.md) already shows why
hiding correction latency can increase retained state. Reuse that evidence
rather than assuming an unbounded queue or a free early-correction FIFO.

Next separate capacity-saving partial-state controls from exact fixed-address
traffic codecs, and account for complete ARG/RESULT lifetimes. Four sampled
rows cannot establish native M256 utilization. Lower-precision accumulation
changes the numerical sequence and must be measured independently; exact FP32
retirement here provides its reproducible reference.
