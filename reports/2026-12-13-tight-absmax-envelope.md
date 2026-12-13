# Tight dynamic scales require their own error and composition contract

**Status:** frozen finite falsification passed on the first attempt at
`e4c93f1b259ae56a7b22e642a63cbd593b581275`;
[run49106721894](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49106721894).
General proofs, priority and useful physical savings remain separate.

## Question and baseline

The inspected `common_k_precision.symmetric8` code uses an upward normal FP32
scale containing `M/127`. It does not choose a covering power of two.
Consequently earlier dyadic inclusion/laminar rules cannot simply be transferred.
The actual source/affine providers were not changed or imported by this check.

For the ideal narrow codebook `[-q,q]`, exact scale `M/q` and exact real decoding,
the new analysis computes the maximum source reconstruction error over supplied
independent real intervals. Isolating one coordinate and the other coordinates'
maximum reduces the problem to a polygon. Four endpoint residuals plus at most
one selected midpoint ray per coordinate suffice. Top-two extrema preprocessing
keeps the logical work linear in the number of coordinates, independent of q's
number of levels. Rational bit complexity and hardware service are not counted.

The strong inexpensive baseline is half the largest possible step. An independent
oracle checks every polygon boundary intersection with EVERY zero/midpoint ray;
it does not use the candidate's reduced ray selection. Every reported maximum
also has a source witness whose actual reconstruction error is checked.

## Complete frozen results

| Check | Result |
|---|---:|
| Unit tests | 8 passed |
| Scalar/pair/triple grid boxes, all declared combinations | 5,140 |
| Directed boxes, including two width128 controls | 5 |
| Candidate/oracle/witness agreements | 5,145 |
| Strict improvements over the halfstep upper bound | 986 |
| Candidate endpoint residuals / midpoint tests | 41,476 / 10,369 |
| Emulated finite groups / source values | 84 / 1,932 |
| Rejected subnormal-scale cases | 6 |
| Complete nested-source states | 2 |
| Corrupted records independently rejected | 4 |

These are designed-domain counts, not neural-network activation frequencies.
The real interior-scale control has q7, source `(1,t)`, t in `[11/10,13/10]`:
the worst error `1/11` occurs at t=`14/11`, exceeding error `1/14` at the
largest scale. This rational interior source is not a native BF16 witness.

For the finite controls, exact rational IEEE emulation checks binary64 division,
upward FP32 scale, direct RN32 division, integer RNE and RN32 reconstruction.
The tested error bridge is the conservative `8uM+2sigma`, u=`2^-24`,
sigma=`2^-149`, relative to ideal tight scaling, under normal-scale/no-overflow
admission. It is not a backend conformance check or an exact native-box envelope.
q255 is a mathematical code-bound control, not a native signed INT8 mode.

With q127 and tolerance `3/512`, the complete two-word BF16 source
z in `{1,129/128}` gives opposite failure flags for nested scopes `(z,2)` and
`(z,2,127)` even in the emulated upward-FP32 pipeline. Laminar scope geometry
therefore does not alone give a common adverse source for this codec.

A separate tie control gives different decoded values0/1 for input1/2 under
negative scale and a unit zero-point shift, despite equal reconstruction sets
and equal absolute errors. Grid geometry, norm error and exact decoded data
are different observables. No offset/full-codebook equivalence is inferred
for the existing zero-point8 provider.

## Evidence, reproduction and limits

The [complete evidence](statistics/2026-12-13-tight-absmax-envelope/README.md)
retains all five capsule members, every source witness and native-control row,
the full hosted log and eight source hashes. Its capsule is66,597bytes.
At the immutable tag, the sparse workflow documents the exact reproduction
commands and pinned Python3.12.16; no extra requirements or model downloads.

Hosted tests/producer/auditor used respectively0.08/0.58/10.70CPU seconds,
0.12/0.60/10.71wall seconds and17,352/28,656/22,448KiB maximum RSS.
These are verification costs, not device or simulator performance.
Local work preserved text/metadata/hash bytes without numerical execution.

Source intervals and Cartesian independence must be justified and paid for.
This analysis does not construct reference GEMM bounds for free. It does not
cover source correlations, affine zero points, FTZ, receiving integer-GEMM
scaling/accumulation, task quality, hardware timing or energy. A width128
logical source box does not establish a physical feeder/port implementation.
Future use must compare the complete direct-trial/halfstep paths and charge
observation, retention, commit timing and continuation, without forcing a
dyadic codec solely to fit an analysis theorem.
