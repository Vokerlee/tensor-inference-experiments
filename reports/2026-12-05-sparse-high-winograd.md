# Sparse high-weight correction preserves outputs but shifts the bottleneck

Replacing all high-weight digit banks by sparse vector corrections removes
33.34%/33.91% of matrix vectors from the existing regional linear8 execution.
It also requires 2.284/2.310 million padded vector correction steps, versus
67878/70522 removed matrix vectors. Fixed-slot gather obligations are larger
still. Wholesale replacement is therefore an unfavorable service tradeoff
unless a materially different sparse execution resource is supplied. Small
prepared-degree thresholds have much lower overhead and much lower coverage.

## Exact substitution and scope

The operands and original fast/direct row selector are identical to the
[regional linear8 control](2026-12-05-spatial-linear-controls.md). Each F2
coordinate splits integer source and weight codes into low/high INT8 parts.
The ordinary array path computes all four part pairs. The alternative retains
both low-weight products and replaces the two high-weight products with one
wide-source, sparse-high-weight correction, scaled by 128. Reconstruction and
inverse remain INT32; no additional receiving matrix product chooses a route.

Prepared weight columns use ELL slots: one source-channel index and high-weight
value per output lane and slot, padded to 128 lanes. The actual serialized
packet contains two UINT16 header fields followed by UINT8 indices and INT8
values. Each slot executes a gather, integer multiplication and accumulation.
Prepared maximum column degree selects thresholds 0, 1, 2, 4, 8 or unrestricted.
The original fast/direct subset stays fixed to isolate this substitution; a
jointly optimized selector is not implemented here.

Across all six routes, 53084160 integer output values match the parent arrays.
The parent scales, accumulation order and bias are not changed. This preserves
the existing frozen-operator integer result rather than creating a new accuracy
point. It is not a changed-network or custom/analog arithmetic validation.

## Actual work and stored representations

Each input includes the same 24 operators. Matrix vectors include all remaining
part products and original direct fallbacks. Vector steps include zero padding.

| Maximum prepared degree | Matrix vectors, input 0 / 1 | Removed matrix vectors, input 0 / 1 | Sparse vector steps, input 0 / 1 | Array banks + ELL packets, bytes per input |
|---|---:|---:|---:|---:|
| 0, original array path | 203591 / 207966 | 0 / 0 | 0 / 0 | 120913920 |
| 1 | 202935 / 207253 | 656 / 713 | 443 / 448 | 119711124 |
| 2 | 202102 / 206324 | 1489 / 1642 | 1585 / 1600 | 119066084 |
| 4 | 200178 / 204212 | 3413 / 3754 | 6824 / 6848 | 117791364 |
| 8 | 197454 / 201366 | 6137 / 6600 | 21551 / 21926 | 114996716 |
| Unrestricted | 135713 / 137444 | 67878 / 70522 | 2283695 / 2309528 | 86153960 |

Unrestricted routing retains 70778880 array-bank bytes and adds 15375080 ELL
packet bytes. The 1530 nonempty high-weight banks per input have 3072322
nonzeros and a maximum column degree of 194. These tails matter: sparse
coefficient density alone does not determine padded vector work. Degree 1
covers only about 0.32–0.34% of original matrix work; degree 8 about 3.01–3.17%.

Payloads sum prepared representations across sampled operators, not compulsory
traffic or simultaneous residency. The unrestricted route touches 1023 active
high-bank obligations per input, while degree 1 touches seven. The raw report
names this field `active_removed_high_bank_loads`; it counts active bank
obligations in this cohort, not observed physical loads or cache misses.

## Charge the removed array path's reconstruction too

Sparse steps must not simply be added to matrix counts while ignoring arithmetic
removed from the original part recombination. Every removed LH/HH vector also
removes its integer shift and accumulator addition. The correction instead
adds its sparse slot operations and one final shift/add per active row.

For input 0, under an explicitly hypothetical ISA with both fused integer
multiply-accumulate and fused shift-accumulate, degree 1 adds 230 net vector
arithmetic operations while removing 656 matrix vectors; unrestricted routing
adds 2271417 net vector arithmetic operations while removing 67878. Under
separate instructions with the first zero-accumulator addition elided, the
corresponding arithmetic deltas are 17 and 4487234. These counts compare
declared primitive implementations; they are not target cycles or energy.
Widths, gather latency, issue rates, existing inverse work and instruction
support remain necessary inputs to a schedule.

The unrestricted route also has 3177801/3214766 fixed-slot source-read rounds
under the optimistic 128-bank, one-INT16-word-per-bank, perfect-address-multicast
contract. Without multicast those counts become 7150998/7257673. Slot order is
fixed and no cross-slot reordering is assumed. The counts are obligations under
that model, not an implemented gather fabric. Source-wide storage/decode,
operand delivery, preparation, output state and setup are still additional.

Small-degree corrections may be useful when avoiding a bank admission is
valuable, but their small coverage does not explain the unrestricted result.
Compressing high banks for storage and expanding them for ordinary array
execution is a separate alternative; the present VPU experiment does not
measure that decoder, its write traffic or its programming cost.

## Established formats and verification

ELLPACK padding and ELL/COO hybrid selection are established; see Bell and
Garland's [NVIDIA technical report, Sections 3.2, 3.5, 4.2 and 4.5](https://www.nvidia.com/docs/IO/66889/nvr-2008-004.pdf).
The historical GPU threshold and timings do not transfer to an array/vector
backend. Neither a standard sparse format nor the digit identity is a novelty
claim here.

An independent audit imports no new producer executor, compiler, transform or
selector. It recomputes 8847360 canonical integer values by direct convolution,
checks all 4320 serialized packets and every current routing/padding/bank ledger,
and binds all 53084160 reported route output values by identity to those parent
results. It does not invoke the sparse executor a second time. Twenty-four
focused tests cover actual sparse execution, complete results, original
fallbacks, partial panels, source bounds and packet corruption.

Public source `41974c36` produced both reports. Maximum RSS: 844900 KiB probe,
897176 KiB audit. All jobs ran sequentially with two CPU threads, bounded memory
and cached models. CPU runtime is not target runtime. The
[capsule](statistics/2026-12-05-sparse-high-winograd/README.md) retains all 48
logical program containers, reports, both logs and the terminal queue record.
Identical weight programs across the two inputs share 24 physical containers.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/probe_sparse_high_winograd.py \
  --source results/spatial-linear-linear-quality-20261205/report.json \
  --output results/sparse-high-winograd-replay
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  scripts/audit_sparse_high_winograd.py \
  --source results/sparse-high-winograd-replay/report.json \
  --output results/sparse-high-winograd-audit-replay
```
