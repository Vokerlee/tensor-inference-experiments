# Compatible operator replay: exactness succeeds, mode diversity does not

**Strong-control correction:** this version issues each direct spatial tap and
each one-axis width tap separately. A short C group can instead pack several
taps into physical K256 packets while preserving its common numerical scale.
For C32, direct9×C uses2 packets rather than9; one-axis3×C uses1 rather than3.
Thus the table below is an unpacked comparator, and its absence of mode diversity
cannot reject a properly packed selector. A matched packed replay is required.
Keep the original counters as recorded; do not silently relabel them packed.

Direct convolution, one-axis Winograd and F(2,3) produce identical integer and
FP32 local outputs under the shared representation. However,F2 wins every
current per-group vector comparison. The present diagnostic does not support
building a live lowering selector around these data. Retain the representation
as an exact comparison control; it is not a demonstrated adaptive optimization.

## Numerical contract

Reuse the existing producer pixel128 grid and common K256/window alignment;
source encoding is performed once. Prepare one common-scale compatible filter
per output/K group using the [weight preparation control](2026-12-06-compatible-winograd-weights.md).
Its transformed U is INT8, spatial Q can be10-bit, and one-axis U L^T can be9-bit.

Execute each actual full-signed INT8 digit dot with the K256/N128 limits.
Bounded digit dots are exact FP32 integers; convert them to integers before
weighted reconstruction and inverse transforms. Complete each K contribution
in integer arithmetic, then apply identical FP32 conversion, source power-of-two
scaling, weight scaling, ordered K accumulation and bias for all modes.

This changes the receiver contract. The target's existing FP32 result interface
does not establish integer reconstruction/inverse or INT64 support. A synthetic
valid filter and source produce4228120576 at one output: every tested signed
INT32 path rejects it; INT64 paths agree. Observed small prefixes on real samples
are not a cheap hardware range certificate. Prepared prefix/L1 bounds with live
source headers are a possible separate comparison against always-wide execution.

## Complete frozen-operator result

All48 old operators/two source captures and270 K/N groups are covered. A direct
FP64 integer convolution, implemented independently of the digit receiver and
Winograd inverse, checks all8847360 unique group values against all3 modes.
No receiving product is proposed for a deployed selection rule; these extra
products are offline verification. All4521984 unique final local FP32 values
are word-identical between modes.

| Capture | Local relative L2 to original FP64 operator | Direct vectors | One-axis vectors | F2 vectors |
|---|---:|---:|---:|---:|
| 0 | 0.02110168 | 860925 | 394062 | 184044 |
| 1 | 0.02020871 | 868836 | 402072 | 189394 |

All270 groups choose F2 by the current vector metric, including an ideal
hindsight choice. There is no measured mode-diversity gain to justify a
controller in this gate. That conclusion is specific to these sources,
representation and counter; it does not establish F2 as universally optimal.

The previous post-transform A8/W8 control uses110912 vectors per capture at
local relative L2 0.01839032/0.01736642. The earlier normalized producer control
uses172771/177542 at0.01703646/0.01648160. The new untrimmed control is therefore
unattractive on this numerical/vector frontier. It does not settle a total
energy comparison: observer placement, source traffic, weight representation
and physical scheduling differ. Coordinate trailing-zero trimming is absent
here and must be a strong control before declaring an optimal work frontier.

## Storage, arithmetic and scope

Nine INT8 entries determine the compatible16-entry transformed filter.
Packing/unpacking is tested exactly, with14 add/sub operations per filter and
INT16 reconstruction temporaries. Saved logical basis/expanded byte counts and
expansion work do not prove a faster or lower-energy weight-loading pipeline.

Work records distinguish digit pairs, distinct padded32KiB prepared banks,
256-byte issued LHS vectors, source-transform additions, receiver additions,
and digit reconstruction additions/shifts. Prepared banks can be reused across
multiple output positions. These logical totals do not establish simultaneous
residency, DMA/gather service, matrix cycles, array utilization or energy.

All real-sample observed integer prefixes are below2638810; none requires INT64
numerically. The implementation uses it as a checking carrier. This does not
remove the constructed overflow case or justify an unguarded INT32 deployment.
No complete-network trajectory, task quality, hardware timing or energy is
measured. Host peak RSS774828KiB and50.6s bounded campaign duration describe the
CPU experiment only.

The [complete evidence](statistics/2026-12-06-compatible-integer-modes/README.md)
retains all groups, identities, error arrays, commands and successful process
state. Source75daa435 was clean/public throughout. Eighteen affected tests pass,
including channel/output tails, zero gating, packing, overflow and patch assembly.

## Reproduction

With the previously pinned cached inputs/weights, at source75daa435:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/probe_compatible_integer_modes.py --work results/spatial-winograd-digits-20261205/report.json --output results/compatible-integer-modes-20261206
```

Use a fresh output directory and the capsule's process limits. No download is
performed. Next priorities are a strong trimmed counter and complete memory/
observer costs, or a different optimization axis if those fail to yield a useful
frontier. Exact equality alone is a methodology result, not energy savings.
