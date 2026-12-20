# One retained vector at the late Winograd subtraction

The [retained-value separator](../2026-12-20-wan-launch-liveness/README.md)
proved that the original graph needs two 512 B vectors at the
critical intake. Its best exact schedule needs 12,800 B. This
comparison changes the representation of the two states and
checks the 12 KiB target, using the same six-frame intake and
the matched Wan inputs and trained W8 coefficient panels.

## Numerical paths

For each of the two temporal tiles, the late output is
(u-(a_0+a_1+a_2)), where (u=M_1-M_2) is the inverse prefix
and the three (a_i) are the contributions of the late plane.
Round each portion sum to FP32 and preserve the original
increasing portion sequence. The first output of the inverse
stays unchanged in all paths.

The single-state path starts with (u) and subtracts each
(a_i) in order, updating one FP32 accumulator. This changes
the parenthesization of the original FP32 expression. The
paired path keeps the original addition order and narrows
the saved inverse prefix and each persistent plane return
to FP16. Two stored N128 halves occupy 512 B in total.
A third comparison uses exact integer updates to the combined
state when the FP32 prefix and portion terms lie on a common
power-of-two grid and fit signed 32-bit storage. Frozen grid
choices include an early-only admissibility observation after
the first term. The coarsest exact grid selected in retrospect is
reported as a width diagnostic. An integer update can change
intermediate rounding even when its own arithmetic is exact.

Use 12 captured windows for each of the four existing input
profiles: unrounded transformed inputs from BF16 sources and
4-, 6- and 8-bit transformed input grids. No change to source
quantization is attributed to the feedback representation.
Measure error against both the original FP32 Winograd
recurrence and the wide direct reference. Compare the
normalized outputs and their temporal contrast against the
1/128 and 1/16 limits already used in the overlap study.
These are sampled receivers, without an assertion of end-task
quality or future-safe dynamic admission.

## Calendars

The fused graph consumes the inverse prefix at the first
late-plane dispatch, reusing its address. It holds a single
state until the late reader and removes the separate
subtraction after the plane completes. The recurrence assumes
the matrix engine accepts a seeded accumulator and a
statically signed operand. The additional accumulator handoff service is
varied from zero to two ticks per late-plane dispatch. The FP16 graph keeps the
original dependency order and reserves the two half-slots.
Each save and reload of those states pays separately for
the declared conversion. The model assumes addressing at
256 B granularity and common scratch for the active FP32
value. All variants retain the original intake, portion
reads, logical K issues, and exact original wider fallback
when it has capacity. The direct plan uses the same intake
and port budget. The main comparison uses prepared weights.
An extra uniform cost per K issue is a sensitivity control
over that assumption, with no change in issue counts.

## Results

The fused FP32 recurrence equals the original result bit for
bit in all 36 quantized-input windows. The 12 unrounded-input
diagnostics change 924 values. Their largest incremental
normalized error is (6.77\times10^{-8}), with a largest
contrast error of (1.04\times10^{-6}). The paired FP16 path
passes both incremental tolerances in all 48 cases. Its
largest normalized and contrast errors are about 0.0213% and
0.552%. In the relevant 8-bit input profile, the original and
both compact paths satisfy both wide-direct limits on the
same five of twelve windows. The existing Winograd input
rounding controls the remaining failures.

Units for the observed 8-bit cases need 21–26 signed bits
with a trace-dependent exponent. All 24 tile states fit
signed 32 bits on those diagnostic grids. Only eight fit
the tested fixed `2^-20` grid, and the coarser fixed grids
cover none. The trace-dependent widths therefore do not
establish a compiled integer route with the tested exponent
choices. The FP32 merge adds no per-vector scale field.

With paced input and 128 B/tick local reads, both compact
routes fit 12 KiB, where the original is infeasible.
The fused FP32 route takes 3,548 ticks with one handoff tick
per dispatch. The FP16 pair takes 3,554 ticks with a tick per
conversion. All saves in these paced FP16 schedules match
the three independent portions used in the numerical replay.
The original takes 3,554 ticks at 12,800 B. The independent
direct route takes 3,532 ticks and 4,096 B under the same
paced intake. Increasing issue cost by one tick per K issue
preserves the 16-tick lead for direct. With two or four extra
ticks, both compact Winograd routes miss the intake constraints.
At a 32 B/tick source port, neither compact Winograd plan
fits 12 KiB. At 128 B/tick with the continuous input profile,
direct also finishes earlier. These are modeled cycles with
prepared weights, without a claim about energy.

This establishes that the retention bound depends on the
representation. At the tested cut the FP32 merge removes
one live vector and meets the memory target. The measured
conditions still prefer direct convolution when either
algorithm is available. The conditional use of the merge is
to preserve a Winograd route under a tight arena, or apply
the same construction to another graph where narrowing its
retained state changes the winning schedule. The full-width
Winograd fallback already needs 12,800 B, so the 12 KiB
candidate relies on an accepted numerical contract rather
than an immediate local retry.

## Reproduction

Run `python3 scripts/wan_inverse_shared_state.py --output /tmp/wan-inverse-shared-state.json`
using the repository NumPy pin. The [matched numerical
replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50583300051)
and [priced handoff replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50583406888)
match on numerical results and identical timing profiles.
The last run produced [result.json](result.json) from
`snapshot/wan-inverse-shared-state-20261220`.
