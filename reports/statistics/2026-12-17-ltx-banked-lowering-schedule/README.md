# Learned convolution error and banked hardware schedules

This experiment pairs the archived INT8 implicit im2col and spatial Winograd
\(F(2,3)\) outputs on 232 common regions from 45 learned LTX-Video convolutions
with hardware schedules for the same operator geometry. Sixty-four-bit spatial
reference outputs, trained filters, archived operand scales, output biases,
and the \(2\times4\times4\) comparison regions come from the
[encoded convolution campaign](../2026-12-02-ltx-encoded-convolution-controls).
The timing sweep reorders only independent accumulations. For each output or
plane, the original increasing order of K fragments is preserved. The numerical
replay reads the archived products' output arrays, and the timing replay uses
matching dependency and issue counts from their ledger.

## Bank windows and physical interfaces

The modeled source region is \(4\times6\times6\). A word is 16 BF16 values
and each modeled bundle has 512 cyclic word entries. The eight bundles model
parallel 128-value ingress and leave alternative address layouts as scenario
parameters. A bank read requires a written word, precedes its next overwrite,
and must meet its first packet's preparation deadline. One read creates a
copy retained through the last preparation using it. The raw copy peak is
accounted separately from the operand budget. The bank check uses a latest
read schedule and an independent earliest-deadline witness for a failed
start. In 948 feasible profiles the reported preparation start passes and
one tick earlier fails. In another 132 profiles, continuous ingress on shared
ports occupies the window before overwrite in the deeper convolution shapes.
For example, one valid word in bank 0 needs a read in slots 0–511 and there
are zero free read slots. The split-port and spaced-write scenarios expose the
impact of port service and reuse under a declared mapping.

The array accepts K256/N128 INT8 issues, with one 256 B LHS issue payload.
The 2 MiB operand store reserves all packed LHS packets of one region and gives
the remainder to prepared RHS blocks of 33,280 B, including scales. A miss
loads one block at 4,096 B per modeled tick. Loads and issues serialize on
the modeled issue path. The transform and packer have declared fixed delays
and initiation pitches. Return and inverse service run on separate resources.
A local inverse returns four spatial FP32 vectors per tile and panel.
An external inverse receives sixteen Winograd plane vectors over the link
before producing those spatial values. Result reservations include all live
planes and their inverse destinations. The fixed-order sweep uses 16 KiB,
64 KiB and 2 MiB result budgets and a fully serial control.

## Reusing weights changes the result-capacity crossover

The weight-stationary order uses batches of one, two, four or eight spatial
groups. For each output panel it issues all uses of a prepared RHS block in
a batch before moving to the next block. This holds partial results in more
groups and allows markedly fewer loads when the complete RHS is larger than
the operand cache. A direct group occupies 2,048 B of result credit and a
Winograd group occupies 10,240 B, including the inverse destination. At 16 KiB
one batch can cover eight direct groups or one Winograd group.

For call 1, with 1,024 input and output channels, both outputs pass the
relative threshold 1/128 at the RMSNorm cut. The table gives spatial output
completion for the fastest schedule examined for each lowering. Layout is
aligned, writes and reads have separate ports, and the scenario uses one tick
per matrix issue, four ticks per FP32 return and a local inverse.

| Result budget | im2col final tick | Winograd final tick | im2col RHS block loads | Winograd RHS block loads |
| --- | ---: | ---: | ---: | ---: |
| 16 KiB | 40,124 | 124,953 | 864 | 12,288 |
| 64 KiB | 39,424 | 44,026 | 864 | 3,072 |
| 2 MiB | 39,424 | 32,264 | 864 | 1,536 |

With 2 MiB, full batches load each panel's required RHS once. Winograd saves
15,360 issues and 3,932,160 B of LHS issue traffic and loads 22,364,160 B more
RHS data. Complete FP32 spatial returns occupy 131,072 B for either mode. This
is a trade-off between resources with distinct energy costs. For call 1, with
all other costs equal, the saved array issues and LHS traffic must cover
1,456 additional RHS bytes per saved issue. Winograd's transforms increase the
required saving. Energy conclusions require resource-specific coefficients.

At the convolution-output error budget 1/64, both paths are admissible in 206
regions in this bank scenario. With one tick per issue and four per return, the
extended schedule picks Winograd in 8 of those regions with 16 KiB or 64 KiB
and in 63 with 2 MiB. With four ticks per issue, the corresponding choices are
151, 206 and 206. Which budgets matter depends on the issue and return rates as
well as their queue dependencies.

## The actual RMSNorm boundary of LTX

The frozen model configuration disables decoder noise and enables timestep
conditioning. In a residual block, `conv1` feeds non-affine RMSNorm across the
channels at each spatial position. This replay covers that graph cut before
timestep modulation. RMSNorm uses epsilon \(10^{-8}\) and binary64 arithmetic
on the common spatial reference and the two archived finite outputs. The timing
model reserves a complete spatial region from the same result store, joins all
output panels for each spatial group, then accounts for sum-of-squares,
normalization and reciprocal-square-root service at declared rates.

There are 105 paired regions from 20 `conv1` calls. Im2col has lower error in all
105 before and after the RMSNorm cut. Pooled relative RMS after the cut is
0.398% for im2col and 0.556% for Winograd. The sum of squared radial contributions
after normalization is below \(4\times10^{-15}\) for either mode. In the exact
squared-distance decomposition, almost all remaining error comes from the
difference of directions of the channel vectors. This observed ordering is a
separate result from the previously measured reversals after the diagnostic
horizontal difference.

Both modes meet a relative RMS budget of 1/64 in all 105 regions. In the aligned,
split-port, one-tick matrix and four-tick return scenario, Winograd reaches the
RMSNorm cut sooner in 25 regions and im2col in 80 under the 2 MiB result budget.
At 1/128, both pass in 85, only im2col in 17, and the tested INT8 options exceed
the budget in three. The two-mode decisions use retrospective errors. A live
controller needs causal admission and a timed higher-precision option.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49955679668)
verifies 2,916 exhaustive small bank calendars, 1,080 hardware profiles, 6,144
comparison scenarios, 384 native RMSNorm scenarios and 240 comparisons with
weight-stationary schedules. The source join verifies issue counts against the
archived numerical work ledger and binds the 20 RMSNorm inputs to the frozen
output arrays. The [archive index](index.json) preserves 33 source identities
and all five hosted attempts. The first attempt failed in an empty write-mask
control. The corrected and extended runs agree exactly on overlapping results.

Model timing is conditional on the specified bank layout, source staging,
cache replacement, service rates and fixed schedule menu. Actual device time,
energy and generated-video quality remain unmeasured.

## Deadline-matched traffic

The replay below reuses all 45 captured operator schedules. It fixes the
aligned split-port layout, one ingress tick, one tick per K256/N128
INT8 issue and four ticks per FP32 vector return. Each call's deadline
is the earliest spatial completion among its im2col schedules under
that result budget. For either mode, minimize prepared RHS traffic
among the schedules that meet the deadline. The schedule menu is the
one archived above. Timing a later receiver remains a separate test.

| Result budget | Local inverse, prep pitch 1 | External, pitch 1 | Local, pitch 4 | External, pitch 4 |
|---|---:|---:|---:|---:|
| 16 KiB | 11 | 0 | 1 | 0 |
| 64 KiB | 23 | 11 | 1 | 1 |
| 2 MiB | 45 | 33 | 23 | 23 |

Each entry counts the calls out of 45 with a Winograd schedule that
meets the im2col deadline. All of these Winograd choices are strictly
earlier in this grid. At 2 MiB, pitch one and local inverse, the
extra RHS traffic per avoided issue is 1,456 bytes in 33 calls
and 3,120 bytes in 12. It is the weight-traffic component of a
break-even price. Multiply it by energy per RHS byte and add the
incremental inverse, return and staging costs per avoided issue.
The saving per avoided issue includes the array and its 256-byte LHS
payload, priced at their own rates. In call 1 at 2 MiB, moving the
inverse outside the local result store adds 393,216 result bytes
relative to direct lowering. No measured hardware coefficients
are assumed.

At the separate downstream RMSNorm cut, 85 of the 105 sampled
regions pass the relative RMS threshold 1/128 on both routes.
Applying this retrospective quality filter to the 2 MiB local
profile leaves 85 regions meeting the convolution deadline
at pitch one and 25 at pitch four. The calculation does not
assume a causal quality oracle. It separates eligibility,
deadline and weighted resource cost.

Run from the repository root with
`python3 scripts/audit_ltx_lowering_deadline.py --output /tmp/ltx-lowering-deadline.json`.
The script checks its source archive against the published
manifest and emits 540 operator/profile comparisons.
