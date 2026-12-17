# Demand-local phase checks at a matrix return

A fixed baseline groups exact dyadic partials and returns a chosen group.
For each receiver lane the known suffix interval and binary lattice give
two hypothetical feasibility tests, one for each parity. A lane is
informative if the two tests disagree. One incompatible lane rules out
the baseline prefix, since the total suffix is a subset sum for any
completion. The controller checks the cheapest eligible lane with a
fitting query, without using the true phase to select it. A pass or a
timing miss keeps the original launch and completion trace.

Only suffix atoms on the minimum declared lattice contribute to the
queried bit. A packed parity dot on a K-wide atom costs ceil(K/64)
word probes. The resident-bit model assumes local access to the operand
planes. The sidecar model charges eight bytes per packed weight word.
The post-local test starts after the group has been computed and charges
its discarded local work on cancellation. It can obtain a phase from an
already returned atom that is retained and accessible at that time.
The fused service model fits classification, query and final check into
one declared tick. The serialized alternative prices them separately.

## Hosted replay

The final replay covers 201 geometries, 1,932 source/format/receiver rows,
108,192 baseline and alternative service profiles, and 12 exact controls.
The profiles reuse captured operands across timing assumptions. With
zero observation hold, each of the six policies preserves all 5,745
completed baseline traces in 7,728 scenarios, including completion
ticks. These are counts of shortened failed traces, not new completions.

| Policy, zero observation hold | Avoided returns | Avoided normal bytes | Packed word probes | Partial reads | Extra weight bytes |
|---|---:|---:|---:|---:|---:|
| Fused, resident operands | 350 | 2,924 | 450 | 0 | 0 |
| Fused, shorter availability | 206 | 2,348 | 302 | 0 | 0 |
| Serialized, resident operands | 56 | 732 | 60 | 0 | 0 |
| Post-local, operands | 351 | 3,436 | 458 | 0 | 0 |
| Post-local, partial reuse | 351 | 3,436 | 313 | 121 | 0 |
| Fused, sidecar | 350 | 2,924 | 450 | 0 | 3,600 |

The post-local reuse row includes 25,009 lane inspections, 1,089
guard ticks charged within original slack and 192 discarded local
ticks. At one tick observation hold, it preserves all 5,833 original
completions and avoids 26 returns and 612 bytes, with 14 word probes
and 33 partial reads. The serialized path saves no returns at that
hold. Local accesses, retention and critical-path implementation still
need pricing. Sidecar traffic alone exceeds avoided normal traffic
in the zero-hold fused case.

With the same three timing definitions and 5,724 zero-hold scenarios
as the [static-mask prefetch replay](../2026-12-17-dyadic-phase-service),
post-local reuse avoids 287 returns and 2,164 bytes with 264 packed
probes, 94 reads of returned partials and 20,293 lane inspections.
Static-mask prefetch avoids 240 returns and 2,484 bytes with 239,268
probes and 10,064 control bytes. The two policies reject different
cuts. A higher return count saved need not save more bytes.

In that wider four-timing replay post-local reuse avoids 347 SANA
Winograd scalar diagnostic returns and four full Wan im2col returns.
It avoids none in the tested SANA im2col, Wan Winograd or GEMM slices.
These are different receiver workloads and repeated timing profiles.
They do not rank the complete convolution schedules. All 24 additional
native LTX transformer projection panels complete in their tested
24-bit receiver scenarios. None completes in its 16-bit scenario,
and phase makes no change. LTX phase values are verified against
archived RNE integer partials and scaled FP32 outputs. The packed
operation is priced without regenerating the dense LTX codes.

## Evidence

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50056529094)
and [archive index](index.json) retain the immutable sources, reports
and hosted logs. The earlier attempts exposed two issues. The probe
bill initially used logical packet widths instead of packed words,
and the LTX archive uses different manifests for the tensors and the
report. Both were corrected. The two successful runs agree exactly
over their shared profiles. All times are simulated service ticks and
no device energy or model quality is measured here.
