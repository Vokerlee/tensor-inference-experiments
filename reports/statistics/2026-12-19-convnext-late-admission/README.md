# ConvNeXt FC2 links late precision admission to reversible service

The [Wan and LTX access experiment](../2026-12-19-fused-retained-narrow-access/README.md)
held the narrow request fixed. This replay measures the cost of deciding
whether the same E4M3 path is admissible and retaining an exact BF16
fallback across that decision. Each row is an archived K768/N128 FC2
input of ConvNeXt V2, with its learned weight matrix and bias. The
comparison uses exact dyadic products, the same weights in all routes,
and a reference RMS consumer with epsilon 2^-20. RMS is imposed on the
learned FC2. The scope is a matched numerical cut of the graph.

Use the 48 previously examined row indices plus the 47 midpoints
between adjacent indices. Both groups come from the same capture. Fix
the tolerances 1/32, 1/64 and 1/128 before inspecting these E4M3 results.
One E4M3 covering exponent per K256 block defines the narrow operation.
The oracle evaluates the exact relative distance after RMS. The
four-coordinate observer from the [pilot study](../2026-12-18-weight-aligned-pilot-cut/README.md)
uses weight-only coordinate selection and a sufficient upper bound
on the omitted residual. The replay verifies every positive certificate
against the exact receiver. Both reversible layouts preserve the input
exactly and emit the same E4M3 operand upon admission.

## Resource contract

A common 3 KiB local capacity limit covers source/destination coexistence,
two 256-byte issue slots and one 128-scalar FP32 accumulator. The literal
wide reference needs 2,560 B; the packed BF16 variant needs 2,944–2,976 B
and the E4M3 prefix variant 3,008 B. The fixed wide path avoids conversion.
The reversible software control keeps the exact BF16 fields in a
streaming, lane-interleaved packet and carries the E4M3 scale. It can
reconstruct wide lanes or produce E4M3 in a single fused decode/round step.
Test an irreversible fixed E4M3 layout as a retrospective control only
if every evaluated row meets the same tolerance. All 47 held rows pass at 1/32 and 1/64.
Two fail at 1/128. This control assumes the right to discard the original
early and checks eligibility retrospectively on the cohort. It gives no
guarantee on unseen rows. If an exact future request remains possible,
only the reversible layouts and unmodified BF16 satisfy that contract.

One 256-lane packet requires one K256 narrow issue or two K128 wide issues.
Count ticks to the last issue using a single read port, modeled vector
throughput of 256 lanes/tick, and bounded issue staging. The model
varies the minimum inter-issue gap and the common time between raw
source availability and the late request. Before that request, the
packing service needs a source read, a packed write and a linear
vector pass. The model prices a shared port or separate read and write
ports and assumes favorable within-phase overlap. It grants the
packing widths and scale to the service model. Extra passes for
computing them are excluded.

The paired pilot uses 6,144 scalar MAC terms, or at least 48 ticks at
128 terms/tick. It is priced after packing or in ideal independent
overlap with packing. The latter requires that the pilot can still
access the exact source and that its resources and the packing resources
can run concurrently. No weight traffic or pilot reduction latency
is added. All lookahead ticks are shared with fixed wide. Completion
at the common read point is represented by the last-issue tick with
no added difference for the array drain or downstream path.

## Results

| Cohort | Rows | Exact at 1/32, 1/64, 1/128 | Certified at the same tolerances |
| --- | ---: | --- | --- |
| Prior sample | 48 | 48, 48, 44 | 25, 0, 0 |
| Disjoint held rows | 47 | 47, 47, 45 | 20, 0, 0 |

The table sums ticks across the independent held rows. The perfect
admission oracle picks the fastest admissible wide or narrow route
from the two reversible layouts and raw BF16 for each row, including
the choice of layout before preparation. This gives it advance
information about both admission and storage. Fixed E4M3 is reported
separately. A dash indicates a violation on the held cohort. Preparation work remains charged.
The pilot columns give ideal overlap with preparation. Serial pilot
timings and the full profile sweep are in the capsule.

| B/tick, gap, lead | Packing ports | Tolerance | Fixed BF16 | Fixed E4M3 | Perfect admission | Pilot, packed BF16 | Pilot, E4M3 prefix |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32, 1, 0 | Separate | 1/128 | 2,256 | — | 2,256 | 4,136 | 4,278 |
| 32, 1, 64 | Separate | 1/32 | 2,256 | 1,269 | 1,269 | 1,880 | 1,701 |
| 128, 1, 64 | Shared | 1/32 | 564 | 423 | 423 | 611 | 531 |
| 256, 1, 64 | Shared | 1/128 | 282 | — | 282 | 341 | 423 |
| 256, 8, 64 | Shared | 1/32 | 1,927 | 846 | 846 | 1,515 | 1,521 |
| 256, 8, 64 | Shared | 1/128 | 1,927 | — | 892 | 1,979 | 2,021 |

Without lookahead, no legal row in the declared menu improves on raw
BF16 for the first profile even with free perfect admission. At
256 B/tick with gap one and sufficient lookahead, the wide stream
catches up with ready E4M3 through two half-packet issues. The larger
gap restores a strong ideal opportunity, yet at 1/128 the tested
certificate never permits it. Increasing the precision of the
observation can only help in the latter kind of case.

At 1/32 the fixed E4M3 control matches the oracle on all three
reported profiles. At 128 B/tick it takes 423 ticks, compared with
531 for the prefix policy with ideal overlap and 564 for fixed BF16.
The observed savings against BF16 alone therefore give no evidence
that adaptive precision improves on the best eligible fixed mode. The same prefix policy costs **860 ticks** with serial
preparation and pilot work. At 256 B/tick and gap eight, the packed
software control beats the prefix policy under the same successful
admissions despite the prefix's better narrow read. The extra wide
fallback cost accounts for the reversal. Lowering the common cap to
3,000 B would also rule out the prefix while retaining the packed route.

This establishes conditional timing limits and an observed certificate
failure on a new learned matrix and its specified receiver. The
captured inputs are from one trajectory. Weight bandwidth, physical
bank costs, differential accumulation or drain, and end-to-end
inference quality remain outside the experiment.

## Reproduction

```sh
python3 scripts/audit_late_convnext_admission.py --output /tmp/convnext-admission.json.gz
python3 reports/statistics/2026-12-19-convnext-late-admission/summarize.py /tmp/convnext-admission.json.gz
```

[Fixed-control audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50471758416)
recomputed both cohorts from the archived capsule.

[Hosted CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50420426718),
[result capsule](evidence.zip) and [hosted log](hosted-log.json.gz).
Capsule SHA-256 `43c7d19ef518317927bc6ac41db33ee725e28133737d75c9d093ac9cea17603a`.

## When the oracle learns the admissible mode

The replay below fixes the early information to the shared shape and
service profile. A single layout is prepared across all rows within
each cohort. The fixed control also chooses one mode across the cohort.
The observed benchmark may choose the mode from the four-coordinate
certificate bit. It optimizes this mapping retrospectively, with any
action that fails on a member of its observation class ruled out.
The late oracle learns exact admissibility after choosing the layout.
The early oracle may also choose the layout using the row outcome.
All four benchmarks use the reported preparation cost and 3 KiB limit.
The two information benchmarks grant their respective observations for
free. The script separately reports the cost of the issued certificate.

| Profile and tolerance on held rows | Fixed | Observed | Late oracle | Early oracle |
| --- | ---: | ---: | ---: | ---: |
| 32 B/tick, gap 1, lead 0, separate ports, 1/128 | 2,256 | 2,256 | 2,256 | 2,256 |
| 128 B/tick, gap 1, lead 64, shared port, 1/32 | 423 | 423 | 423 | 423 |
| 256 B/tick, gap 1, lead 64, shared port, 1/128 | 282 | 282 | 282 | 282 |
| 256 B/tick, gap 8, lead 64, shared port, 1/128 | 1,927 | 1,927 | 896 | 892 |

The last profile leaves 1,031 ticks of potential from improved late
admission with one early layout. Selecting the layout with advance
knowledge saves four additional ticks. In the prior cohort the same
split is 1,004 and eight ticks. Both cohorts select the E4M3 prefix
layout for perfect late admission. The issued certificate admits no rows
at this tolerance and its two packed layouts are slower than fixed raw
BF16. The reported split applies to the whole-row menu in the archive.
The gap-eight profile still needs a hardware dependency that imposes
this issue interval. At gap one with inline scales, the same archive
gives zero opportunity even with perfect information.

The fixed mode and observation-cell minima are empirical cohort
comparators. They provide no guarantee for a new row. The additional
irreversible fixed E4M3 comparator is reported only if the held cohort
passes the same tolerance and the exact operand may be dropped early.
Per-packet mixtures and prediction from early compressed lengths are
outside this replay.

```sh
python3 reports/statistics/2026-12-19-convnext-late-admission/information_value.py \
    reports/statistics/2026-12-19-convnext-late-admission/evidence.zip
```

[Hosted information replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50472756068).
