# Receiver-accurate precision and capacity across GEMM and RMSNorm

This experiment transfers the [periodic capacity analysis](../2026-12-16-conv-aligned-capacity/README.md)
to a mixed matrix and vector graph. A standalone constructed GEMM
uses inputs from sixteen saved SANA and LTX cohorts. Four tiles of
four rows feed a residual addition and reduction, a shared scalar RMS
scale, and final row normalization. The residual branch is unchanged
and locally available. The final receiver recomputes its RMS scale
in both executions. The graph preserves the full-group barrier and
holds the result frame until its last normalized row returns.

The menu contains all sixteen ways to choose a narrow representation
for a subset of the four tiles. It compares 4-bit and 8-bit signed
shared-scale codes under the same modeled narrow issue path, with
one observation charge per narrowed tile. A fixed mask uses the
same event graph across input values and both code widths. Separate
controls vary one or two resident result frames, two or six pending
converter commits, a split or shared vector server, and the two
owner-first lending calendars.

Three numerical tests use the same normalized chord tolerance of
1 / 64. The local certificate tests the error-to-energy inequality
for every narrow tile. The pooled certificate sums error bounds and
lower reference energies across observed narrow tiles, using the
regularizer for the whole normalization group. The exact oracle
reconstructs the residual outputs and tests the actual visible
error after both normalizers recompute their scales. The three
menus are nested. The search uses the saved inputs to compare
fixed masks with charged observations. It is an offline oracle
for the design space.

## Audited results

| Code width | Local admissible masks | Pooled admissible masks | Exact admissible masks | Pooled schedules strictly faster than the local lower bound |
| --- | ---: | ---: | ---: | ---: |
| 4-bit | 17 / 256 | 17 / 256 | 21 / 256 | 0 / 256 |
| 8-bit | 86 / 256 | 92 / 256 | 177 / 256 | 48 / 256 |

Admissible mask counts combine sixteen cohorts with sixteen masks.
Timing comparison counts combine the sixteen cohorts, eight hardware
settings and two calendars per width. The pooled 8-bit schedules
improve on the attained local period in 60 of 256 comparisons.
In 48 cases they beat the lower bound over *every* locally
certified mask. In one positive-filter SANA/4 cohort with one
frame, two converter slots, the shared vector server and `FFFFR`,
the best local period is 186 ticks with mask 6. The pooled and
exact menus both attain 178 with mask 14. Both values meet their
respective cycle bounds. In the 4-bit grid pooling adds no masks,
although the exact receiver finds four additional admissible
choices across the saved cohorts.

For each fixed mask the auditor recompiles both frame capacities.
Adding a second frame changes the release dependency by one input
pattern, with every other edge unchanged. Each of the 128
two-frame schedules is faster than its matched one-frame
witness, and every two-frame timetable violates the smaller
frame's release dependency at its existing event offsets.
Increasing converter queue depth leaves all 128 matched witness
periods unchanged in this grid. Thus the frame capacity can be
binding even when deeper converter storage yields no throughput
benefit.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49785310579)
reconstructs 512 receiver masks and verifies 128 hardware graphs,
56,832 original edges and 129,100 event offsets in 256 repeating
schedules. The first run's shorter cycle search missed the wide
two-frame `FFFFR` schedules, which require ten patterns. The
final [archive index](index.json) preserves the extended search
and independently verified evidence. The timing units are model
ticks with assumed service rates. The numerical test uses exact
reference accumulation and does not model native floating-point
RMS rounding, full-network quality, or hardware energy.
