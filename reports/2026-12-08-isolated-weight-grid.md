# Finer prepared-weight scales: stronger control for the packed receiver

The subsequent [executed receiver study](2026-12-08-isolated-weight-execution.md)
evaluates output quality and exact packed replay; this report retains the
earlier weight-only screen and its narrower evidence scope.

The [packed inverse](2026-12-08-packed-inverse.md) keeps one prepared-weight
scale across all four coordinates of an inverse column. That is stricter than
necessary when one coordinate already has a separate activation scale and is
retired independently. This screen measures standard finer weight grouping as
a stronger accuracy control. It does not introduce a new weight quantizer.

The existing pinned checkpoint supplies 24 unique BF16 convolution weight
tensors from the frozen operator set. Repeated activation captures do not count
the same weights twice. No activation values, product, changed model, new model
download or output-array archive is evaluated. Each original K<=256 group and
output channel retains its own scale grouping.

Three controls use the existing symmetric INT8 containing-scale encoder:
one common scale across four coordinates; one scale for coordinate 1 and one
for the other three; and independent coordinate scales. The fixed coordinate
comes from the packed structural plan, not measured activation quality.

| Orientation | Four-coordinate SSE | Isolate-1 SSE | Independent-coordinate SSE |
|---|---:|---:|---:|
| Row | 7.100626 | 5.946800 | 4.599963 |
| Column | 7.046171 | 5.953130 | 4.599963 |

SSE sums reconstruction errors of transformed weight coefficients over all
24 tensors. Isolate-1 reduces that SSE by 16.25% and 15.51% relative to full
sharing; independent scales reduce it further. Every measured layer improves
in this screen, but weight reconstruction error is not output error. It does
not establish whole-network accuracy or an energy improvement.

The INT8 code payload remains unchanged. Logical FP32 scales per output
channel/K group grow from four to eight, versus sixteen for independent
coordinates. The current reference stores repeated scale arrays; these counts
do not establish compressed physical metadata or free scale reads.

The existing receiver deliberately requires all four weight scales to match
and cannot consume this new representation. A compatible fixed-isolate1
receiver would scale its isolated product with that coordinate's weight scale
and retain the common scale only for the remaining roles. Full source sharing
does not authorize mixing unequal weight scales. Other isolated indices can
break compatibility and need an explicit fallback. This receiver and matched
output-quality comparison are not implemented by this screen.

[Both statistical payloads](statistics/2026-12-08-isolated-weight-grid) preserve
all per-layer/group/axis errors, coefficient identities, logical scale counts
and resource limits. `scripts/screen_isolated_weight_grids.py --help` describes
the hash-bound local prerequisites. Peak charged memory is 2,381,811,712 bytes
under the 3 GiB/no-swap/2-CPU guard; OOM counters are zero. The generic encoder
and transform dependencies are covered by the existing scoped regression;
this screen is numerical evidence rather than a deployed hardware path.
