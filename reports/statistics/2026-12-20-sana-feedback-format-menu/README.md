# A fixed panel format for SANA feedback

The [native arithmetic replay](../2026-12-20-sana-fc2-feedback-precision/README.md)
found that uniform INT8 feedback misses the local 1/256 error budget
and that fixed FP16 passes. The [reserve comparison](../2026-12-20-bounded-wide-reserve/README.md)
priced the ability to store wide exceptions. This experiment asks
whether selecting the format from current data buys anything over a
fixed panel layout with the same arithmetic and physical resources.

## Numerical menu

Use the same 64 rows from two denoising stages of blocks 0 and 14.
Reconstruct the archived weight tensors by fetching the same two
verified BF16 byte ranges. Preserve ascending FP32 accumulation,
K8 and K16 saves, and the same residual and centered-normalization
metrics. Each N128 panel chooses FP16 or power-of-two-scaled INT8
independently at both saves. Reproduce the original all-FP16 and
all-INT8 errors before comparing mixtures.

The final pre-receiver vector can be assembled from the four
panel-local recurrences. The BF16 residual is elementwise. At the
normalization cut, sum the candidate values, squared values and
products with the centered reference over the panels. The compiler
enumeration uses these sufficient statistics to evaluate the coupled
normalized distance. It enumerates all 262,144 static patterns and
keeps those satisfying both 1/256 tests on the chosen rows. Recheck
the retained representatives and row-based oracle with direct
reconstruction and normalization. Rank a format assignment first by
the smaller of the two numbers of INT8 panels, then by the total.
The per-row oracle uses true final errors and future information.

## Physical replay

Keep the same 512-row producer-cohort graph, two-stage bridge and
LayerNorm-to-QKV calendar. Use 512 B transactions on a shared
256 B/tick result port. A group of 128 N128 vectors uses 128 bytes
per INT8 code vector and 256 bytes per FP16 vector. Pack payload into
lines within each group. When the group contains INT8, a line holds
the 128 scale records. An oracle that changes format by row requires
a format map. Price a separate map line and also a combined metadata
line: the scales in this codec are powers of two, so their signed
eight-bit exponents and the 128 map bits fit one line. Neither option
requires another result port.

Account for both saves and their reads, a shared raw and assembly line
for packing, scale traffic and retention of the normalized rows.
Price two or three encode ticks per narrow vector and one decode
tick on vector service. The row-select variants charge one tick per
classification or grant free flags. The repeated oracle mask uses
the captured 64-row choices in order. It is an upper-information
comparison on a declared workload, rather than a deployed policy
or an optimum over all row-dependent plans. Uniform INT8 with free
codec service is a physical ceiling case for the tested mappings.
The original FP16 calendar serves as an independently matched
reference through its schedule hash.

## Numerical results

Uniform INT8 at both saves passes both tests on 54 of 64 rows.
The mixed homogeneous schedules pass 61 rows with INT8 at K8
and 59 with INT8 at K16. Uniform FP16 passes all rows.

The best fixed layout chosen using only the first 16 rows preserves
panel 3 in FP16 at both saves and puts all eight other panels in INT8.
It passes every later row in both captured blocks at the same tolerance.
It is the sole assignment in the combined cohort with at least eight
INT8 panels at each save. The maximum measured residual and
centered-normalization errors are 0.3675% and 0.3672%, respectively.
The values verify local quality on these captures. They do not measure
the next QKV output or the quality of a generated image.

## Modeled capacity and time

The following two-encode-tick schedules all meet the 900,000-tick
first-tile requirement. Reservation counts projection feedback and
assembly before the shared bridge and retained normalized prefix.
The oracle fits 55,296 B less feedback state with combined metadata
than the fixed eight-panel layout, which leaves room for 24
additional normalized rows in the declared arena.

| Plan | Feedback reservation, B | Retained rows | First QKV tile | Q/K export |
| --- | ---: | ---: | ---: | ---: |
| Fixed FP16 | 1,180,672 | 168 | 820,155 | 2,843,208 |
| Fixed eight-panel INT8 | 673,792 | 388 | 807,459 | 2,758,267 |
| Row oracle, separate metadata | 636,928 | 404 | 814,717 | 2,767,949 |
| Row oracle, combined metadata | 618,496 | 412 | 813,969 | 2,764,063 |
| Row oracle, combined metadata and free flags | 618,496 | 412 | 806,033 | 2,748,191 |

The fixed layout saves 84,941 model ticks compared with FP16.
Paying one selector tick per context makes the row oracle with the
better metadata 5,796 ticks slower than the fixed layout. Its
free-selector control is 10,076 ticks faster. At three encode
ticks the paid and free compact variants give 2,780,787 and
2,763,875 ticks, versus 2,772,091 for the fixed layout. A dynamic
proposal therefore needs a causal flag with sufficiently low cost,
or an application that benefits from the smaller reservoir.
A comparison at reduced SRAM would require matched static
retiling and backing controls. The current result prices
conditional schedules and does not establish a deployed adaptive
selector, physical engine timing or energy.

## Reproduction

Run `python3 scripts/sana_feedback_format_menu.py --output /tmp/formats.json` with
the pinned NumPy version. Then run
`python3 scripts/sana_feedback_format_service.py --formats /tmp/formats.json --output /tmp/service.json`.
The [numerical run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50587045439)
produced [formats.json.gz](formats.json.gz) from `snapshot/sana-feedback-format-menu-20261220`.
The [separate metadata run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50587188004)
and [combined metadata run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50587280762)
agree on the overlapping calendars. The latter produced
[service.json.gz](service.json.gz) from `snapshot/sana-feedback-format-service-20261220`.
