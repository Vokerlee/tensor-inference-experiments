# Can the native top-five reader cancel a dense gallery issue?

The [global cutoff replay](../2026-12-20-topk-global-cutoff/README.md)
uses score codes to reduce exact comparisons after the score producer has
completed them. Here the exact rank contract can affect the producer itself.
The [archived recognition task](../2026-12-20-attention-task-receiver/README.md)
has 100 frozen query descriptors and a gallery of 2,000 images. Its
five nearest neighbors determine an ordered class vote. No new queries,
recipient masks or network inference are introduced.

## Frozen comparison

Treat each score as a dot product of normalized gallery and query descriptors.
Serve K128 chunks for each N128 panel. The fixed control computes every
score and keeps only five online exact candidates. It needs no full score
buffer. Each tested producer order is fixed before the query, using archive
order, class-label order, or descending inner product with the gallery
centroid. The latter two only use immutable gallery data. The same physical
granularity and final order by decreasing score and increasing gallery index
apply to all plans. All comparisons retain the reference FP32 score bits of
selected neighbors.

After one chosen K boundary (c), the bound on each dot product is its
observed partial sum (s_i(c)) plus
(lVert x_{c:}Vert_2lVert g_{i,c:}Vert_2), for query (x) and
gallery entry (g_i). A panel bound uses the maximum partial sum and
the maximum gallery suffix norm on that same panel. Only a **strict**
gap below the exact current fifth score permits dropping all remaining
issues for that panel. The cutoff is obtained from completed gallery
panels, with an initial seed of one, two or four whole panels. A
panel may be canceled at its nominated boundary only. An optimistic
control supplies the final fifth score before the first panel and uses
the stronger maximum of individual bounds. This reveals whether a late
cutoff or a loose panel bound matters at all for N128.

The audit computes descriptor dot products in binary64, adds a
conservative numerical guard before casting each upper endpoint to
FP32, and checks every omission against the independent full score.
When a panel completes it provides the scores of the archived reference
order. Success means these completed panels suffice to reproduce the
exact five score words, total order and the archived vote. This is a
producer-work audit, with no cycle-accurate proof for a changed finite
matrix accumulation order.

The access granularity control uses N16 with the favorable oracle and
the last K boundary. It reports omitted subpanels without treating them
as N128 issues. A separate identity oracle knows the five final
indices and counts the number of dense panels they occupy. It represents
perfect information before any score issue, without a way to acquire it.
The illustrative serialized price charges four ticks per matrix issue
and one tick per 32 values for the panel and query scans. Common rank and
delivery work, coefficient traffic and the cost of storing the gallery
norm metadata are outside that price. The free issue-count comparison
bounds any claimed savings from these cancellation events.

## Whole-panel cancellation

The archive has 384 features, so the dense control needs 48 matrix
issues per query, or 4,800 across the archive. No tested bound drops
any K work at the first possible cut, K128. All savings come from
the final K128 issue after the K256 cut.

| Fixed gallery order | Best causal query count with any cancellation | Causal issues saved | Oracle queries with any cancellation | Oracle issues saved |
| --- | ---: | ---: | ---: | ---: |
| Archive | 6 | 7 | 29 | 91 |
| Class labels | 33 | 105 | 59 | 393 |
| Gallery centroid | 42 | 85 | 75 | 280 |

The highest causal total uses one completed seed panel and static class
ordering. Its 105 canceled issues are 2.19% of the dense total. The
free final threshold and per-lane bound together reach 8.19% in that
order. The best dense selector is faster than every causal policy after
the stated scan charge on all queries. At the final cut every examined
panel can save at most one issue. With equal serialized scan and issue
prices an individual panel cannot repay the scan even when it passes.

## Compaction of the last issue

Keep the first complete N128 panel as the seed. Issue the same K256
prefix for the other panels and consider groups of 16 neighboring gallery
columns independently. Apply the same group bound to each strip. Give
the compact route an ideal gather that can concatenate any eight live
strips into one N128 issue, remap their partials, and return the exact
completed scores. No packing overhead is included in the ideal counts.
The partial accumulator reserve is 7,488 B before index lists and local
staging. A panel-first dense implementation needs only one 512 B partial
panel at the matrix boundary under the same per-query schedule.

| Fixed gallery order | Causal queries with any dense issue saved | Causal dense issues saved | Oracle queries with any dense issue saved | Oracle dense issues saved |
| --- | ---: | ---: | ---: | ---: |
| Archive | 3 | 4 | 65 | 375 |
| Class labels | 24 | 89 | 86 | 689 |
| Gallery centroid | 31 | 83 | 90 | 511 |

Totals are over 100 queries. The compact causal route freezes the fifth
score from its seed for the entire prefix and therefore may save fewer
issues than the panel-first policy, which updates the threshold after
each completed panel. With the final fifth score supplied free, the most
favorable layout saves 689 issues in aggregate (14.35%). In any one
query it saves at most 14 final issues or 56 ticks at the declared
price. Examining the 1,872 partial scores at 32 values per tick already
takes 59 ticks, before the query suffix pass, partial transfers or
packing. The separate lane-wise N16 diagnostic finds 5,290 omittable
strips in archive order across 91 queries. That count is not a reduction
in dense issues.

The original rank graph identifies exact future recipients and permits
cancellation of individual panels, yet this scan-based design does not
repay its observations on the declared engine. A fused partial maximum
or a pre-existing exclusion summary could change that calculation.
A finer native issue shape or a faster reduction also changes the
comparison. The result uses one gallery and one query per matrix
schedule. It provides no measurements of the target ISA, batched GEMM
or overall model latency.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50695414397)
uses NumPy 2.5.4 and produces the per-query [result ledger](result.json.gz).
Each trial checks exact rank, original score words and the archived vote.

```sh
python3 scripts/check_gallery_topk_panel_admission.py --output /tmp/result.json
```
