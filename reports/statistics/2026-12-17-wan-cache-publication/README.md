# Frame ownership and last-use publication in the Wan causal cache

This replay joins the [literal native Wan graph](../2026-12-01-decoder-source-consumers)
to [direct packed cache receiving](../2026-12-01-wan-vtest-native-packed-cache)
and its [expanded-reader control](../2026-12-01-wan-vtest-packed-cache).
It also checks the matching bear recordings. Both receivers use the
same chosen cache width. Across four comparisons at 4 and 6 bits, the
complete raw and image arrays are byte-identical between direct packed
receiving and materialized expansion. The result is a preservation of
the archived cache format and its decoded operands. Its previously
measured approximation to native BF16 remains a separate quantity.

## The actual lifetime of a cache frame

The graph replay matches the independently captured convolution
geometry. For 28 residual cache slots it follows the actual BF16
storage offsets and temporal strides through whole-frame views,
clone, temporal concatenation and zero padding. It reconstructs
84 convolution windows containing 252 frame references. Each
window matches the runtime's ordered sequence of current frames,
zero atoms and retained old frames. The selected closure has no
raw arithmetic consumer other than those convolutions, and no
alias escapes in the graph's video output. Its 28 terminal storage
leaves match the final history of the 28 slots.

This result concerns the selected residual layers. Other cache
owners are retained at their recorded raw capacities. The tracked
clone, concatenation and padding outputs total 3.216 GB of logical
tensor writes at BF16 storage width. That is a graph footprint over
events and not measured SRAM traffic. The existing native packed
reader also removes a sum of 178,716,672 B of full-carrier temporary
extents across calls in each matched decode. The extent sum is not
peak memory or measured transfer volume.

## Skip publications outside the closed decode horizon

The archived runtime clears the cache at the end of the decode.
It publishes 120 fresh packed frame records, of which 74 are later
read. A last-use schedule skips values with no future reader and
releases every live frame after its final read. It tracks exact
frame identity and the same fixed-width packing on each surviving
read. This is a counterfactual schedule on the verified dependency
trace. Both clips have the same topology and byte counts.

| Cache width | Original publication bytes | Last-use publication bytes | Original after-call peak | Last-use after-call peak |
| --- | ---: | ---: | ---: | ---: |
| 4-bit | 132,802,560 | 79,949,824 | 76,263,424 | 75,995,136 |
| 6-bit | 197,683,200 | 119,009,280 | 102,739,968 | 102,340,608 |

The peak columns include the unchanged raw caches. Deferring the
same 74 live packings until their first historical read preserves
the publication byte counts, while retaining the 9-bit input of
the packer longer. The after-call peaks reach 140,384,256 B at 4 bits
and 140,974,080 B at 6 bits. Frame packing during the critical read
and transient coexistence of both forms are outside those peaks.

## Capacity at a 64 MiB cache budget

Even after terminal pruning, the fixed packed representation and
unmodified raw caches exceed 64 MiB. If all live frames remain in
that representation and offloaded frames travel as complete pages,
twice the peak footprint excess bounds the required external traffic.
The extra factor accounts for both a write and a later read of live
data. The replay compares whole-page eviction by furthest next read
and largest page, with immutable external records and direct reads
on demand. Neither policy changes the decoded words.

| Cache width | Round-trip lower bound | Furthest-next-read round trip | Largest-page round trip |
| --- | ---: | ---: | ---: |
| 4-bit | 17,772,544 B | 21,463,040 B | 21,463,040 B |
| 6-bit | 70,463,488 B | 76,677,120 B | 89,456,640 B |

These are after-call capacity and payload witnesses. They reserve
the stated budget for cache state alone, with current activations,
weights, temporary processing, transfer deadlines and silicon energy
outside the accounting.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50132900023)
checks the graph geometry, complete archived arrays, original state
ledger and five helper controls. It preserves two earlier archive
compatibility failures and agrees with the first successful replay
on all four earlier result groups. The [index](index.json) binds the
frozen sources, inputs and logs.
