# The LTX cold-weight boundary spans both memory arenas

The [geometry transfer](../2026-12-20-ltx-ingress-geometry-transfer/README.md)
left five cold weight passes per convolution in the first LTX upsampling
block under separate 2 MiB argument and result arenas. At least one
batch of 12 patches is required to complete the 48-patch layers in
four passes. The four-pass frontier minimizes the largest argument
reservation over contiguous partitions at each allowed cohort width.
For raw ingress and for geometric zero elision with descriptors,
the frontier has a single point with four equal batches. It gives the
following minimum reservations, with two RHS slots per batch.

| FIFO representation | Argument arena | Excess over 2 MiB | Result arena | Excess over 2 MiB |
| --- | ---: | ---: | ---: | ---: |
| Raw | 2,236,608 B | 139,456 B | 2,310,144 B | 212,992 B |
| Static elision with descriptors | 2,101,344 B | 4,192 B | 2,310,144 B | 212,992 B |

The argument constraint alone rules out four passes for these two
representations, even if the result allocation were free. The argument
minimum already pays staging, rounded FIFO allocations and physical
circular bank service.

## Two changes at fixed arena sizes

For a fixed raster and known padding, independent input and output
coordinate counters can reconstruct the keep/omit decision. The replay
keeps one tick each for the append and pop decisions and reserves
the same 32 B FIFO head state, including pointers and counters.
Removing the per-stripe descriptors leaves payload placement and its
bank audit unchanged. The model still requires simultaneous read and
write service on the payload banks. Runtime masks or variable
packet lengths require their own representation.

The 786,432 B BF16 residual is required by the final vector addition.
Relocate 213,248 B of it to the larger on-die memory before the first
convolution, preserving its original words and placing it back at its
original position in the final join. The two transfers are serialized
with other work, with one source read and one destination write beat
for each 256 B stripe per direction. The result arena retains a
256 B staging beat for the reload, which runs one stripe at a time
before the associated addition. This costs 3,332 modeled ticks and
adds a disjoint 213,248 B backing reservation. Both convolutions keep
their existing arithmetic, matrix traversals, vector bridge and
batch barriers. The compare uses the best static raster partition
within this calendar for each representation and placement.

| Ingress | Residual moved | Cold passes per convolution | First convolution and bridge (ticks) | Pair finish (ticks) |
| --- | ---: | ---: | ---: | ---: |
| Raw | 0 B | 5 | 1,763,296 | 3,514,304 |
| With descriptors | 0 B | 5 | 1,760,306 | 3,508,324 |
| Coordinate counters | 0 B | 5 | 1,760,176 | 3,508,064 |
| Raw | 213,248 B | 5 | 1,764,832 | 3,517,376 |
| With descriptors | 213,248 B | 5 | 1,761,842 | 3,511,396 |
| Coordinate counters | 213,248 B | 4 | 1,640,474 | 3,268,660 |

The combined layout reserves up to 2,081,760 B of arguments and
exactly 2,097,152 B of results, including the remaining residual
and one reload stripe. Its four batches use respectively two,
four, four and two RHS credits. The timing gain is 245,644 ticks
(6.99%) against the raw plan and 239,404 ticks against the
coordinate-only plan. Neither change alone removes a weight pass.
The paid relocation loses even with packed ingress when descriptors
remain. This is a joint capacity condition at unchanged arithmetic:
insufficient space in either arena prevents the larger cohort.

Both controls replicate the 2 MiB archive calendar. The cost of the
coordinate predicates and their address counters is a modeled
one-tick service in each direction. The result allocation leaves
no spare space beyond the stated staging stripe. Additional
allocation granularity, slower service or competition for the
backing memory can change the outcome. The experiment keeps the
fixed raster and matrix mapping, measures two layers by a service
model, and does not measure chip timing or end-to-end video latency.

## Reproduction

The [capacity search](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50668526916)
produced [frontier.json](frontier.json). The [paid comparison](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50668899798)
produced [placement.json.gz](placement.json.gz). Both scripts are
available at the [verified source snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/ltx-residual-placement-20261220).

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/check_ltx_ingress_result_cut.py --output /tmp/ltx-frontier.json
OPENBLAS_NUM_THREADS=1 python3 scripts/check_ltx_residual_placement.py --frontier /tmp/ltx-frontier.json --output /tmp/ltx-placement.json
```
