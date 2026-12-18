# Spatial row placement across the ConvNeXt V2 GRN/FC2 cut

The pinned [GRN implementation](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/layers/grn.py)
reduces the spatial axes and forms one shared channel-normalization
denominator per sample. Once these statistics are fixed,
[FC2](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/layers/mlp.py)
acts on one spatial position at a time (linear or 1 × 1 convolution).
Thus a complete spatial row may issue before another, keeping each
row's channel order intact. This statement concerns the selected per-row
arithmetic. It does not assert arithmetic equivalence between split
projection and native accumulation. Write each result to its spatial
index before the next spatially mixing operator. Charge a single staged
output row and the output transfer for both read orders. The indexed
output destination and weight/statistics storage are common external
capacity. A consumer requiring immediate raster order must use the
canonical case or price a separate reordering queue.

## Protocol

Reuse the three blocks and 63 positions per block from the
[certified projection replay](../2026-12-18-grn-retention-service/README.md)
with the existing prefix certificate and tolerance. Select the same
compact state before an immutable placement decision. Use the same
projected mode even for a row routed to backing memory. The executable
test compares fixed BF16 with exact static placement, an adaptive route
using a canonical-prefix rule that can decide row by row once sizes are
known, and lookahead software that optimally places already encoded
records in either issue order. Software knows no additional
information about the actual denominator. This isolates what it gains
by coordinating placement under a known ordering constraint.

Versioned service model. Collect all sampled raw prefixes. Encode in a
serial phase before accepting tails and protect the out-of-place
destination and one wide pair. Spilled rows have head and tail stored
in backing; a cold tail needs a 256 B arena landing slot. Read rows after
the full scope statistic arrives, preserving the per-row K order.
Reserve 768 B preparation and 512 B return space together on readout.
Allow one input and one output row at a time. In this protocol, read
scratch can be reused as landing space before the first read.
Account for a common fixed matrix issue time, vector rate, local memory
port and backing port. Report service serialized or as a resource-work
floor, without double-counting serial and overlapped alternatives.
Common norm computation, weights, residual-stream operands and the
unsampled rows are outside the timed model. The projected path's extra
matrix issues and encoding work are charged. Use a 40, 44 and 48 KiB
arena; compute row placement with explicit refill capacity.

Decision. If legal row permutation saves no traffic beyond exact
canonical placement, compiler placement suffices for this trace.
If adaptive projection has a larger service floor than the full raw
calendar, optimization of the placement and overlap under the same
mapping cannot close the gap.

## Results

The replay admitted compact prefix formats for 63, 54 and 43 positions.
The inherited absolute error limit for each sample is the norm of the
unweighted prefix contribution divided by 128. BF16 is the exact
retention reference in the inherited decoded-real model. The cut is
from the actual model graph, but only 189 selected positions and
prepared W8 FC2 weights are timed here. The full spatial denominator is
inherited from the archived capture.

| Arena | Fixed BF16 roundtrip, B | Causal prefix, B | Software canonical, B | Software indexed, B |
| --- | ---: | ---: | ---: | ---: |
| 40 KiB | 55,296 | 14,880 | 12,640 | 12,640 |
| 44 KiB | 27,648 | 0 | 0 | 0 |
| 48 KiB | 4,608 | 0 | 0 | 0 |

At 44 KiB the adaptive route completes with no backing transfer and
uses at most 44,720 B including scratch. The unrestricted row order
provides no additional locality in any of these samples once the
compiler uses optimal canonical placement. The simple causal rule is
within 2,240 bytes total of that optimum at 40 KiB.

At 40 KiB, sum of the three cohort totals, in modeled ticks:

| Matrix issue ticks / vector lanes per tick / local B per tick / backing B per tick | Fixed BF16 feasible serial | Best adaptive serial | Adaptive resource-work floor |
| --- | ---: | ---: | ---: |
| 1 / 128 / 32 / 16 | 31,266 | 53,555 | 44,202 |
| 8 / 128 / 32 / 16 | 35,235 | 60,576 | 44,202 |
| 8 / 128 / 64 / 32 | 20,547 | 38,248 | 22,262 |

The adaptive work floor exceeds the raw serial schedule at every
capacity and profile tested. This holds for the full attempted
projection plus packing of all prefixes, with the modeled local
traffic and isolated cohort execution. It does not penalize the
software placement search. In particular this rules out gaining time
by changing only the order of the already selected operation mix.
It leaves open selective attempts, joint projections and hardware
interfaces that eliminate transfers. The earlier overlapping
calendar allowed some rows to bypass early projection entirely;
its reported gains refer to a different attempt policy and
resource model. This replay measures the cut and supplies no
quality or runtime claim for an end-to-end network.

For the exact software control, scan rows in reverse and retain each
reachable suffix's number of local bytes. A row is feasible under the
canonical contract only when its full bytes fit in addition to those
still-live local bytes, whether it is fetched or already resident.
Indexed readout relaxes this condition to a total local-byte ceiling
once local rows can be released first. The same test exhaustively
compares both recurrences with every placement for four-row
small-integer controls.

Reproduce with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-grn-indexed-refill/replay.py --output /tmp/grn-indexed-refill.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50311996005)
completed all three blocks. [Evidence](evidence.zip) contains per-block
placement, resource totals and input identities. The [hosted log](hosted-log.json.gz)
preserves provenance.
