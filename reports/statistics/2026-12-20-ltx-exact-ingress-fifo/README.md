# Exact ingress storage crosses the LTX weight-reuse threshold

The [cold-weight control](../2026-12-20-ltx-bridge-rhs-prefetch/README.md)
finishes the connected 256-pixel spatial convolution pair in 3,998,516
modeled ticks at 1.25 MiB of argument memory. The strongest checked raw
schedule uses three batches (3+3+2) in each convolution. A four-patch
batch there needs a raw FIFO of 809,984 B. The other reservations,
including two weight slots, take 733,056 B. At the same total capacity
the replacement FIFO therefore has 577,664 B available.

The capture uses the original raster order of the eight patches, split
into two batches. Each ingress stripe is 128 BF16 channels (256 B).
Static padding elision keeps the bytes of every stripe inside the
spatial boundary and reconstructs stripes wholly outside it as zero.
The program verifies that those stripes contain only positive BF16
zero. A second design losslessly encodes the BF16 exponent and
reconstructs the original words. The check verifies exact decoding on
both captured convolution inputs before any Winograd transform,
precision conversion, or accumulation. It keeps the original fixed
full-rate source calendar and readiness times. Two alternate groupings
serve as diagnostics without assuming the producer can reorder for free.

| FIFO at 1.25 MiB | Largest FIFO allocation | Argument reservation | Batches per layer | Pair finish (ticks) |
| --- | ---: | ---: | --- | ---: |
| Raw, best checked 3+3+2 plan | See control | See control | 3+3+2 | 3,998,516 |
| Static padding elision | 576,672 B | 1,309,728 B | 4+4 | 2,917,000 |
| Exact exponent packets | 506,016 B | 1,239,072 B | 4+4 | 2,915,960 |

The table for both packed plans budgets one tick each for encoding and
decoding, with independent issue of one stripe per direction per tick.
The modeled memory uses eight 32-byte payload banks with independent
read and write service, a separate four-byte descriptor lane with one
read and one write each tick, and raw staging. The reservation rounds
each pool independently. The address replay verifies ownership until
read completion, circular wraparound and per-bank issue limits. Raster
payload peaks are 256 B per direction and 512 B combined for static
elision, and 224 B per direction and 448 B combined for exact exponent
packets. A single shared 256 B/tick port cannot preserve these particular
raster calendars. The first convolution plus vector bridge completes at
1,460,548 ticks for static padding and 1,460,028 ticks for exact exponent
packets. The cold RHS rate is 256 B/tick throughout.

Static elision leaves 992 B of argument headroom in this allocation.
With three ticks each for encoding and decoding it requires 577,696 B
of FIFO, exceeding the FIFO budget by 32 B even though the simultaneous
live-byte peak still fits. Allocation and timing therefore matter even
for a data-independent representation. The static change cuts modeled
pair time by 27.0% by removing a complete cold-weight pass in each
convolution. Exact exponent packets permit four RHS slots, with only
1,040 ticks of extra improvement. Their capacity depends on input
contents. A stream requiring raw records can exceed the reservation.
The measured byte distribution comes from the two archived operands,
and the timing comes from the analytical service model. No decoder or
accelerator timing was measured.

## Reproduction

Run at the [verified source revision](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/ltx-exact-ingress-fifo-20261220).

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/check_ltx_exact_ingress_fifo.py --output /tmp/ltx-exact-ingress-fifo.json
```

[Hosted run 50667608133](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50667608133)
produced the bundled [result](result.json.gz). The result identifies the
capture, source readiness schedule and service archives by SHA-256 and
records the byte and bank replay for each layout.
