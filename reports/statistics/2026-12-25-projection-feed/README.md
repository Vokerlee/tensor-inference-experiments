# When retained lines replace a narrower stream

Take the [same two representations](../2026-12-25-e2m1-stream/README.md)
and apply the [post-GLU contraction order](../../2026-12-09-glu-storage-residency.md)
to the 16 sampled rows as one logical batch. This is a feeder test.
The samples need not be adjacent, and the original full-image dataflow
does not require this batch schedule.

## Same operands, two ways to deliver them

The [verifier](https://github.com/Vokerlee/tensor-inference-experiments/blob/257899f3d09936bac894de75027453f08c2a4fcb/scripts/check_projection_feed.py)
checks all 56 manifest hashes. It uses exactly the reconstructed E2M1
digits and scales of the record study. Each pass issues 22 full K128
slices and one K64 tail across all 16 rows, with zero padding implicit
in the tail. Nine N128 panels cover 1152 output channels. Both physical
serializations recover the identical list of numerical input codes for
all 368 requests per pass. The schedule check repeats the same list nine
times without recomputing the data-independent calendar for each package.

One read opportunity returns a 64-byte line of encoded data. Each issue
can consume 128 decoded BF16 values after the read in that slot. A
256-byte LHS interface remains necessary. The model assumes a separate
path for RHS changes and FP32 returns, adequate local reads, ready
arithmetic and no decode latency. It does not simulate accelerator time.

* The [fixed 533-bit representation](../2026-12-25-e2m1-record/README.md)
  packs two final K64 requests per record. Concatenate 360 records and
  round once to 375 lines. Keep zero-based lines 180 through 186 across
  all scans. The reader prefetches while the current panel is consuming
  data, retains incomplete records and releases fully consumed lines.
* The sequential representation groups four sampled rows per scale
  block position. Three lines carry one frame. Scale packets use the
  earliest available slots from one frame before their own until one
  after. The verifier parses the serialized fields using only this
  window. The calendar charges the complete next frame before releasing
  a frame and releases the final two together. The calculation grants
  enough decode bandwidth for that burst. Input reads start every 368
  slots and last 360 slots for each panel.

## What changes the decision

| Representation | Startup slots | Encoded lines read | Last issue slot | Peak counted state |
|---|---:|---:|---:|---|
| Fixed with seven protected lines | 15 | 3319 | 3327 | 17 raw lines |
| Sequential without protected lines | 17 | 3240 | 3329 | 72 decoded groups |

The fixed layout needs 367 lines by issue 352, which forces 15 startup
slots. If at most p line deliveries per additional pass are avoided by
reuse, the final pass needs at least 15 + 8(7 − p) startup slots. Six
credits still need 23. With seven the verified placement reaches 15.
Only repeated deliveries can be credited. Prefetching a distinct line
is still a read. Without reuse the fixed lower bound is 71.

The fixed reader uses 1088 bytes of line state including retained data.
The stream peak represents 1224 bytes at 32 canonical nibbles plus
one scale byte per group, before scratch and in-flight frames. The peak
units and extra local circuitry differ. Neither count includes storage
of weights or accumulated outputs. No equality of implementation cost
is assumed. The stream avoids 79 reads, but fixed storage already meets
the timing target here. Changing the backing cost, stalls, weight order
or whether all rows can be expanded locally may reverse this comparison.

## Reproduction and limits

[Results](result.json) · [Hosted verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51688380395).
With Python 3.12.16 run
`python3 -B scripts/check_projection_feed.py --output result.json`
at the linked commit. All comparisons are exact. No network quality or
hardware speed is measured. The test compares delivery under the same
FP4 approximation. It does not certify that approximation against BF16.
