# Pricing an online P/V certificate after fallback prefetch

The [fallback-first P/V replay](../2026-12-20-attention-fallback-prefetch-transfer/README.md)
found an archival opportunity for several late attention choices. It
kept two late BF16 readers and finished the incumbent's first value
prefetch at model tick 161. Check whether a shared online observer can
choose a faster continuation by that point and fit the same source
arena. Keep the two largest archived gains and the control whose one
tick of fully informed static headroom disappeared after the prefix.

## Method

Freeze the split layout, exact consumers, strongest head-specific
common static schedule, 4-tick matrix issue profile and 1/128 signed
receiver bound from the predecessor. Replay the same prefix that was
selected before the original tick-130 gate, including operations still
in flight. Enumerate recipe pairs that reproduce both already issued
packet prefixes. Exclude a pair if a necessary service bound or an
exact continuation from that prefix cannot finish strictly earlier
than the incumbent at gate 161. No numerical outcome enters this
menu. Metadata is then provisionally supplied from the captured V.
For each distinct row and direct interval, accumulate the fixed
outward cap-one E4M3 error envelope over P, then use the 24-bit
mean-and-spread certificate. Compare with the archived eligibility
and check that the causal mass floor guards the same tolerance.
An interval may be used in several recipe pairs. Archive access is
used for verification and is excluded from the input to the menu.

Price separate accumulators for every use of a direct interval, then
share one accumulator set per distinct query row and interval.
The input service has 16 updates per tick. The model charges at least
one update per input for the mass floor, fused with an interval update
where possible. Each additional covering interval requires its own
update. The byte estimate includes three 24-bit live moment counters,
a three-byte prepared term per completed interval and two three-byte
mass counters. The model gives every closed interval its own three-tick
finalizer and one tick for choice. It excludes V metadata, routing and
storage for final choice, so meeting these two costs alone would be
insufficient. The split source arena has 44 B free after exact
retention.

## Results

| Head key | Query indices | Faster feasible recipe pairs at 161 | Archived certified | Cap-one certified with V known | Static → fastest cap-one certified at 161 |
| --- | --- | ---: | ---: | ---: | ---: |
| (512, 5, 0) | (1, 3) | 32 | 2 | 0 | 1,006 → 1,006 |
| (512, 11, 0) | (0, 1) | 10 | 3 | 3 | 873 → 739 |
| (512, 11, 4) | (0, 2) | 21 | 0 | 0 | 1,006 → 1,006 |

In the first row the archived pair (15, 15) at 873 ticks has an outward
bound below the tolerance on both queries. Its 24-bit arithmetic
overflows on the second query, so the compact certificate refuses it.
The last row supplies the intended no-gain control. Its physically
faster recipes already fail the archived quality check.

All three menus require 16 distinct row-interval counter sets. Sharing
reduces the work to 3,604 updates per pair, from 14,918–40,352. The
shared scan ends at tick 227 and yields a choice at tick 231. The
estimated peak is 150 B before any V metadata. Both the 161-tick gate
and the 44 B slack fail, even with unlimited parallel finalizers and
V known. This rejects the priced full-menu observer. It places no lower
bound on a different observation or a smaller menu supplied by an
independent policy.

The mandatory prefix reads 256 or 384 of the 1,029 value rows. Of
the rows needed for the candidate interval summaries, 773 are absent
for each positive and 645 for the control. Just reading these missing
BF16 rows is 98,944 or 82,560 B, corresponding to at least 387 or 323
ticks at an assumed 256 B/tick, starting from tick zero without port
contention. The whole-head maximum also uses rows outside the prefix.
The certificate needs the actual activation descriptors or valid
outward substitutes. This rules out building these exact descriptors
from the mandatory prefix reads alone. An upstream V producer or an
independent metadata stream remains a distinct implementation with
its own work, timing and storage obligations.

The best result of 739 is a conditional continuation in a model
with V descriptors already available and the choice supplied by 161.
With the priced observer the static fallback is the feasible choice
in these cases. No end-to-end or device performance is measured.

## Reproduction

[Bounded hosted CPU run 50687363275](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50687363275)
used Python 3.12.16 and produced [result.json](result.json). The script
verifies the input capture and predecessor identity or records its
SHA-256, respectively.

```sh
python3 scripts/check_attention_runtime_certificate.py --output /tmp/result.json
```
