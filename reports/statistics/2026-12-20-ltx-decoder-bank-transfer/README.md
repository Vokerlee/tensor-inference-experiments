# The Wan gather rule under the full LTX decoder's bank demand

[Wan striped ingress](../2026-12-20-wan-striped-ingress/README.md) recovered
early read service from groups that the current write had left idle.
This transfer uses all 45 calls from both [native LTX geometries](../2026-12-02-ltx-native-convolution-captures)
and the actual patch shapes, tails and dense issues of the
[complete encoded decoder controls](../2026-12-02-ltx-full-encoded-decoder).
All call identities, input and output shapes and native MAC counts agree.
The archives use two resolutions of one clip and fixed numerical routes.
This replay changes neither route nor its arithmetic.

## Bank service and overwrite

Use the [archived LTX bank mapping](../2026-12-17-ltx-banked-lowering-schedule)
with eight 512-entry groups and 32 B per group per tick. The full-width
producer writes all eight groups every tick. Aligned and rotated
layouts give the same saturation for these channel widths. A gather
queue, including the two-beat Wan rule, cannot pull words from a group
while every group is writing on the existing single ports.

There are three explicit controls for each full patch. Keep the 512-row
ring and allow the producer to pause when necessary, deepen the ring
enough to accept the complete burst then read it, or add read service
that can select groups independently during writes. With a paused
producer, use the idle ticks to evacuate the oldest row before the next
write would overwrite it. Reads and writes take one bank-group service
slot each. The single-port source read phase needs two slots per row
even when the producer can pause. Without any overlap, deepening the
ring removes the overwrite and keeps the same read/write demand. A
double-port ideal can read each row one tick after its write. These
are source-service calendars with a destination able to accept each
evacuated word. Their feasibility does not include that destination's
capacity or contract with the lowerer.

| Actual source patch | Input channels | Rows per bank | Raw bytes to evacuate before the burst ends |
| --- | ---: | ---: | ---: |
| 3 × 6 × 6 | 128 | 108 | 0 |
| 3 × 6 × 6 | 256 | 216 | 0 |
| 4 × 6 × 6, hybrid main path | 256 | 288 | 0 |
| 3 × 6 × 6 | 512 | 432 | 0 |
| 3 × 6 × 6 | 1,024 | 864 | 90,112 |

At 1,024 channels, an unpaused burst overwrites 352 rows per
group. The same 88 KiB could be added to the ring for that layout.
With the original depth and fixed arrival cadence, at least four
group reads per tick must be available alongside the writes.
The replay produces a deadline-feasible schedule with four,
which means 128 B/tick of concurrent read service. The service
must reach any of the eight banks selected by the schedule.
Permanently adding a port to four fixed groups would leave
other banks unable to evacuate their old rows. The footprint of
the destination and interference with later reads remain separate
requirements.

The full mapper has 11 of 45 calls in this overwrite regime
in each resolution. The spatial mode assigns those calls 10.28%
of its dense N128 issue work and 11.98% of the decoder's native
convolution MACs. The earlier 4 × 6 × 6 source check also found
overwrites at 512 channels. The actual spatial SFC46 path uses
three input frames and needs 432 rows instead of 576 at that width.
Capacity thresholds must follow the actual physical patch.

## Connected portions and leverage

For each of 20 actual residual blocks, retain the two adjacent
convolutions and the intervening RMSNorm and SiLU, plus the residual
add. Count the dense K256/N128 issues at one per model tick, the
stored prepared RHS weights and scales at 4,096 B/tick if loaded
cold once, and a lower bound of three vector lane uses per output
scalar across those three vector stages at 128 lanes/tick.
Resident prepared RHS omits the cold work. These are service
floors. They do not reconstruct layer arrivals or assert that
all work overlaps. A repeat load on the target would raise the
weight requirement.

| LTX 256 spatial block | Dense issue floor | Cold RHS floor | Vector floor | Maximum shortening of its modeled source stages |
| --- | ---: | ---: | ---: | ---: |
| Mid block | 70,656 | 71,760 | 3,072 | 13,808 |
| First up block | 105,984 | 17,940 | 9,216 | 41,376 |
| Second up block | 176,640 | 4,486 | 30,720 | 137,600 |
| Final up block | 423,936 | 1,496 | 110,592 | 493,056 |

The rightmost column sums the change from serial source service
to ideal independent reads for every actual patch. It bounds
the saving from shortening only those stages when the same
dependency and resource order is held fixed. Some or all of it
can already overlap other compulsory work. The modeled cold RHS
floor is comparable to the issue floor in the 1,024-channel
block. In the later blocks the earliest source read can matter
without a capacity violation. An application decision needs
production timestamps after the vector stages, the consumer's
per-bank reads before each overwrite, the position and lifetime
of evacuated rows, and overlap with RHS programming on the
target ports. The archive has counts and shapes but lacks that
joint device calendar.

The [complete request inventory](../2026-12-02-ltx-complete-request-work)
puts the 256 decoder at 0.252% of native dense MACs for 50
denoiser calls and a cold prompt under CFG batch 2. At one
denoiser call it is 8.55%. These are MAC shares for the archived
request configurations, not latency shares or validation of a
one-step model. The candidate is a decoder frontend improvement.
Its full-request impact remains open.

## Reproduction

[Recorded bank demands, block work and input digests](result.json.gz)
from [hosted CPU replay 50602067745](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50602067745).
Tested source snapshot `snapshot/ltx-decoder-bank-transfer-20261220`.

```sh
python3 scripts/ltx_decoder_bank_transfer.py --output /tmp/ltx-decoder-bank-transfer.json
```
