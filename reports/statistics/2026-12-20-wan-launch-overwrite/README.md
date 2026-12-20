# Can Wan write its result over a retired source word?

The [capacity and information audit](../2026-12-20-wan-intake-information/README.md)
left three cases where launch-time reservation needed one
extra 512 B word. Checking only the stable states admitted
all three. Here the result must instead have a concrete
address, with a timed last read for the source that previously
owned it. The four failures already proved at a mandatory
intake serve as negative controls.

## Address and service contract

Keep the split direct and Winograd operation graphs, ready
weights, capacities, original source dates, competing phases,
and both selected output deadlines. All FP32 feedback is paid.
Allow exactly the previously legal static dispatches, including
waiting until a later intake. The ordinary launch-reservation
control searches those orders again at the matched bank rate.

The deferred route may make its original result reservation
at write time when the dispatch reads the final use of a
raw source portion. This requires an actual 512 B address
within a source portion that has no outstanding reader.
Incoming portions still need a contiguous 1,536 B extent.
The original 1,024 B working reservation and all surviving
result states remain in the arena. The existing accumulator
holds the one FP32 result until its feedback write as it
does on the original serial dispatch. No additional buffer,
compression, arithmetic reorder or copying is modeled.

For each dispatch, read any previous FP32 state, then read
the raw parts, perform the ordinary compute and write the
result. All raw reads in that dispatch must finish before the
source addresses can be retaken. The source liveness model
continues to count other readers even if their input has
already arrived. The allocator searches 512 B aligned
contiguous intervals and audits all address overlap between
their ownership times. It reports separately any timed path
for which this concrete allocation has no witness.

Model the arena with four banks. Each aligned 512 B word
stripes evenly across them. Raw reading retains the 128 B/tick
operand limit and ingestion the 32 B/tick input limit. Charge
FP32 feedback at 256 B/tick (64 B/tick per bank) or
128 B/tick (32 B/tick per bank) independently for reads and
writes. For the three temporary-capacity cases, also compare
the fastest deferred schedule with a launch-reservation arena
that adds exactly one 512 B word under each rate pair. Each scheduled access must
fit the modeled ports at its bound address. The archived
serial service admits no overlap of dispatches, intakes or
the competing work. This comparison therefore tests same-address
ordering and port width within that contract. It does not
test hidden overlap, mapping to separate physical SRAM macros,
or implement a write port.

## Results

All three formerly launch-limited cases fit their original
deadlines with the deferred write at 256 B/tick in both
directions. The matched launch-reservation scheduler still
needs the extra word. The addressed witness reuses a 512 B
word in input portion 4 in each case.

| Route and phase | Capacity before / after, B | Reused address, B | Last source read ends | Result write starts / ends | First / final tick |
|---|---:|---:|---:|---:|---:|
| Direct, early | 5,120 / 4,608 | 3,072 | 862 | 874 / 876 | 1,612 / 3,532 |
| Winograd, cut-left | 14,336 / 13,824 | 11,776 | 2,120 | 2,162 / 2,164 | 1,779 / 3,554 |
| Winograd, cut-right | 14,336 / 13,824 | 11,776 | 2,120 | 2,162 / 2,164 | 1,779 / 3,554 |

The two Winograd phases select the same overwrite. The direct
case has a 12-tick gap from the last read to the new write.
Winograd has 42 ticks. These gaps are properties of the
verified schedules and partial-dispatch order. The negative
intake controls still fail even before the address search.

Reducing either direction of the feedback port misses the
old deadlines both with deferred allocation and with the
larger launch-time arena. At each reduced rate, the deferred
route still saves 512 B while matching the larger arena's
fastest verified first and final times.

| Feedback read / write B/tick | Direct first / final | Winograd first / final |
|---|---:|---:|
| 256 / 256 | 1,612 / 3,532 | 1,779 / 3,554 |
| 256 / 128 | 1,614 / 3,534 | 1,789 / 3,558 |
| 128 / 256 | 1,616 / 3,536 | 1,793 / 3,562 |
| 128 / 128 | 1,618 / 3,538 | 1,807 / 3,566 |

Thus the tested change removes a temporary capacity
requirement while preserving service at the same port
width. It does not repair a retained-value deficit at
intake. A separate raw/result address partition cannot enact
this particular overwrite. The concrete witness assumes a
shared address range with statically known final readers and
the modeled FP32 feedback ports.

## Reproduction

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50658066436)
used Python 3.12.16 and
[snapshot/wan-launch-overwrite-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/06873e96e22bc716630a0716dd00a8719ad21350).
The [result ledger](result.json.gz) includes the addressed
placements, last-read and write ticks, bank checks and timing
controls for all four pairs of read/write rates.

```sh
python3 scripts/check_wan_launch_overwrite.py --output /tmp/wan-overwrite.json
```
