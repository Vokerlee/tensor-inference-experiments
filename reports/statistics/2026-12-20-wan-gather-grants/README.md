# Combining striped gathering and resumable writes on the same Wan banks

The [striped gather model](../2026-12-20-wan-striped-ingress/README.md)
helps continuous input by overlapping reads across single-port banks.
The [resumable-grant model](../2026-12-20-wan-bounded-grants/README.md)
helps a paced Winograd schedule when the competing grant serializes
with native dispatch. The two results use different concurrency
assumptions. This replay gives both mechanisms the same writer,
reader, arrivals and physical arena.

## Shared contract

Use the same exact direct and temporal Winograd operation graphs,
partial dispatches, prepared weights, FP32 feedback, frame pitch of
640 ticks, 32 B/tick writer and 128 B/tick logical read. Continuous
input admits portions every 48 ticks within a frame. Paced input
uses 128 ticks. With depth zero, a payload word blocks all source
read service for that tick. With a one- or two-beat queue, the word
occupies its one 32 B bank group and the reader may gather words
from the other three groups. The queue reserves 128 or 256 B in
the same arena from the start. Arithmetic and result service of a
started dispatch can overlap writes in every configuration.

The competing client writes 48 payload ticks (1,536 B) on the
existing writer. Compare one grant with two ordered 24-tick pieces.
Each grant reserves the writer for two setup ticks before payload
beats; those setup ticks use no bank reads or writes. No grant can
overlap a compulsory ingress reservation on the writer. Continuous
input uses a declared window [1888,2128), and paced input uses
[1968,2128). Each native placement gets the same release, deadline,
volumes and setup prices for a given input cadence.

Consider grant starts every 16 ticks from release, both window
ends and the boundaries that place an entire grant immediately
before or after a compulsory ingress. Enumerate all legal
single or paired placements from this finite menu. For each,
reschedule all native dispatches with last-reader capacity
constraints and check the arriving bytes as allocated before any
coincident release. Preserve the first output deadline from the
best depth-zero contiguous-grant witness. Rank valid schedules
by final output time, then first output time and peak. Also
replay all variants at one common reduced capacity, 512 B below
the peak of that witness, while protecting both its output times.
These are finite grant-placement comparisons. Only the tested
bank and ingress schedules are covered.

With no competing writes, depth zero reproduces the four archived
shared-bank controls. Depth one and two reproduce the continuous
striped controls, including dispatches and feedback bytes.
Direct and Winograd each preserve their own arithmetic reference.

## Outcomes

Within each row below, the best whole and split grants give the
same first and final output times and peak. Values are model ticks
at 16 KiB, with one common reduced-capacity test per row.

| Route and arrivals | Depth zero, first / final | One beat, first / final | Two beats, first / final | Reduced budget | Depths that preserve both deadlines |
|---|---:|---:|---:|---:|---:|
| Direct, continuous | 1,488 / 3,408 | 1,456 / 3,372 | 1,454 / 3,372 | 6,144 B | none |
| Winograd, continuous | 1,747 / 3,458 | 1,702 / 3,413 | 1,682 / 3,394 | 15,360 B | two beats |
| Direct, paced | 1,612 / 3,532 | 1,612 / 3,532 | 1,612 / 3,532 | 5,120 B | one or two beats |
| Winograd, paced | 1,779 / 3,554 | 1,716 / 3,554 | 1,715 / 3,554 | 12,288 B | none |

Continuous Winograd with two beats finishes at 3,394 at the
reduced budget and peaks at 14,592 B, compared with the
16 KiB shared reference's 15,872 B peak. Paced direct with
one beat keeps both deadlines and peaks at 4,224 B versus
5,632 B with depth zero. These differences include the
queue charge and occur with a whole grant.

Paced Winograd with depth zero has a whole-grant witness at
12,800 B. Its payload runs during the end of the first plane
dispatch. The read ends at 1,992, the grant starts at 1,998,
and payload and plane arithmetic overlap at [2000,2003).
The fully serial prior model forbids that overlap. Both designs
use the same grant window in this control. The prior 1,536 B
advantage for splitting therefore cannot be added to the
striped queue gain. With the new contention model, splitting
never improves the tested boundary. The queue advances the
first paced Winograd result at 16 KiB without advancing its
last result. The strongest direct control is still faster and
uses less memory at both cadences.

The experiment charges data movement, ingress priority and
queue storage. It assumes the bank group wiring and the
separation between source reads and later compute. It does
not price implementation routing, area, energy or whole-network
latency.

## Reproduction

The four [matched jobs](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50664975044)
used `snapshot/wan-gather-grants-20261220` at
`2e0b9f8b0002356e577d8f7bcd7501b253723aba`.
[Archived outputs](result.json.gz) hold the original-control
digests, all placement summaries and the selected schedules.

```sh
for route in direct winograd; do
    for cadence in 48 128; do
        python3 scripts/check_wan_gather_grants.py --route "$route" --cadence "$cadence" --output "/tmp/wan-$route-$cadence.json"
    done
done
```
