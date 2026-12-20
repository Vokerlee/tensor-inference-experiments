# Exact placement under repeated result SRAM requests

The [one-request phase comparison](../2026-12-20-result-port-arrival-phase/README.md)
showed that a single background grant can change the best placement
near the ConvNeXt crossover. It left open whether the addressed bridge
keeps a robust advantage under repeated interference. This replay
reconstructs the [addressed ConvNeXt calendars](../2026-12-20-gradient-addressed-bridge/README.md)
at 10 and 16 B/tick, freezes all native resource orders, and transfers
the resulting decision procedure to the [coupled SANA wide-DMA
case](../2026-12-20-sana-qkv-coupled-transfer/README.md). The SANA case
has a normalized input to QKV and a separate raw skip. It has a
different graph and uses a different capture.

Each background client issues eight equal, nonpreemptive requests to
result SRAM. The period is the uncontended incumbent completion divided
by eight and rounded down. The first release is placed at eight evenly
spaced phase samples within one period. The modeled workload reserves
the same physical result port as native traffic. Its requests occupy
the same number of ticks on each route and share the same latest-start
contract, one maximum native result operation after release. Request
priority starts a pending request when the current grant clears.
Three fixed reservations start the request at release, halfway through
the allowed wait or at the end of that wait. Reservations can leave
an unusable fragment immediately before a grant when the next native
operation does not fit. Native copies still hold all of their required
SRAM endpoints. Replay checks native dependencies, port collisions,
operand leases, addressed transfers and background deadlines.

For each contender, choose one placement and one arbitration policy
before seeing the phase. Require every initial output and SANA's
raw skip to match or beat the respective outcomes of the
request-priority incumbent for each phase. Among protected choices,
minimize the worst final tick over the eight phases, then the
summed final ticks. The static comparison includes exact packing
and BF16 through DMA on ConvNeXt, and the wide-DMA backing plan
on SANA. It holds each archived layout and result capacity fixed.

## From an isolated blockage to repeated interference

To test the isolated margin, insert one burst immediately before
each coupled store or load, and compare the latest output it can
affect against the uncontended competitor's deadlines. Allow equal
first-output time and require a strict final gain. At 10 B/tick
the most sensitive store and reload can each tolerate 129 ticks.
At 16 B/tick their minimum margin is 1,049 ticks and the first
gradient is limiting. Both thresholds were checked by full-DAG
replay at the boundary and one tick beyond it. Under wide DMA,
SANA retention is already 5,193 ticks late on its first output
and 5,824 ticks late on its final output before adding interference.

For a separate sufficient check, use a fixed-order request-priority
calendar and charge all possible background service released before
each uncontended deadline. Native tasks never wait for an unissued
background request under this policy. Trace the latest predecessor of each task in the fixed-order DAG.
Only an active background grant can add waiting beyond that
predecessor under request priority. Those additional waits lie
in disjoint parts of the traced path. The whole service time
of requests released before the deadline therefore bounds the
extra waiting up to that deadline. The
calculation makes no assumption that the sampled phases are the
worst phase. It does assume the declared release envelope, a
background request on this one port, and fixed native orders.

## Results

The table shows worst final ticks over the phase samples. The resident
column uses its best eligible fixed arbitration policy. Already
ineligible SANA placement has no value in that column.

| Workload and bridge | Burst ticks per period | Best bypass or packing | Resident BF16 | Preferred placement |
| --- | ---: | ---: | ---: | --- |
| ConvNeXt, 10 B/tick | 0 | 8,868 | 8,738 | Resident |
| ConvNeXt, 10 B/tick | 34 | 8,877 | 8,894 | Packed |
| ConvNeXt, 10 B/tick | 69 | 8,912 | 9,148 | Packed |
| ConvNeXt, 10 B/tick | 138 | 8,981 | 9,622 | Packed |
| ConvNeXt, 16 B/tick | 0 | 8,868 | 7,664 | Resident |
| ConvNeXt, 16 B/tick | 34 | 8,877 | 7,822 | Resident |
| ConvNeXt, 16 B/tick | 69 | 8,912 | 8,076 | Resident |
| ConvNeXt, 16 B/tick | 138 | 8,981 | 8,389 | Resident |
| SANA, 256 B/tick | 0 | 1,243,549 | – | DMA backing |
| SANA, 256 B/tick | 4,857 | 1,272,004 | – | DMA backing |
| SANA, 256 B/tick | 9,715 | 1,315,825 | – | DMA backing |
| SANA, 256 B/tick | 19,430 | 1,381,834 | – | DMA backing |

At 10 B/tick, a single 34-tick burst is well inside the isolated
129-tick margin. Eight such bursts make retention lose at some
phases. It still beats packing at five of the eight individual
phases with unchanged request priority. At 16 B/tick and eight
138-tick bursts, the resident route wins by at least 545 ticks
at each matched phase. The released-work screen charges 1,104
ticks by the 8,867-tick final deadline, against a 1,203-tick
margin. It charges 828 ticks by the 5,953-tick first deadline,
against 1,049 ticks. It certifies this tested release envelope.
At 10 B/tick with repeated 34-tick bursts the screen declines
to certify the final deadline. On SANA it excludes retention
from this certificate even with zero burst work because the
resident base cannot meet both DMA deadlines.

The addressed path is therefore viable in the modeled ConvNeXt
regime with the wider bridge and explicit nonpreemptive service
contract. A mean utilization figure or the 10 B/tick no-contention
crossover alone would overstate that regime. The stricter comparison
does not transfer a resident win to SANA with wide DMA. The experiment
uses finite phase samples, a declared periodic request envelope and
a single contended result port. It does not characterize arbitrary
arrival sequences, interference on both endpoints, power, or device time.

Reproduce with `python3 scripts/result_port_burst_contract.py --cohort gradient --output /tmp/gradient.json`,
and repeat with `gradient16` and `sana`. Results are stored in
[gradient.json](gradient.json), [gradient16.json](gradient16.json)
and [sana.json](sana.json). The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50620359304)
checked all three profiles. The source is
`snapshot/result-port-burst-contract-20261220`.
