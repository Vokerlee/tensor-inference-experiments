# Exact zero readers under shared QK/PV and value-port service

The [DINOv3 reader-support audit](../2026-12-20-attention-rank-reader-retention/README.md)
found entire value panels unused by four captured queries, but left
eager dense P/V at zero matrix cost. This replay takes the six
512-pixel first-block cases with exact zero support and one later
case with a reader on every panel. It uses the same FP32 panel sizes
and zero support. Dropping a panel preserves the earlier verified
dot-product reference for these four queries on the archive's dyadic
lattice. It does not infer a mask across unrecorded queries.

## Calendar

One matrix unit runs the entire QK segment and then switches to
P/V. The declared model charges four QK row issues per K128 panel,
at four ticks per issue, and one eight-tick context switch. The
global row statistics take two passes at 128 score lanes per tick
after the last QK issue, followed by ordered normalized-P packets.
Each P/V panel uses four issues per K64 and consumes the original
FP32 P and V. Its arguments share a 256 B/tick port. A V read
locks that port and the V read port jointly. Each argument
slot holds one full P/V panel until consumption. Compare one
and two slots, reserved equally for the fixed and dynamic
calendars. Shared score buffers are outside the measured V arena.

The V source offers successive FP32 panels at the 256 B/tick
intake rate. A paced schedule may never postpone an offered
write. An elastic producer may delay a write until a raw
slot frees. The elastic case assumes the producer can stall
before materializing another value panel. Compare a shared
V read/write port with one that can read independently of
landing. Charge the V arena from the start of each panel write
to its last argument read or certified retirement, plus four
FP32 result vectors. Keep every V write in both routes.
The late-QK control starts QK after the full V landing interval.
This is a fixed ready-time dependency, not a change to P or V.

The zero observer receives the already normalized P packet.
Grant its lane-level zero flag reduction alongside normal
emission and charge one extra vector control tick per packet.
Keep a two-byte retirement bitmap across the nine panels.
A skipped panel's storage can only retire after its value
write and its own zero gate complete. Audit that removing each
declared zero from the archive has the same issued history
until that zero gate. The observer uses FIFO and the fixed
control's choice of V credit window. On a shared paced port,
it leaves value reads behind the completed write stream while
still retiring certified zero panels during that stream.

The fixed menu has FIFO, critical- and drain-order execution,
a delayed-read choice under paced intake, and every fixed
credit window under elastic intake. Reject schedules that
stall a paced write. Compare the fastest legal fixed route
and, where feasible, its lowest-capacity schedule at the
observed dynamic completion deadline. The timing prices are
model parameters and use the QK, row reduction and ordered P/V
dependencies of the [earlier mass calendar](../2026-12-20-attention-mass-calendar/README.md).
They omit V projection, Q and K staging, the implementation
cost of the zero reduction and target-device clock behavior.

## Results

All observed zero-aware paced schedules preserve the original
source cadence. The table shows the two-argument-slot comparison.
The value-arena peak includes the accumulators and, on the
adaptive path, the retirement bitmap. Both sides reserve
69,632 B of argument staging. Ranges cover the six first-block
heads. The fixed path does not use a zero observation.

| V service and source order | Fixed finish | Zero-aware finish | Fixed value arena | Zero-aware value arena |
| --- | ---: | ---: | ---: | ---: |
| Shared port, paced, QK overlaps landing | 2,157 | 1,197–1,597 | 264,448 B | 66,562–133,378 B |
| Split ports, paced, QK overlaps landing | 1,357 | 1,037–1,192 | 100,608 B | 66,562 B |
| Shared port, elastic, QK overlaps landing | 2,104 | 1,165–1,576 | 66,560 B | 66,562 B |
| Shared port, paced, QK after landing | 2,386 | 1,434–1,837 | 264,448 B | 264,450 B |

At the shared port, continuous writes prevent early fixed V
reads without stalling the source. When QK can start during
landing, the first observed P packet is ready at tick 214
and landing ends at tick 1,029. Exact zero flags can therefore
retire storage even while reads are blocked. A second argument
slot reduces P/V completion in both schedules and preserves
the capacity advantage. Giving separate landing and read
ports reduces the fixed capacity cost. Giving a stalling
producer a two-panel window eliminates the capacity advantage
for these same zero sets, even though skipping zero products
still saves service.

In the late-QK control, the first support flag is only available
at tick 1,243. Every value panel is already live at the peak.
It remains possible to omit zero work after the peak, so the
timing advantage alone cannot justify a smaller V arena.
The later-block control, whose queries cover every panel, takes
the same time or one tick longer and consumes the extra two
bitmap bytes. Both controls use identical matrix and port
pricing and the same original operands.

The portable condition to test is whether a supported reduction
can retire input storage during a **forced waiting interval**
before the fixed eager route can consume it. Data availability
and the physical cause of waiting both matter. The present
evidence comes from a sampled FP32 receiver and controlled V/QK
phases. It supports a conditional architecture choice under
that contract. Native first-block V/QK scheduling, a guarantee
for every query using each cached V panel, and rounding of
a hardware lowering remain open.

## Reproduction

[Hosted replay 50690823374](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50690823374)
produced [result.json](result.json) using Python 3.12.16.
The result records both staging profiles, the matched fixed
controls and the archive digest.

```sh
python3 scripts/check_attention_shared_zero_release.py --output /tmp/result.json
```
