# A resumable shared-port grant preserves a Wan intake deadline

The [fixed competing-job replay](../2026-12-20-wan-intake-competitor/README.md)
showed that a single request can increase the minimum live arena.
Can finer arbitration avoid this increase when the controller has
the same physical port, bandwidth and completion contract?

## Matched reference

Use the archived six-frame Wan direct and temporal Winograd F(2,3)
graphs with the same subframe arrivals, materialized FP32 feedback,
weight-ready model and RMSNorm readers. Use each route's published
uncontended first and final output times. The request reserves no
activation payload. Treat its 48 ticks of payload service as equivalent
to 1,536 bytes at the 32 B/tick ingress rate. Charge two setup ticks per
grant. Compare one contiguous 50-tick grant with two ordered 26-tick
grants carrying the same total payload. Adjacent grants are allowed.
The native graph cannot cross a compulsory input admission or
an active competing grant.

The request is released at tick 1,968 and due at tick 2,128 around
an intake, or released at 3,504 and due at 3,616 near the final
receiver. The compiler knows these windows in both variants. An
exact search in the finite model jointly chooses native dispatches
and grant starts. It keeps both native output deadlines and prices
the simultaneous working set, including capacity at dispatch
and intake. It replays every witness with the chosen reservations
fixed, checking the same input dates and numerical order. At a fixed
native state and number of grants completed, an earlier visit can
wait to reproduce any later choices. This lets the search retain
one arrival time per state. It charges one serialized service
timeline as in the source model, with no request coalescing or
additional port.

## Results

| Lowering and request window | First / last native output, ticks | Minimum with a contiguous grant | Minimum with two grants |
|---|---:|---:|---:|
| Direct, around intake | 1,612 / 3,532 | 5,632 B | 5,632 B |
| Winograd, around intake | 1,779 / 3,554 | 14,336 B | 12,800 B |
| Direct, final receiver | 1,612 / 3,532 | 4,096 B | 4,096 B |
| Winograd, final receiver | 1,779 / 3,554 | 12,800 B | 12,800 B |

Winograd keeps the original 12.5 KiB arena with grants at
[1968,1994) and [2096,2122). The compulsory intake occupies
[2048,2096). The subsequent plane dispatch can start at 2,122,
finish at 2,159 and still clear the next input admission at
2,176. A contiguous 50-tick grant cannot fit after that compulsory
intake and before 2,128. It must use at least 50 ticks before
the intake, where the model needs a different placement of native
work. The earliest legal joint orders fail the two native deadlines
or exceed capacity at 12,800, 13,312 and 13,824 B. They first
succeed at 14,336 B. The 1,536 B saving is one input portion
while keeping both native deadlines. At 16 KiB both versions meet
the same times in this window. For direct convolution, the competing
grant still raises the peak by 1,536 B over the uncontended case.

In the final-receiver control, the controller can issue the request
after the last native output in both lowerings. Splitting uses
two extra ticks to finish all work and leaves native times and
capacity unchanged.

## Setup and architecture

With 24 ticks of payload per grant, setup of eight ticks still
recovers the 12,800-byte witness. The second grant ends exactly
at 2,128. Setup of nine or sixteen ticks rules it out at that
capacity and those deadlines in the same model. This boundary is
specific to two equal payload installments. An unequal split or
a different request deadline has its own feasibility problem.

The candidate is a statically reservable, resumable transfer,
with state for an address and remaining bytes across an intake.
The comparison credits no new storage to that state. It gives
the payload and setup service limits a physical design would need
to satisfy. It also assumes a single competing stream, known
deadlines, ready weights and the source model's serialized native
service. Concurrent native stages, bank conflicts and measured
accelerator performance are outside the replay.

## Reproduction

The four initial cases are in
[hosted run 50662657377](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50662657377)
at `f096045501125fdb78f38da425c7f41fce028885`.
The [setup sensitivity](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50662804345)
uses tag `snapshot/wan-bounded-grants-20261220` at
`4ffbbfe733787bee915fbe836ac1707c2bd6b8b3`.
[Archived outputs](result.json.gz) include capacity checks,
run witnesses and input digests.

```sh
for route in direct winograd; do
    for phase in intake return; do
        python3 scripts/check_wan_bounded_grants.py --route "$route" --phase "$phase" --output "/tmp/wan-$route-$phase.json"
    done
done
python3 scripts/check_wan_bounded_grants.py --setup-sensitivity --output /tmp/wan-grant-setup.json
```
