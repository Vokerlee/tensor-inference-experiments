# Bank service determines when Wan can use a ready activation prefix

[The serial subframe replay](../2026-12-20-wan-subframe-last-read/README.md)
found an advantage for partial dispatch only when the producer had
gaps between writes. [SANA QKV](../2026-12-20-sana-qkv-prefix-issue/README.md)
separated the residence of a weight group from readiness of the first K128
operand. This comparison tests the same distinction for convolution
activations, where the direct contribution reads one frame and each
Winograd plane reads the matching portions from two frames.

## Comparison

The six archived frame sequences and their BF16 payload hashes match the
serial replay. Each frame arrives in three ordered 1,536 B writes, with
640 ticks between frame starts. Both controls use identical arithmetic,
ready streamed weights, 32 B/tick ingress, 128 B/tick activation reads
and 256 B/tick FP32 result service. A dispatch reads its sources first,
then performs the existing arithmetic and exact FP32 feedback.
Arithmetic and result service of a started dispatch can overlap writes to
the activation arena. The shared-bank mode forbids overlapping the source
read with any write. The independent-port mode permits that overlap
at the same capacity and bandwidth. This treats the shared banks as
fully conflicting. A partial bank mapping needs its own schedule and
the cost of obtaining independent access is outside this model.

For each mode, optimize two static programs. The first dispatches whole
frames or paired whole frames. The second may dispatch ordered matching
portions and pays for exact FP32 feedback between dispatches. Both wait
for the original inverse and vector receiver dependencies. The finite
search admits each incoming portion at its prescribed time and charges
its physical reservation before releasing operands on a coincident tick.
A source portion remains live through completion of its last dispatch.
Choices include waiting for a write to finish, dispatching any contiguous
ready portion, and keeping a whole dispatch. For a fixed dispatch an
earlier legal finish dominates later finishes, since completed readers
only reduce the subsequent reservations. Writes and reads cannot preempt
a contiguous source read in this test.

## Results

Take the earliest finish at 16 KiB and the minimum feasible capacity
over the same finite dispatch menu. Each cell gives
**ticks at 16 KiB / minimum KiB**.

| Path | Ingress | Shared banks, whole | Shared banks, portions | Independent ports, whole | Independent ports, portions |
| --- | --- | ---: | ---: | ---: | ---: |
| Direct | Continuous | 3,408 / 6.5 | 3,408 / 6.5 | 3,408 / 6.5 | 3,372 / 6.5 |
| Winograd | Continuous | 3,458 / 15.5 | 3,458 / 15.5 | 3,458 / 15.5 | 3,394 / 14 |
| Direct | Paced | 3,568 / 6.5 | 3,532 / 4 | 3,568 / 6.5 | 3,532 / 4 |
| Winograd | Paced | 3,618 / 15.5 | 3,554 / 12.5 | 3,618 / 15.5 | 3,554 / 12.5 |

On the continuous trace, independent access changes the best exact
schedule only when the consumer can use an early prefix. At equal
16 KiB, the direct latency falls by 36 ticks and the Winograd latency
by 64. Both consume more FP32 feedback traffic. At 14 KiB, Winograd
with independent reads finishes in 3,394 ticks and the continuous
shared-bank raw plans are infeasible. At 12 KiB, even the independent
reads leave continuous Winograd infeasible. Winning on capacity
depends on the sibling frame's last reader and on how long plane
outputs and inverse intermediates occupy the arena. Overlapping
reads with writes changes only the source-service constraint.

At the paced cadence, independent access adds no benefit to the
optimized shared-bank plans in the tested budget. If the producer
can run continuously and there is sufficient storage, the continuous
shared-bank programs already finish sooner than the paced split
programs. A device decision needs the cost of independent service,
physical placement, other users of the result path and the share of
end-to-end latency affected by this convolution cut. These are model
ticks from static scheduling with unchanged per-route arithmetic and
no device timing or measured energy.

## Reproduction

[Model calendars, archive hashes and capacity witnesses](result.json.gz)
from [hosted CPU run 50599401858](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50599401858).
Tested source snapshot `snapshot/wan-port-readiness-20261220`.

```sh
python3 scripts/wan_port_separated_readiness.py --output /tmp/wan-port-readiness.json
```
