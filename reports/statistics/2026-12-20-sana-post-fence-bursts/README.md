# Frozen SANA placement under competing result-port requests

The [post-fence placement](../2026-12-20-sana-post-fence-placement/README.md)
selected six QKV tiles from a tested menu. This check chooses them
from the declared traversal before running the timing replay. The
argument tile survives across a group boundary when the next group
reverses and starts at that same tile. Consequently the six interior
tiles need five loads each and the two edge tiles need three. For
each tile, rank the nominal service saving as its load count times
the difference between a backed and a local load, minus the initial
fill. Keep at most the six positive-scoring tiles that fit the
post-fence result area. This selects tiles 1 through 6 at both narrow
DMA profiles. It uses no observed tensor values or request phase.
The score ranks addresses. It omits overlap and cannot certify a
first-output deadline by itself.

Reuse the [archived burst contract](../2026-12-20-result-port-burst-contract/README.md)
with eight equal nonpreemptive requests, eight sampled initial phases
and a period of 356,879 ticks for these narrow-DMA calendars. Each
native resource order is frozen after reproducing the completion
hashes. The placement is compared with backed input and the available
published retained-input controls. As in the original comparison,
test request priority and three fixed reservation offsets. Choose an
arbitration policy before the phase is known. Every initial QKV
completion and raw skip is protected against the request-priority
backed run for the same phase. The maximum wait allowed to a
background request is 9,216 ticks at the 256 B/tick move link and
10,368 at 64 B/tick with serialized fill. Those limits cover one
longest native result grant in the respective menu. Under identical
arbitration on the backed and post-fence placements, the raw skip
times are identical in all tested phases.

| Move B/tick | Request ticks | Best protected old placement, worst final | Post-fence placement, worst final when protected |
| ---: | ---: | ---: | ---: |
| 256 | 0 | 2,851,642 | 2,676,091 |
| 256 | 11,152 | 2,900,627 | 2,727,851 |
| 256 | 22,304 | 2,973,219 | 2,811,454 |
| 256 | 44,609 | 3,134,827 | 2,952,955 |
| 64 | 0 | 2,852,695 | 2,786,683 |
| 64 | 11,152 | 2,900,978 | 2,834,925 |
| 64 | 22,304 | 2,974,038 | 2,917,184 |
| 64 | 44,609 | 3,134,827 | No protected candidate |

All times are model ticks. At the highest burst size and 256 B/tick
move, request priority preserves both outputs and improves final time
by at least 130,048 ticks in each phase relative to the paired
request-priority backed run. Immediate reservation also preserves
the outputs under that comparison. At 64 B/tick and the same burst
envelope, request priority still beats the paired backed final time
in all eight phases. However phase index 2 delays first complete
row-zero QKV from 2,430,777 to 2,433,465 ticks. Immediate reservation
does not restore the deadline. None of the four fixed policies
protects the first output in all phases, so the protected menu
chooses the previous retained-input plan.

Against the unloaded backed deadlines, the most sensitive single
cache fill or local load has 139,776 ticks of slack at 256 B/tick
move and 46,464 at 64 B/tick. The first QKV endpoint limits both
values. The slower placement loses protection under repeated 44,609
tick requests even though one such request fits its isolated margin.
The original absolute released-work screen certifies the fast
placement's first and final deadlines at 11,152 ticks per request,
but gives no additional skip certificate because the unloaded
skip time equals the backed time. The matched phase replay uses the
shared prefix and compares both outcomes under load. It provides
evidence for the stated phase samples and fixed native orders.

## Reproduction

Run at the [verified source snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sana-post-fence-bursts-20261220).

```sh
python3 scripts/check_sana_post_fence_bursts.py --bridge 256 --output /tmp/sana-burst256.json
python3 scripts/check_sana_post_fence_bursts.py --bridge 64 --output /tmp/sana-burst64.json
```

[Hosted run 50670051412](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50670051412)
produced the [256 B/tick](bridge256.json.gz) and [64 B/tick](bridge64.json.gz)
results, including all contenders and phase-level endpoints.
