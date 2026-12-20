# The decision deadline for a P/V observer on the incoming stream

The [certified static comparison](../2026-12-20-attention-static-guards/README.md)
found an attention P/V case in which a full scan delays refusal
beyond the fastest common static deadline. We ask how early a
certificate must arrive, then check whether the archived moment
certificate can be formed from values available by that tick.

## Fixed comparison

Keep the common exact BF16 reader of the two probability rows,
the matched resident-panel choices, and the original P/V issue,
return and ingress rates. The accept input is case 18 and
the rejection control is case 21 at divisor 128. Their first
probability row is identical. The rejection route must meet the
same-head common static finish of 741 modeled ticks in the
unified arena and 742 in the separate-tail layout. The accepted
route must be strictly faster.

Recheck the earlier subset, then use every pair of certified
per-row partitions for case 18 that fails the shared certificate
on case 21. For refusal, include every equally fast archived
shared or case-21-specialized plan and its initial panel. Case
21 has no faster independently certified plan. Prune with a
necessary bound on link work and with independent completion.
An exact common-prefix solver searches the last allowed
observation tick. Repeat after holding 16 or 32 B out of the
source arena for persistent observation state. This is a
capacity test, without an assertion that the whole reduction
pipeline fits those bytes.

## Timing result

Only one accepted partition pair retains a strict gain under
the matched refusal deadline. For both layouts it can use a
signal at tick **36**. Tick 37 is too late within the finite
recipe menu. The protected pair reaches 608/741 ticks in the
unified setting and 609/742 in the separate-tail setting.
Reserving 16 or 32 B leaves this boundary unchanged.

| Observer control | 16 values/tick | 32 values/tick | 64 values/tick | 128 values/tick |
| --- | ---: | ---: | ---: | ---: |
| Grant the packet scale at ingress, observe direct spans only | 118 | 62 | 34 | 34 |
| Grant the packet scale at ingress, observe all values | 130 | 66 | 34 | 34 |
| Learn the scale after the last word of each direct packet, then stream residuals | 125 | 69 | 41 | 36 |

The latest needed source values arrive at tick 33. The ingress
controls assume a reduction unit that can accept the stated number
of values per tick in the original order. The post-scale control
must get each packet's BF16 words back from the retained data and
feeds only its residuals to that unit. The table gives lane-service
bounds. It does not pay for an additional read port, a final
square root, a comparison or control propagation. Consequently
the 128-lane post-scale setting has zero remaining ticks even
under its optimistic model. At the native ingress rate of 64
values per tick, scale-at-completion is already five ticks
late. A scale known at ingress would allow only two more
ticks after that modeled lane service.

## Numerical check

Recompute the coarse moment bound for the surviving path from
the archived BF16 probabilities and compiled V metadata.
Use the incoming row's BF16 mass to lower-bound the original
source mass in the tolerance. For normal BF16 words, multiplying
by 255/256 and rounding down supplies that lower bound.
Smaller words contribute zero. This uses all incoming values
through the final arrival and does not assume that the full raw
mass is known beforehand.

The same bound accepts both rows in case 18 and rejects the
second row in case 21. For the distinct rows, the moment bound
is respectively 97.59% and 110.45% of the conservative budget.
The observer falls back to BF16 when this upper bound
exceeds the conservative budget.
The archive's exact per-packet residual mass and sum of squares
reach 33 signed bits and 63 unsigned bits. These are sample
sizes, not a complete hardware state or arithmetic contract.

The decision window depends on when the scale is available. For this recipe menu, an
observer running at ingress speed with the original
scale-at-completion dependency cannot protect the matched
refusal deadline. An earlier scale or a different computation
of the certificate must supply the missing time. The test
keeps V summaries available as in the parent and does not
claim a measured P/V or softmax implementation.

Run `python3 scripts/verify_attention_ingress_deadline.py --layout unified --output /tmp/unified.json`
and repeat with `split`. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50625010207)
produced [unified.json](unified.json) and [split.json](split.json)
from `snapshot/attention-ingress-deadline-20261220`.
