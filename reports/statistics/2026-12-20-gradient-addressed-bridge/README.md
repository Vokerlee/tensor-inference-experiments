# A bidirectional BF16 move with both SRAM endpoints reserved

The [staged gradient transport replay](../2026-12-20-gradient-spill-transport/README.md)
prices local transport and its endpoints. The
[argument handoff replay](../2026-12-20-gradient-argument-handoff/README.md)
also lets the retention reader use a completed FC2 argument copy.
This trial tests a direct transfer which can occupy both SRAM ports
in the same issue. It keeps staged transport as an archived timing
reference and compares against exact packing and DMA backing.

## Address and service contract

Both BF16 inputs come from the parent, including the independent
derived GRN block. Use the same exact late-gradient operand,
activation budget, K-major resident routes, one or two original
landing slots and two FC2 argument leases. Retain all tested raw
packet selections and the original dispatch priorities. Reproduce
the selected staged calendars and the strongest tested packing
and DMA controls at 4 B/tick DMA, including their completion hashes.
The latter controls keep their previously used native memory paths.

The 2 MiB result arena has distinct aligned ranges for the transient
FC2 feedback, final FC2 outputs, gradient outputs and retained BF16
packets. A displaced packet is written once into its own aligned
512 B location and read from that address after the existing
gradient barrier. The gradient K128 destination reuses its argument
addresses only after the previous issue. The producer's direct
alternative copies from a live activation slot after the FC2
argument has been captured. Its relay alternative first uses the
existing charged argument capture and copies from the leased relay
slot. The source slot stays live through the last copy beat. All
native result accesses and all retained packets span the eight
32-byte banks. Their whole-request port reservations conservatively
exclude other access to any of those banks during a move.

A bidirectional copy reserves its source endpoint, result endpoint
and one shared move lane together. Charge the duration at the
slowest of those three rates. The late move lands directly in the
gradient operand, keeping the logical write and its dependency
without an additional write service. The address and lease audits
record the correspondence of spill and reload, distinct result
ranges and the read-before-reuse conditions. Whole-move exclusion
is a static conservative schedule at the declared effective link
rate. The model assumes a lane can drive both endpoints in the
same transaction and preserves the native read and write service
rates. It grants no external fabric clients or forward-to-backward
execution time.

## Completion through the gradient result

Both inputs give the same times. The packed and DMA columns use the
fastest archived two-lease plans, re-executed with the revised
calendar. The table gives model ticks from the post-statistic
producer to the final gradient result.

| Result port, B/tick | Effective move width, B/tick | Addressed BF16 move | Exact packing | DMA-backed raw |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 8 | 9,398 | 8,868 | 11,372 |
| 256 | 9 | 9,013 | 8,868 | 11,372 |
| 256 | 10 | 8,738 | 8,868 | 11,372 |
| 256 | 16 | 7,664 | 8,868 | 11,372 |
| 256 | 64 | 6,478 | 8,868 | 11,372 |
| 32 | 64 | 22,306 | 21,632 | 21,766 |

With wide result service the smallest winning integer width among
9–16 B/tick is 10 B/tick. The width is an effective service bound
for a whole move within the declared arbiter. The result does not
infer a guarantee from the average load of a shared fabric. At 8
B/tick the addressed route produces its first gradient result 115
ticks earlier than packing and completes the whole gradient 530
ticks later. At 16 B/tick it advances those deadlines by 1,049
and 1,204 ticks respectively. At 64 B/tick it saves 2,390 final
ticks, or 27.0%, against the strongest tested packing witness.
With the wide port, the relayed route beats the activation-source
copy whenever the effective move width is 8 B/tick or faster in this
menu. The explicit local capture uses the narrower activation
port. Both release only after the new destination is stored.

The winning addressed route reserves 58,368 B in the 58,584 B
activation arena and 457,728 B of result SRAM, including 15,360 B
held for the late operand. It has a 512 B argument relay lease
inside the existing argument capacity. A shared move lane is an
assumed hardware feature. The address and port checks show what
service suffices under the model. At 32 B/tick, the raw result
port alone must serve at least 21,696 ticks in the fastest tested
move profile, against 21,632 for the entire packed calendar.
That excludes a win in final time without changing that bottleneck.

The two operands test the same modeled FC2/gradient geometry.
There is no native backward or device-run verification. The
calendars compare the modeled cut and preserve the original
BF16 gradient operand and FP32 accumulation order.

## Reproduction

```sh
python3 scripts/gradient_addressed_bridge.py --cohort primary --output primary.json
python3 scripts/gradient_addressed_bridge.py --cohort independent --output independent.json
```

[Results](result.json.gz) include both result deadlines, addressed
reservations and the service on each endpoint. The
[hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50615080167)
used source snapshot `snapshot/gradient-addressed-bridge-20261220`.
