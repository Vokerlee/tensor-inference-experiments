# A shared physical prefix for two Wan continuations

The [compulsory-work screen](../2026-12-20-wan-prefix-work-bound/README.md)
finds exact logical prefixes that meet both suffix deadlines in
a Wan temporal Winograd cut. It counts bytes and serialized
operations. Two independently addressable continuations can
still need different locations for a frame written before the
input reveals which continuation applies. This test extends
that check to contiguous addresses and preserves the exact
arithmetic, original arrival times, frame sizes and capacities.

Every pair grants disclosure of the remaining frame sizes at
the first different intake. The three pairs at each of 16 KiB
and 12 KiB share one, two or three initial frame sizes. For each
logically viable state, recover one earliest prefix trace and
one deadline-feasible suffix per input. The prefix is literally
the same list of operations and timing in both. The chosen suffix
is a deterministic representative from the logical continuation
search. The two targets remain the independent optimal modeled
completion ticks from the earlier work.

The contiguous allocator charges the established scratch region,
raw and result alignment, packed alignment, and each object's
lifetime. It includes packed destinations while their raw sources
are still live. The independent control may allocate both traces
separately. The joint check binds all objects born before
disclosure to the same addresses and combines the interference
constraints from both traces. Each later object belongs to its
own continuation. Each contiguous search has a 2,000-node quota, so it can leave
a trace unresolved.
Two first-fit controls instead issue addresses at birth based
only on which locations are free then. One places all objects
upwards, and the other places raw frames upwards and smaller
objects downwards. Neither sees the suffix.
Its first address conflicts identify when a simple runtime address
rule falls short of a feasible offline program.

As a strong static comparator, enumerate a single per-frame
mode sequence compatible with both inputs, from raw, packed and
backing modes. Give the comparator independently optimized
operation order in each input and omit contiguous addressing.
Minimize the largest excess over either ideal deadline, then
the sum of both excesses. The all-backed sequence supplies an
achievable maximum-excess horizon. The search clips exact lower-bound passes at 150,000
mode-augmented states. If it reaches the cap it keeps the
last established lower bound and the best known fixed sequence.
The full six-span static placement and all-backed mode sequence
supply candidate upper bounds in the same logical model.

## Results

Each common logical state contributes one pair of traces.

| Arena / read port | Common frames | Logical states meeting both deadlines | Joint physical witnesses | Joint search unresolved | Best fixed-mode worst excess |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 KiB / 128 B/tick | 1 | 2 | 2 | 0 | 2 ticks |
| 12 KiB / 128 B/tick | 2 | 3 | 3 | 0 | 2 ticks |
| 12 KiB / 128 B/tick | 3 | 14 | 14 | 0 | 2 ticks |
| 16 KiB / 32 B/tick | 1 | 2 | 2 | 0 | 65–556 ticks |
| 16 KiB / 32 B/tick | 2 | 1 | 1 | 0 | 65–556 ticks |
| 16 KiB / 32 B/tick | 3 | 3 | 2 | 1 | 276 ticks |

Independent placement succeeds for every selected trace pair.
The unresolved joint 16 KiB pair reaches the node limit and
does not establish an incompatibility. Both first-fit rules fail
on every selected 16 KiB pair. At 12 KiB with three common
frames, either first-fit rule places 11 of the 14 pairs and
a compiled assignment places the remaining three. First-fit
failures therefore do not establish that a shared prefix is
unimplementable.

In the 12 KiB cases the joint witnesses attain 3,445 and 3,448
ticks. The best common fixed mode sequence attains 3,445 and
3,450 even with free address choice and independent ordering.
In the 16 KiB case with three common frames, joint physical
witnesses attain 4,592 and 4,868 ticks, while the best common
fixed mode sequence takes 4,868 in both worlds. The 276-tick
difference concerns the faster input in this pair. It presumes
the granted disclosure and uses no measured observer cost.

The only selected 16 KiB prefix with two common frames takes
a different intake action at the first differing frame. One
trace lands it raw, and the other backs it on arrival. The
paired program therefore cannot postpone this particular
decision until after the frame is stored. Both selected
witnesses in the three-common-frame case agree on the
immediate intake action. The remaining observation latency
and exact fallback deadline still require a timed check.

These physically addressed witnesses cover the selected
representative suffix paths.
The comparison uses a lossless representation choice and
certifies the location of live state under an optimistic
reveal. It does not show that a real packed-size observer can
meet the decision deadline.

Run `python3 scripts/verify_wan_common_physical_prefix.py --read-port 128 --output /tmp/port-128.json`
and repeat with `32`. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50623092583)
produced [port-128.json](port-128.json) and [port-32.json](port-32.json)
from `snapshot/wan-common-physical-prefix-20261220`.
