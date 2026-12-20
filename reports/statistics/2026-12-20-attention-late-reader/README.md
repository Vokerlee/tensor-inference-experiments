# A second exact reader changes the attention prefetch condition

The [protected P/V prefetch](../2026-12-19-attention-prefetch-lead/README.md)
freed original BF16 probability words after their first effective
read. This replay keeps the two archived route pairs, their
certificates and their existing schedules as controls, and adds a
mandatory late consumer of one or both probability rows. It models
the delivery contract of a consumer such as a staged softmax
backward that needs the original probability row after the forward
value product. The second reader is an explicit fixture. No native
forward/backward timing or QK arrivals are inferred from the
post-softmax archive.

For each required row, the full original BF16 version stays live
after preparation for P/V, through the guard, and until the second
read. The late endpoint is ready after both P/V returns. Exact
delivery traverses the same preparation service at 128 B/tick, with
tail transfers additionally charged where applicable. Equal inputs
and the original certificates limit the numerical comparison to
the P/V cut. The second consumer receives the original bytes in
row order in every feasible path. This replay covers retention and
delivery up to its input and does not compute its downstream output.

## Predictions fixed before replay

- Keeping both rows through the late cut needs 4,116 B of source
  storage. At 4 KiB, releasing preparation slots or making the
  observer free cannot make either fixed path feasible.
- If only one row is pinned and there is sufficient V prefetch lead,
  readiness of the first **unpinned** preparation determines whether
  the incoming burst fits. The static and protected candidates get
  the same permission to put that row first.
- Providing 64 B in one enlarged arena or in a separately
  addressable tail location should restore capacity. Access service
  can change the best calendar even when the peak provision matches.

## Compared layouts

The unified layout expands the source arena from 4,096 to 4,160 B.
The split layout uses a pair of dedicated 32-byte tail regions and
a 4,096 B main arena. Its rule is fixed by logical row index before
input arrival. The final 16 BF16 words of each row land directly in
that row's tail region. The modeled ingress must support routing
those writes at the original rate using masked writes or equivalent
packet assembly. The script audits the maximum tail write burst.
Each forward preparation that accesses a tail transfers its 32-byte
line. The late reader streams the main span and separately transfers
the tail line for each pinned row. Tail read service uses 32 B/tick
or 4 B/tick and occupies the preparation sequence. The split
variant assumes independent tail writes at ingress and omits any
crossbar or single-bank conflicts with other tenants. Banks and
partition sizes are hypothetical, while the declared source
occupancy and bridge service are explicit.

Controls include fixed wide and fixed narrow calendars with the
same prefetch options, where the narrow time is a bound for inputs
certified to use that path. The guarded schedule must meet the best
fixed wide deadline upon refusal. A free-observer control moves
the decision to tick zero and still pays the same exact delivery
costs. The search compares the two supplied partitions and
keep/bypass choices, with no change to computation precision,
matrix rate, or archive tolerance.

## Results

The published one-reader witnesses are reproduced. Times below include the
late exact delivery when required. Values are model ticks from probability
ingress. Prefetch profiles move prefetch work before that origin.

| Case 21 source layout | Fixed wide | Fixed narrow if certified | Protected accepted / rejected |
| --- | ---: | ---: | --- |
| 4 KiB, one reader | 828 | 707 | 707 / 828 |
| 4 KiB, keep either one row | 845 | 724 | 724 / 845 |
| 4 KiB, keep both rows | Infeasible | Infeasible | Infeasible |
| 4,160 B unified, keep both | 862 | 741 | 741 / 862 |
| 4 KiB + 64 B tail, 32 B/tick, keep both | 863 | 743 | 743 / 863 |
| 4 KiB + 64 B tail, 4 B/tick, keep both | 889 | 781 | 781 / 889 |
| 4 KiB + 64 B tail, 32 B/tick, keep both, cold V | 964 | 844 | 844 / 964 |

At 4 KiB, pinning row 0 makes the protected schedule prepare row 1
first. Pinning row 1 restores the opposite order. Neither order can
release enough when both rows remain pinned. This applies to both
archived pairs, including the free-observer control.

The split version peaks at 4,052 B in the main arena and reserves
the full 64 B in the tail region. Its maximum incoming tail traffic
is 44 B in one tick. At 32 B/tick for tail reads, the split version
loses 2 ticks on acceptance and 1 on refusal to the equal-capacity
unified control in case 21. At 4 B/tick, it loses 40 and 27 ticks.
The stored count is the same at both speeds. The cold profile
restores a guarded schedule without requiring prefetch lead, at a
later completion time.

Case 12 still has incompatible early actions with the paid causal
observer in every feasible tested layout. A free decision permits
a protected pair at 869 / 983 with the unified 4,160 B, and
871 / 984 with the faster split tail. The split removes the
capacity obstacle while the timing of the selection remains a
separate condition. In case 21 the same shared prefix already
hides the paid observation in the feasible profiles.

Allow the compiler to retire a source word only after its last
physical reader. If both rows remain live, prefer a unified
enlargement where possible. Consider a separate small region when
the main arena is a hard limit and a suitable path already exists.
A placement change alone cannot make the measured observer
causal for case 12.

## Reproduction

[Hosted CPU run 50565872410](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50565872410)
produced [result.json](result.json) from the
[input snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/attention-late-reader-20261220).
Each profile includes both policies, static residents and explicit
schedule witnesses.

```sh
python3 scripts/compare_attention_late_reader.py --output /tmp/attention-late-reader.json
```
