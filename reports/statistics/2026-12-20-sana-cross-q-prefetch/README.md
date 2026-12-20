# Cross-attention query prefetch during the SANA output projection

The [local converter versus exact spill comparison](../2026-12-20-sana-output-port-codec/README.md)
left two schedules with the same five output deadlines at wide DMA.
Exact alternating spill uses 2 MiB more DMA service. This transfer
asks whether the difference matters for the next consumer's weights.

## Dependent operation and issued work

The [captured block source](../2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202/installed_sana_transformer.py)
feeds the gated self-attention residual into cross-attention.
The [model geometry](../../../models/sana-sprint-06b/geometry-2026-11-23.json)
records its query projection shape as 1,024 × 1,152 by
1,152 × 1,152. Give its compiler the first five K128 weight
blocks for one N128 output panel. This is 163,840 B of
BF16 weights. These weights are already in backing. Their
ready time for this prefetch is the release of QKV's argument
allocation, and their due time is the first fully projected
self-attention residual tile. The due time is a modeled
prefetch contract. This test ends at weight readiness and
does not schedule the cross-attention GEMM itself.

Reserve the last 160 KiB of the same 2 MiB argument arena
and check that the active attention and projection regions
end below it. The counted predecessor graph does not reuse
that range before the two-port transfer completes. Each
request uses both the DMA and the argument port at 256 B/tick.
Compare five independently admissible 32 KiB bursts with
one indivisible 160 KiB burst. Both use the same physical
bytes and fixed destination addresses.

Freeze each eligible original placement and port order.
An eligible plan obeys the 192 KiB early projection quota and
all five original deadlines. Find the first or last jointly
idle intervals that can hold the prefetch. Rebuild the
augmented DAG with its reserved port orders and nonpreemptive
bursts, verify all old completion times, then audit the
argument range and the new deadline. On a fixed trace,
packing equal requests greedily from the start gives the
earliest completion, and greedily from the end gives the
latest common release in the idle windows. No claim is made
about optimality over arbitrary retiming of the foreground.

## Results

Both schedules release the argument space at 1,209,021 and set the
prefetch deadline at 1,555,361 model ticks. Two original dispatch
policies meet all endpoints for each representation and give the
same prefetch result.

| Eligible route | Jointly idle ticks before the due time | Longest joint idle window | Five-burst completion | Latest common release for five bursts |
| --- | ---: | ---: | ---: | ---: |
| Exact alternating FP32 spill | 127,940 | 320 | 1,214,461 | 1,552,033 |
| Port-side conversion | 128,452 | 320 | 1,214,461 | 1,552,033 |

Both admit the same five earliest burst starts and the same five
latest starts. The augmented trace reproduces every old task's
completion tick. The five loads leave 340,900 ticks before the
declared prefetch deadline. A single 160 KiB nonpreemptive request
needs 640 consecutive ticks on both ports, so it fits neither
recorded order. The per-request footprint, port rates and accounting
match in the tiled and monolithic comparisons, with no extra setup
latency assigned to individual bursts.

The extra 2 MiB of shared-DMA traffic in the exact route reduces
total common idle time before this consumer by only 512 ticks.
It does not constrain the tested weight prefetch. The prefetch may
be scheduled statically with no signal from the incoming values.
This supports retaining the exact spill route for this client.
A demand that becomes ready later or needs its own contiguous
transfer window would require separate evidence. Arithmetic
accuracy, the rest of the cross-attention projection, external DMA
clients and heterogeneous port rates are outside the replay.

## Reproduction

```sh
python3 scripts/check_sana_cross_q_prefetch.py --output /tmp/result.json
```

[Hosted run 50677200273](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50677200273)
at [snapshot/sana-cross-q-prefetch-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sana-cross-q-prefetch-20261220)
produced the [checked windows and endpoints](result.json).
