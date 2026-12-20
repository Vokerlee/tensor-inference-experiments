# The SANA output projection with several live accumulators

The [ConvNeXt full-panel replay](../2026-12-20-convnext-full-panel-feedback/README.md)
removed a storage gap by returning the final FP32 output to a slot retired
by its last reload. The [SANA attention/output replay](../2026-12-20-sana-attention-output/README.md)
has nine output panels and benefits from early K128 dispatch in one DMA
profile. This transfer tests which feedback storage can be reused when
several panels wait for the remaining heads of the same tile.

## Frozen graph and controls

Reproduce the published QKV calendar hashes and all five output times
for the original split projection schedules. Preserve the same prepared
operands, one matrix context, shared ports, exact raw skip rereads,
ascending K and final bias/gate/addition. Match the first QKV tile, first
complete attention tile, first projected tile, raw export and final
projected result. The strongest existing whole-K and fenced controls
remain eligible. The first early cohort has 64 rows. A full N128 state
requires 32,768 B. All nine states remain live between the penultimate
and final K passes in the original early order. A last reload releases
one state before the final return. Put the first finished panel at the
high end so its address can also serve the later final returns. Each
next return waits for both its own reload and the preceding panel's
drain. A static interval audit checks that it cannot touch any
unconsumed state. The original FP32 timeline is preserved exactly.

Compare a hypothetical half-width record occupying 16,384 B per
64-row panel. The final FP32 return grows into reserved tail space
after the first reload and later returns use the same address.
Keep the BF16 output staging disjoint. Both format variants retain
the same matrix, attention and residual operations in the calendar.
The half-width comparison grants either free conversion, or one
vector tick per row per encode or decode using the available scratch
lanes. Re-run the scheduling priorities. For the ideal variant, also
lock all physical service orders to the corresponding exact replay.
Verify the old timeline from those orders, recompute times with the
shorter requests, and check dependencies, named ports and leases
for the new timeline.

Give the exact compiler three additional choices. It may dispatch
1, 3 or 6 of the output panels early, then wait for the complete
attention result before producing the remaining panels. The model
charges repeated weight loads only for early panels, with a second
load for the following cohorts. A 192 KiB cap tests the available
*early projection workspace*. It does not impose that capacity on
the entire result SRAM. It is an illustrative quota within that
arena. Compare all variants to the same frozen output deadlines.

## Results

The all-nine early workspace is **336 KiB** for separate FP32,
**304 KiB** with exact last-read reuse, and **176 KiB** in the
half-width counterfactual. The exact early subset plans need 48,
112 and 208 KiB for 1, 3 and 6 panels, respectively.

With DMA at 32 B/tick, the published fenced control remains best
under its original deadlines, at 4,083,199 modeled ticks to the
projected residual. Narrowing the early plan saves 9,216 ticks of
result-port service for feedback writes and reloads. That changes
neither its first complete attention tile nor its final completion
in the fixed-order replay. Paying vector conversion makes the
selected reclaimed early plan 1,024 ticks later.

With DMA at 256 B/tick and backed QKV inputs, the relevant exact
early plan exports raw at 495,324 and completes its first QKV,
first attention, first projected and final projected outputs at
1,047,069, 1,547,697, 1,555,361 and 1,895,009 ticks. The free
half-width plan matches all five times when it inherits the exact
port order. Re-running the list scheduler alone misses this witness.
The modeled result address high-water mark declines from 613,120 B
to 482,048 B. At the 192 KiB early-workspace cap, none of the tested
exact routes meets all protected times. For example, the exact
three-panel early route meets the first QKV and raw deadlines, but
delivers its first projected tile at 1,795,361 ticks. The half-width
route with paid vector conversion also misses the deadlines. Its best
tested backed nine-panel K128 schedule finishes at 1,898,593 ticks
and delays the first complete attention tile by 3,584 ticks.

The verified opportunity is smaller reservation at unchanged deadlines
under free conversion and a particular cap. The tested codec placement
on the shared vector path does not realize it. The statements concern
the compared orders and address layouts. The output projection has no
measured half-width accuracy here. The earlier SANA FC2 arithmetic test
covers another GEMM, so its numerical contract cannot authorize this
change. The replay measures modeled service through the attention
residual, with no inference-quality or device-timing result.

## Reproduction

```sh
python3 scripts/check_sana_output_feedback_lease.py --ports narrow --output /tmp/narrow.json
python3 scripts/check_sana_output_feedback_lease.py --ports wide --output /tmp/wide.json
```

[Hosted run 50676092709](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50676092709)
at [snapshot/sana-output-feedback-lease-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sana-output-feedback-lease-20261220)
produced the [narrow](narrow.json.gz) and [wide](wide.json.gz) calendars.
The records retain protected selections, modeled service and input hashes.
