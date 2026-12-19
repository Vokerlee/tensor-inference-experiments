# The captured SANA receiver on a shared matrix path

The [ordered-consumer control](../2026-12-20-sana-ordered-consumer/README.md)
found a layout switch above 1,614 ticks per row at narrow DMA. Its
consumer could compute independently of the producer and had unlimited
staging in the crossover calculation. This replay identifies the next
actual receiver and tests a concrete shared-matrix mapping.

The [checkpoint configuration](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers/blob/aa76e7f4f4928f378716b6716a2130fba3caf5b1/transformer/config.json)
hash matches the [archive of the installed model](../2026-12-02-sana-causal-projection-risk/README.md).
The [installed block](../2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202/installed_sana_transformer.py)
applies LayerNorm and timestep modulation before the next block's
self-attention. The [pinned attention processor](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/attention_processor.py)
projects 1,024 rows of width 1,152 into Q, K and V. It normalizes Q and K
across heads, applies ReLU and produces a head-wise sequence reduction of
the padded values with K. The actual head geometry is 36 by 32.
The score tensor is 36 by 33 by 32 and requires all K/V rows.
The priced cut is the availability of the normalized, activated Q/K
operands and V for this reduction. The score contraction and its
FP32 accumulation are beyond the timed cut.

## Declared mapping

Both policies retain the raw residual for the next skip. They price
reading or gathering whole rows, LayerNorm and modulation service,
raw backing when upstream does not already have it, and writing
normalized rows to backing. The eager version normalizes as rows
become readable, with a credit returned after the normalized row
write. The phased version spills raw first and rereads it for
normalization after producer completion. A stage row holds 2,304 B
and is charged against the same 2 MiB result-memory limit. The
vector cost is a scenario assumption of five N128 passes plus four
scalar ticks per row. The original matrix, result and DMA graphs
are reproduced before adding this bridge.

The static QKV tail uses the same matrix engine after its producer
phase. An M128 activation tile and up to six N128 panels of weights
fit together in the 2 MiB argument store. The weight-major plan
loads each set of RHS tiles once, rereads normalized rows in five
groups, programs weights at the same modeled rate as the producer,
returns FP32 tiles and casts QKV to BF16. It charges Q/K postprocessing
and backing for the FP32 operands delivered to the reduction.
This is a serialized feasible tail model with an explicit argument
reservation. It does not share the producer's matrix context while
the producer is live. It is not a trace of a deployed SANA inference.

## Shared-port comparison

The fastest tested bridge uses eager normalization for each layout.
The serialized tail costs 1,943,552 ticks at 32 B/tick or 822,656 at
256 B/tick. The narrow value is 1,898 ticks per row averaged over the
cohort, above the preceding independent consumer's crossover.
The layout order from that independent control does not transfer.

| Shared DMA | K windows | Complete K | Weight stationary and row reassembly |
| ---: | ---: | ---: | ---: |
| 32 B/tick | 3,151,880 | 3,887,491 | 3,808,504 |
| 256 B/tick | 1,387,113 | 1,318,062 | 1,513,330 |

At 32 B/tick, the fastest tested K-window bridge uses 128 stage slots and
reserves 2,017 KiB of result memory in total. The complete-K bridge
uses 16 slots and reserves 357 KiB. At 256 B/tick, the fastest complete-K
bridge uses two slots and reserves 325.5 KiB. For the winning layout at
each rate, the eager bridge improves on the tested strict bridge by
135,667 and 44,852 ticks, respectively. Their common tail and ordered
control use the same normalized source and output formats.

A separate lower bound allows arbitrary overlap but holds the **byte
inventory** of the original layout, bridge exports and the declared
QKV/QK mapping fixed. At 32 B/tick, serving complete K's bytes alone
takes 3,221,504 ticks, whereas the realized K-window schedule takes
3,151,880. Moving unchanged requests cannot remove this gap. At
least 2,227,968 bytes must be removed from the complete-K inventory
to match the witness at that bandwidth. That is slightly less than a
single 2,359,296 B pass over the normalized tensor. Avoiding such a pass
makes the lower bound inconclusive and still requires a feasible
same-resource schedule. The weight-stationary alternative is not
separated by this bound. A different tile, reduced-traffic mapping,
or earlier K/V reduction changes the comparison.

These results compare the same declared data and receiver operations
under fixed arithmetic and shared resources. No native numerical
outputs are regenerated. The result uses one captured geometry,
modeled issue timing, an explicit scalar latency for LayerNorm, and a
particular backing policy. The costs are confined to the stated
operand-readiness cut and do not determine actual device or complete
attention timing.

## Reproduction

```sh
python3 scripts/sana_native_receiver.py --output /tmp/sana-native-receiver.json
```

[Hosted validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50552849038),
[complete calendars and bounds](result.json), and [pinned configuration](transformer-config.json).
