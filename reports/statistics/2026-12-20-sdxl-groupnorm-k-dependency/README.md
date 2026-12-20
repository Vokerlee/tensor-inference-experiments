# Which normalization groups must a convolution wait for?

The [SDXL barrier allocation](../2026-12-20-sdxl-barrier-allocation/README.md)
commits retained shortcut data until the second spatial GroupNorm.
Here the [shape trace](../2026-12-01-decoder-source-consumers) supplies
its actual 32 groups, followed by SiLU, inactive dropout and the
second 3×3 convolution. The trace gives dependencies and the group
geometry. It does not record physical K ordering, a normalization
kernel's partial publication time or exact native GEMM arithmetic.

## Producer and consumer conditions

Each group needs its complete spatial statistics and the specific
operands of the consumer window. Under the declared target, each
Conv1 output panel produces N128 channels. A group can finish
before the entire layer only if its channels are complete over
the spatial extent, including every participating tile. SiLU
and inactive dropout do not add dependencies on other groups.
Test two explicit compatible im2col orders per shape. One nests
kernel positions inside channels and the other nests channels
inside kernel positions. Report the exact group set and producer
panels read by every K128. Keep prefix order intact in each
comparison, so an unavailable earlier block prevents a later
block from advancing the same accumulator.

A complete first N128 panel is already the entire output channel
axis for the smaller cut. The larger cut supplies half the groups.
We predict that the second convolution's ready prefix depends on
which of the declared orders is fixed. Fractional publication
inside a physical N128 output panel would require another producer
contract. The tested schedule boundary allows effects of fractionally
ready GroupNorm groups only at completed producer panels.

## Feedback price before building a schedule

Compare the hypothesis of opening an entire map's worth of Conv2
FP32 accumulators before the remaining producer panels finish,
then resuming them in the same order. Charge feedback for one
output N128 panel and for all output panels separately. Give
the candidate all global bytes left after paying the exact shortcut
allocation and one local output panel of an interior tile for
free. The rest of the open state needs backing. Each byte that
cannot stay resident has a backing write and read. The model
inherits the previous witness's DMA inventory for all other work,
then adds only this unavoidable traffic. Ignore contention of
other ports, additional weight setup, and any extra normalization
or epilogue work. Compare the resulting floor against the fixed
full-barrier witness at the same shortcut allocation.

This is an exclusion test for a mapping with the declared
inventory. It cannot exclude a smaller early cohort or one
that changes the existing backing traffic. The upper bound on
the number of concurrently opened rows grants all of the
reference's remaining DMA service, not an actual early issue
schedule. The marker between the phases is fixed by the
candidate's need to open and suspend those accumulators.

Check a small BF16-representable accumulation fixture with
rounding after every FP32 addition. Stopping and resuming from
a literal FP32 state keeps the same result under the same order.
Changing the order can change the result. The control demonstrates
why comparing K orders requires a numerical contract even though
the set of real-valued terms is the same. It does not infer a
native kernel's order from the shape trace.

## Results

The archived smaller shortcut is K256/N128, so its following GroupNorm
has 128 channels and groups of four. N128 production yields its only
producer panel. Neither tested lowering can start from an earlier
completed producer panel. This exclusion follows from granularity
even if the consumer accesses only a subset of the groups.

The larger shortcut is K512/N256. The following GroupNorm has 256
channels and groups of eight. Each Conv1 N128 panel supplies sixteen
groups when its full spatial extent is complete. For the next
convolution, the channel-outer order makes nine consecutive K128
panels eligible from that first producer panel. The spatial-outer
order makes one eligible: its second K128 already needs the other
sixteen groups. Completing the full 18-panel contraction requires both
producer panels. This is a distinction between two explicitly declared
orders, before programming or movement costs.

For the larger cut at a 32 MiB shortcut reservation, opening one
output panel over the entire map implies 128 MiB of FP32 state.
Even with every remaining global byte and a local tile panel,
95.5 MiB must remain in backing, implying 191 MiB of writes and
rereads. Opening both output panels needs 256 MiB of FP32 state
and at least 447 MiB of such traffic. The single-port completion
floors are 78,086,144 and 86,474,752 ticks, respectively, against
168,595,456 for the archived feasible reference. They exclude
an all-map resident realization under that budget. They leave the
elapsed-time comparison open because the reference has other
limits. The executable result records the corresponding
capacity and service sensitivity at the other quotas.

The finite control confirms preservation when stopping and
resuming in the same order, a change from zero to one after
reordering, equality when publishing one spatially complete
normalization group before another, and a mismatch when publishing
before that group's own spatial support is complete. The controls
are mathematical fixtures, with no numerical measurements of
native SDXL operations. A next paid comparison should restrict
the number of open rows while allowing the full-barrier static
plan the same buffers and reordering permissions.

## Reproduction

[The first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50568659941)
audits the group support and feedback bound. [The follow-up](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50568820387)
adds the finite normalization checks and produced [result.json](result.json)
from the [input snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/sdxl-groupnorm-k-dependency-20261220).

```sh
python3 scripts/sdxl_groupnorm_k_dependency.py --output /tmp/sdxl-groupnorm-k-dependency.json
```
