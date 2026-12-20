# A wider K packet has a different group-readiness condition

The [bounded SDXL row-cohort study](../2026-12-20-sdxl-row-cohort/README.md)
keeps the existing exact K128 order while choosing which rows
can cross the spatial GroupNorm fence. Here we keep each of the
[two declared K orders](../2026-12-20-sdxl-groupnorm-k-dependency/README.md)
and change the physical packet formats of Conv2. The Conv1
tail and shortcut stay BF16.

## Packet support and numerical scope

A BF16 packet issues one logical K128 part. An FP8 packet
has 256 physical lanes and occupies the same 256 B input
and 32 KiB RHS context. A packet can issue only when every
non-padding input group it reads is ready. Pack adjacent
parts in their logical K order; an incomplete packet still
pays the full input, RHS programming and result transfer.
Padding is a local zero inside the controlled arithmetic,
with no uncovered GroupNorm value read. Skip formats do
not change.

| K order | Early logical K128 parts | Ready full BF16 packets | Ready full FP8 packets | Ready FP8 packets with padded seam |
|---|---:|---:|---:|---:|
| Channel outer | 9 | 9 | 4 | 5 |
| Spatial outer | 1 | 1 | 0 | 1 |

A ready nonprefix packet does not advance this accumulator
past an unresolved predecessor. The harness independently
checks the exposed prefix against the source group sets.
It compares uniform BF16, uniform FP8, FP8 with a padded
seam, a leading BF16 packet with an FP8 remainder, and a
BF16 prefix followed by an FP8 remainder. All are fixed
recipes. No policy inspects the data for a format choice.

A deterministic common BF16/E4M3 alphabet checks equal
ordered FP32 results across all packet menus and both
readiness cuts. This grants exact conversion on those
operands and continues the FP32 addition order across
packet boundaries. Another fixture uses only exactly
representable inputs and changes the answer when two K128
reductions are rounded independently before they combine.
A common input alphabet alone therefore cannot certify an
implementation that changes the internal accumulator order.
No native SDXL operand-range coverage or FP8 accuracy
claim follows from the fixtures.

## Paid comparison

Use the prior two producer tails, 2 MiB ARG/RES, one matrix,
and the same zero, 128, 512 and 1,024-row admission choices
where legal. The waiting controls can prepare ready input
and issue the shortcut early. The 512-row prefix can catch
up the other rows at the original K boundary and share the
late full-tile suffix. A split can emit a smaller spatial
cohort first. All shapes retain the original spatial GroupNorm
support, the resident exact FP32 continuation and the full
shortcut/add/store. Check banked gathers and the exclusive
service timing. Panels crossing both GroupNorm sets charge
both before issuance.

Charge 64 model ticks per format change in the main profile.
The operand packer reads the normalized BF16 view and
spends two vector ticks per K256 pixel at 128 conversions
per tick. The full physical RHS tile is assumed preformatted
and each use still pays DMA, staging, programming and
accumulator service. This does not grant free preparation of
all alternative weight encodings in a deployed system. To
test the limits separately, remove the switch cost, then also
grant inline packing at the existing gather service. These are
diagnostic ceilings, not calibrated silicon rates.

Use the fastest waiting uniform control for each objective as
a joint producer-statistics and first-output deadline witness.
Admit a competing schedule only when it preserves both of
those deadlines. Include the same waiting and early menus
for each packet plan. Report the first stored cohort and the
last exact result, not the exit of a single N128 block.

## Results at declared pack and switch costs

The first pair is selected to minimize the first reader time under
the first-reader anchor. The second pair minimizes final time at
the waiting throughput anchor. Every pair preserves the respective
waiting uniform control's first and GroupNorm deadlines.

| DMA B/tick | Reduction order | Best uniform for first, first / final | Early rows in that plan | Best uniform for final, first / final |
|---:|---|---:|---:|---:|
| 32 | Channel outer | 587,534 / 845,582 | 0 | 648,657 / 670,289 |
| 32 | Spatial outer | 588,678 / 846,726 | 0 | 653,632 / 675,264 |
| 128 | Channel outer | 427,427 / 560,987 | 128 | 502,686 / 513,950 |
| 128 | Spatial outer | 430,107 / 564,507 | 0 | 512,327 / 523,591 |

Uniform FP8 wins all the shown deadline comparisons on the
exact-operand controls. For channel outer at DMA 128, it can use
four early K256 packets and advance the first and final times
by 231 ticks relative to the fastest waiting plan for that first
deadline. The fastest unguarded early FP8 plan at DMA 32 starts
earlier but moves the producer gate from 492,496 to 492,592.
The small timing penalty is relevant to hard admission. Restoring
one early packet through padding or a BF16 seam does not beat the
strong uniform schedule at either deadline anchor.

The full three-coordinate frontier compares first output, final
output and producer-statistics time. At 128 B/tick, channel outer,
one leading BF16 packet adds two nondominated waiting points
with the paid packer. Both wait for the fence before beginning
the Conv2 contraction. For example, with first output due at
506,497 and statistics due at 386,520, the mixed calendar
finishes at 517,761. The best feasible tested uniform calendar
finishes at 528,739 under those two deadlines. This is a fixed
post-fence schedule tradeoff, not a benefit of starting a partial
packet before the fence. Removing only the format switch cost
keeps those points. In the zero-switch/inline-pack control all
alternative points are weakly dominated by a uniform point over
the three timing coordinates. The tested schedule menu does not
establish an optimal dispatch order or attribute the intermediate
tradeoff solely to an intrinsic format effect.

The finite replay checks 120 ordered results on shared BF16 and
E4M3 values. The separate counterexample returns 8,323,072.0
with the continuous FP32 order and 8,323,072.5 with independent
half-tile reductions. The production comparison would additionally
need an admitted cast on actual operands, a fixed accumulation
contract and calibrated bank/service rates. No measured model-time
or accuracy gain is stated here.

## Reproduction

[Hosted replay 50653645958](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50653645958)
uses [snapshot/sdxl-format-priced-20261220](https://github.com/Vokerlee/tensor-inference-experiments/tree/352e671c857a5665ab2094308a6e5c9f5d8300e5).
[The compressed records](result.json.gz) hold four geometry/rate
runs and three service-price scenarios per run. Each record keeps
its first full-row tick, finish tick and `second_stats` marker.
The reported frontier compares these three coordinates, counting
a point as dominated if one uniform schedule is no later on all
three. The original unsplit projection digest is checked too.

```sh
python3 scripts/sdxl_format_granularity.py \
    --dma 128 --order channel_first --output /tmp/sdxl-format.json
```
