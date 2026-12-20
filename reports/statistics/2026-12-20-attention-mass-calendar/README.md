# Does an exact attention summary leave room for runtime format selection?

The [receiver-contract comparison](../2026-12-20-attention-receiver-contract/README.md)
reported a transport reduction from 93,792 B to 75,072 B when the
P/V receiver shares its operand with a sibling that requests exact
mass per window. It priced no timing beyond transfer volume. This
replay checks whether that margin survives a producer, finite slots,
and shared transport. It keeps the same captured rows, K256 windows,
K64 blocks, common dyadic lattice and signed prefix allowance of 1/64.

## Calendar

For one query, finish QK before the full-row softmax reduction.
The declared QK stage uses one model issue per two adjacent K64
blocks. The reduction and normalization use two full-row lane passes
and one window-emission pass at 128 lanes per tick. The producer
then packs the chosen narrow values at one lane pass. Compare a
free decision and one or two additional window-wide passes on that
same producer. The prices are sensitivity parameters for the
observer, including a fused zero-additional-work case. The signed
certificate implementation itself is not timed at these rates.

A sender window remains reserved through the probability transfer.
The destination holds the window from transfer start through P/V
and its exact mass reader. A covered window with narrow values
transports its exact integer mass in the aligned four- or eight-byte
field from the prior test. A wholly wide window computes the sum
locally in a separate destination stage. At the declared service
rates this stage finishes before or with P/V. P/V takes one modeled
issue per K64 in every format. Probability payload and metadata
share one port and round up separately per window, with the
metadata inside that window's transaction count. The comparison
also includes a backed-V scenario, where the head's 64-channel
BF16 V blocks use the same serialized port during each window.
Other profiles assume V is resident.

Use one or two slots on each side, reserved at their largest window
size in all plans. Complete FP32 QK scores are also reserved. The
backed case reserves a complete destination V window per slot.
The model does not overlap independent query rows. Summed completion
ticks compare isolated queries. They do not predict head or decoder
throughput.

On each of the 12 captured heads, minimize total modeled completion
over masks common to its four queries with no runtime observer.
Also solve the stronger per-query problem for each observer price
and replay the prior causal mask. The exact branch-and-bound search
uses the current shared link and matrix completion plus compulsory
remaining service as a lower bound. It verifies all selected masks
against both the integer prefix enclosure and the reconstructed
P/V product. Previous byte counts are checked before changing the
objective to ticks. Each head/query index has one archived row,
so the per-head baseline is the strongest fitted specialization
here. Generalization across repeats of an identical query site
remains untested.

## Smaller numerical observers

Alongside the previous signed selector, replay two smaller causal
certificates. The first uses the sum of absolute P quantization
errors in a block multiplied by the head-wide maximum of |V|.
It keeps one running upper bound. The second partitions the 64
output columns into four groups. For each block and group, retain
the V minimum and maximum across the keys and columns. Multiply
the positive and negative P residual sums by the appropriate
endpoints, retaining an upper and lower error bound for each
column group. Summing these signed bounds across selected blocks
encloses every column in the group. At each window choose the
legal mask with earliest current completion, breaking ties by
bytes. Verify the resulting masks by independently evaluating
the output error at all prescribed window cuts.

These two paths pay one or two lane passes and one extra window
control tick. They assume the maxima or endpoints are available
at the decision. Four groups require eight FP32 extrema per K64,
or 32 B per block and up to 544 B per captured head. The calendar
does not charge construction or population of these resident
value summaries, nor verify that the stated control tick suffices
for an implementation. The single-ceiling test only needs the
head-wide maximum already present in the numerical contract.

A second static control directly uses the measured P/V error
at each window cut, bypassing certificate conservatism in the
offline search. Its mask is still common to all four queries
for the head. This grants hindsight to the compiler for the
finite sample and checks a stronger numerical baseline.

## Results

The table gives summed model ticks across 48 isolated queries.
The ceiling is the completion obtained by granting each query
its own signed-certified mask with one extra lane pass. The
scalar policy uses one pass and one control tick. Both columns
allow whole-head bypass to the stronger static plan. Bypass
selection uses the archive and is retrospective.

| Port B/tick, slots, V | All wide | Certified static | Realized-error static | Paid ceiling with bypass | Scalar with bypass |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32, 1, resident | 5,664 | 4,452 | 3,420 | 3,404 | 3,414 |
| 32, 2, resident | 5,184 | 3,972 | 2,940 | 2,924 | 2,934 |
| 128, 1, resident | 2,496 | 2,268 | 2,072 | 2,072 | 2,072 |
| 128, 2, resident | 2,112 | 1,916 | 1,760 | 1,760 | 1,760 |
| 256, 2, resident | 1,632 | 1,632 | 1,632 | 1,632 | 1,632 |
| 128, 2, backed | 35,808 | 35,580 | 35,384 | 35,384 | 35,384 |

At 32 B/tick with two slots, the apparent scalar improvement
against certified static alone is 174 ticks. The stronger static
comparison leaves six ticks, all at the archived head
(resolution 256, call 11, head 4). Its exact common-mask optimum
ties wide at 51 ticks per query. The scalar path takes 48, 54,
48 and 48 ticks, improving the sum from 204 to 198 and increasing
the worst query's latency by three ticks. The free signed oracle
takes 3,393 ticks across the 48 queries, already slower in
aggregate than the realized-error static policy at 2,940.
Its ideal per-head bypass remains beneficial only where static
specialization leaves an actual gap.

The four-group ranges recover no additional improvement over
the scalar observation against the stronger static baseline.
At 256 B/tick even the free signed oracle ties fixed wide in
all 48 cases. This excludes a modeled latency gain for format
selection at that port under the stated common PV service.
The remaining scalar result at 32 B/tick is a conditional
application, with retrospective admission and no improvement
of tail latency. It warrants a new capture only if the
deployment has a comparable probability-link bottleneck and
tolerates the fallback overhead.

## Reproduction

Run `python3 scripts/compare_attention_mass_calendar.py --output /tmp/attention-mass-calendar.json`.
The [base calendar](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50581308112),
[reduced observers](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50581456882)
and [realized-error static control](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50581492639)
use the same input archive. The last two runs match on the
existing schedules, masks and reduced observers, and the final
run produced [result.json](result.json) from
`snapshot/attention-mass-calendar-20261220`.
