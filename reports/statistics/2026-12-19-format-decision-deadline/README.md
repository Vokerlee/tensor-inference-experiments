# Choosing precision before and after placement

## Predictions fixed before execution

Extend [the two-receiver experiment](../2026-12-19-format-and-last-read/README.md)
with 768 positive BF16 lanes taking the values 1 or 129/128 and all-one
weights. The ReLU bias remains 771 and the absolute tolerance is 1/4.
Every lane has the same unit-scale E4M3 code. The exact narrow error is
expected to be at most 1/4 if at most 416 lanes round downward. A maximum
should separate the constant exact row from the rest while failing to
distinguish eligible and ineligible rows with the same nontrivial maximum.
Check at the boundary, reordering held rows without changing their counts.

Freeze an early decision after 512 source lanes. Construct two completions
with 350 elevated lanes in the shared prefix and 66 or 67 in the suffix.
No safe narrow decision for both is expected at this deadline.
Compare fixed BF16, a range observer, an ingress count with exact fallback,
and pre- and post-layout oracles. Price layouts per one source operand
whose prepared representation is reused by the modeled inverse schedule.
Test whether an exactly reversible restricted-alphabet representation
can remove layout timing dependence in this domain. The suite is
synthetic. Compare declared resource prices only, without an estimate of
the frequency of these rows in a neural network.

## Results

The allowable count is 416 because a count of (n) gives the wide
projection (768+n/128) and a zero narrow activation after the bias and
ReLU. The error at the two shared-prefix completions is (1/4) and
(33/128). For all three permutations of the input positions, the exact
count admits three of five rows. The conservative range check admits only
the all-one row. The count observer can maintain one scalar integer on
ingress when it has access to each original lane. It cannot certify the
ambiguous prefix without more data.

## Storage and service

The serial cost model charges a source read, the write of the selected
representation, its read, any transformation passes and the same
matrix/vector completion cost as the preceding study. The input capacity
excludes the unchanged 28 KiB result allocation. The raw BF16 format
reserves 1,536 B. The dual layout reserves 2,304 B. The reversible layout
combines E4M3 bytes with one residual bit per lane for 864 B. In this
two-symbol family, all narrow codes are known constants, so an implicit
layout can also store just the 96 B bitset. It regenerates operands on
demand and pays the modeled decode pass. A raw BF16 layout with on-demand
encoding serves as another baseline. No separate scale traffic is
charged because the example fixes the scale to one.

The early oracle knows eligibility before choosing placement. The late
oracle chooses a placement common to the five rows first and receives
free exact eligibility after preparation. Every admissible late layout
can return the BF16 values after refusal. Range, count and prefix policies
price observations under the same processing assumptions. The table
sums the five stride-ordered constructed rows, three of which allow E4M3.

| Input bytes | Lanes processed per tick | Fixed BF16 | Early oracle | Best late oracle | Best range policy | Best count policy |
|---:|---:|---:|---:|---:|---:|---:|
| 1,536 | 32 | 3,980 | 2,888 | 2,906 | 3,742 | 2,979 |
| 1,536 | 4 | 3,980 | 3,392 | 3,410 | 4,750 | 4,155 |
| 2,304 | 32 | 3,980 | 2,888 | 2,906 | 3,730 | 2,960 |
| 2,304 | 4 | 3,980 | 3,392 | 3,410 | 4,570 | 3,800 |

Early placement is worth 18 ticks in these four profiles. Most of the
oracle improvement survives choosing a reversible layout before admission.
The fastest causal count policy uses the 864 B representation under
the smaller budget and the dual layout under the larger one. At four
lanes per tick it loses to fixed BF16 at 1,536 B and wins at 2,304 B.
At 32 lanes per tick and 1,536 B its fallback costs 840 ticks per rejected
row, versus 796 for fixed BF16. An average speedup can therefore worsen
the rejected row's deadline. No fixed E4M3 policy meets the common tolerance.

The arithmetic witness realizes the dependence on when the count is
available. The timing result only concerns this synthetic mixture and
chosen serialized throughput. Streaming overlap, physical ports,
nonuniform scales and more than two source symbols can change the best
placement. A software packer that can observe the same BF16 lanes on
ingress has the same decision information. No advantage over software
is established by this observer alone.

## Reproduction

Run `python3 scripts/compare_format_decision_deadline.py` from the repository root.
[result.json](result.json) records the exact errors, per-layout totals
and fallback costs. [Hosted run 50535755981](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50535755981)
used [source 351f08b2](https://github.com/Vokerlee/tensor-inference-experiments/tree/351f08b2344bef4fc733859d891944374028c52a).
