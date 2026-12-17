# Exact ordered trees for signed matrix partials

The [unrestricted reduction audit](../2026-12-17-dyadic-reduction-exactness)
certifies exactness for every association of a realized list.
The [return partition study](../2026-12-17-dyadic-reduction-partition)
groups terms before returning subtotals that must still support
arbitrary outer association. This replay asks whether a particular
ordered tree suffices. Matrix partials arrive in a fixed order.
All lanes in a returned vector use the same tree. Terms remain
the exact dyadic values of the declared operand encodings.
Exponent limits and signed zero are outside this width model.

The corpus includes a learned ConvNeXt V2 projection with 48
inputs and 128 receiving lanes, and matched local and horizontal
receiving outputs from im2col and Winograd SANA fragments.
The SANA cases retain partial source channels and do not model
full N128 utilization. The results are about reduction
arithmetic applied to fixed encoded operands.

## Minimum precision and live slots

Every internal value of an ordered addition tree is the exact sum
over one contiguous interval of leaves. Let \(w(i,j)\) be the
maximum significand width of that interval subtotal across
the vector lanes. The recurrence for the least required
precision with \(s\) live vector slots is
\[
 W(i,j,s)=\min_{i<k<j}\max\{w(i,j),W(i,k,s),W(k,j,s-1)\}.
\]
The right child has one fewer available slot because the left
child's result remains live. This is exact for left-first
evaluation, with a leaf or an internal sum using one slot
and a merge replacing its two inputs. A second contract omits
the width requirement only at the whole root and rounds that
sum once to the target width. The input partials and every
proper intermediate must still fit exactly.

Individually admissible trees do not imply a common tree.
At three significand bits, take the three vectors
\((1,16),(-1,-1),(16,1)\). The first lane fits only if the
left pair is merged first. The second fits only if the right
pair is merged first. Both totals are 16. The replay verifies
this control. Its captured corpus did not show an additional
common-tree rejection among cases where all lanes already had
individual exact ordered trees.

## Numerical and service constraints

The table uses E4M3FN activations with dyadic scales and
24-bit significands. Every row covers 48 returned vector
sequences. The final three columns allow rounding only at
the root. The serialized service profile releases the leaves
two model ticks apart, gives each leaf a four-tick lease, and
uses one tick for each acceptance or vector addition.

| Corpus and receiver | Every tree exact | Some ordered common tree exact | One rounded root | Feasible, 2 slots | Feasible, 3 slots | Feasible, 4 slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt V2 projection | 20 | 21 | 31 | 25 | 31 | 31 |
| SANA im2col, local spatial output | 44 | 44 | 44 | 44 | 44 | 44 |
| SANA Winograd, local spatial output | 33 | 33 | 36 | 34 | 36 | 36 |
| SANA im2col, horizontal difference | 44 | 44 | 44 | 44 | 44 | 44 |
| SANA Winograd, horizontal difference | 33 | 35 | 41 | 35 | 37 | 41 |

For these rows the two-tick spacing profile reaches the same
counts as the slot-only frontier. Faster source arrival can
make the same arithmetic tree unserviceable on a serialized
executor. With one-tick spacing and two-tick source leases,
the Winograd horizontal case has no feasible completion even
at four slots. For an ordered serialized executor, reading
the first \(k\) leaves into \(s\) slots already requires at
least \(\max(0,k-s)\) merges. Thus the last acceptance in that
prefix cannot start before tick \(k-1+\max(0,k-s)\) from time
zero, even if a feasible arithmetic tree exists and all leaves
are ready. The model tests each individual source lease as well.

For ConvNeXt V2, rounding the three subtotals individually to
FP32 before the rest of the computation changes the correctly
rounded target in 18 of 6,144 E4M3FN scalar lanes. An exact
tree on already rounded incoming terms can preserve their sum
without recovering the correctly rounded sum of the exact
encoded products in those lanes. The ordered search here is
an oracle on realized partial values. It supplies neither a
pre-arrival certificate nor a live tree selection policy.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50146987951)
verified 28,814 literal tree and service controls and 1,440
captured vector/precision profiles. It matches every shared
counter of the first hosted run. The [archive](index.json)
binds both logs and the full result to the frozen inputs of
the shared replay workflow. Clock values are model ticks.
