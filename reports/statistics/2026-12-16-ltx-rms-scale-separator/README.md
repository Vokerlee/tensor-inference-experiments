# Precision allocation at a shared RMS scale

This experiment reuses the LTX post-convolution activations from the
[causal normalized-code replay](../2026-12-16-ltx-causal-normalized-codes)
and its fitted INT4, E4M3FN and exact panel menu. The trace detects a
1,024-channel RMS reduction and a multiply by the shared reciprocal root
at call 0. Other calls supply additional captured activations for a diagnostic
using this same receiver. The last panel remains exact. The tested contract is
maximum absolute error after real recomputed RMS normalization, measured
relative to the peak of the normalized reference. This differs from a
normalized chord or whole-vector RMS error criterion.

## Exact solver and causal observer

Write `A` and `B` for the two regularized squared norms on the common
decoded lattice, including the original and selected panels respectively.
A panel's mode constrains the common scale `sqrt(A/B)`. Each coordinate
contributes an interval, using its original amplitude, decoded amplitude and
the tolerance. Intersect a panel's intervals and express the result as an
inclusive range of admissible integer values of `B`. The signs of the
original activations are preserved by both quantized formats. The exact
comparison uses magnitudes and integer products.

An assignment to one half of the variable panels fixes its energy contribution
and an allowed range of final energy. Two halves are compatible if their
energies add to a value inside both ranges after adding the exact tail and
regularizer. The join sweeps the energy of the first half, activates the
second-half states whose ranges admit that contribution, and queries a range
minimum over second-half energy. Each state enters and leaves the active set
once. The resulting minimum byte cost is exact for this menu and the declared
receiver. Enumerating partial assignments can still grow exponentially.

The causal controller uses the original and decoded prefix energy, the peak
seen so far, and the intersection of admitted intervals. It proves that
keeping every unseen panel exact preserves the budget. The unseen energy
moves the scale monotonically toward one. The primary guard limits the scale
error across that entire interval. A split guard uses the fact that a suffix
with low energy also has low peak magnitude. It tests a looser scale condition
after zero extra energy and the original condition after one quarter of the
observed peak's squared energy. A fallback to the next exact panel preserves
the earlier guarantee. The prefix-only control tests the visible normalization
without protecting an exact suffix. The independent panel control selects
locally possible modes without imposing a common final denominator.

The observer decides how to encode matrix outputs already available at the
normalization boundary. Reported bytes include the retained panels and their
format headers. They exclude the common exact tail, the implementation cost
of generating candidates and interval reductions, and data movement for the
observer itself. Native rounding of the normalizer, physical timing, energy,
and final network quality are outside this model.

## Results

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49895947462)
checks 37,930 constructed assignments and suffixes, 640 captured positions
at N128 panels, and 16 of those positions at 64-channel panels. There are
1,968 position/panel/tolerance cases in total. At N128 the exact solver
matches exhaustive enumeration in all 1,920 cases, covering 4,199,040
complete assignments. At 64 lanes and tolerance 1/16, the join issues
25,947 range queries across the 16 positions. A direct join of the same
enumerated halves would consider 101,544,597 pairs. This is a count of
search operations within the frozen menu.

| Relative peak tolerance | Exact format (bytes) | Exact offline selection (median bytes) | Causal selection (median bytes) |
| --- | ---: | ---: | ---: |
| 1/16 | 1,792 | 777 | 840 |
| 1/32 | 1,792 | 1,157 | 1,284 |
| 1/64 | 1,792 | 1,792 | 1,792 |

Both causal rules pass the exact receiver comparison on every captured case.
At N128 and tolerance 1/16, the independent control fails on 599 of 640
positions. The prefix-only control either gets stuck or exceeds the final
tolerance on 174 positions. On the 160 positions from the traced call 0
specifically, the causal controller reduces retained bytes in all 160 at
1/16 and in 140 at 1/64. At 1/64 across all four calls the reduction is
less frequent, and the pooled median remains at exact storage.

The split guard admits a compressed choice which the simple guard rejects
in a constructed instance, verified against 16,384 integer suffixes. It
produces the same choices as the simple guard throughout the captured replay.
This limits the practical benefit of that refinement for the tested menu and
activation distribution. With 64-channel panels the optimum pooled payload is
634 bytes at 1/16 and the causal payload is 758 bytes, on the 16-position
subset with a smaller exact tail. No comparison across unmatched positions is
implied.

The [archive index](index.json) binds the sources, result archive and both
hosted logs. The first run verifies the exact join and the basic causal rule.
The final run reproduces those cases and adds the split guard and its
counterexample control.
