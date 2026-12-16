# Which hardware buffer dependencies limit convolution throughput?

This experiment reuses the [audited convolution period bounds](../2026-12-16-conv-credit-cycle-bound/README.md)
and keeps their numerical actions, server orders, and operation costs.
It counts the effect of deleting dependencies for five credit families:
raw input, result reservation, converter commit, prepared LHS, and
outstanding matrix returns. Each deletion is a relaxation of the
original resource model. It represents the removal of a waiting
constraint while keeping computation, transfers and shared-link work.

The original exact cycle bound has a feasible timing potential.
The reduced slack of every edge is nonnegative, and an edge is tight
when its slack is zero. Summing slacks around a cycle cancels the
potentials. The cycle attains the bound exactly when every edge is
tight. Deleting dependencies lowers the exact cycle bound if and only
if there is no remaining cycle of tight edges. This tests all maximizing
cycles even when the baseline certificate records only one. We check
all 32 deletion subsets per graph. For every inclusion-minimal subset
that lowers the cycle bound, and for the deletion of all five families,
the archive also preserves the new exact ratio where it decreases.

## Audited results

| Hardware path | Bound lowered by deleting all credits | Result reservation alone | Converter commit alone |
| --- | ---: | ---: | ---: |
| Implicit im2col | 26 / 64 | 0 / 64 | 26 / 64 |
| External inverse Winograd | 39 / 64 | 32 / 64 | 14 / 64 |
| Local inverse Winograd | 39 / 64 | 32 / 64 | 14 / 64 |

These are counts of the original graphs. The two Winograd columns on
the right overlap in seven graphs each. Every inclusion-minimal
deletion in this grid consists of a single family. In each of the 88
graphs with an unchanged bound, a baseline tight cycle survives even
after all five credit families are removed.

For the positive-filter LTX-256 cohort with the 10,240 B result budget
and rate tuple `[16, 4, 2, 4, 64, 48]`, the table gives the
exact lower periods including the shared-link work floor. Units are
model ticks per four tiles.

| Lower bound with the indicated constraints deleted | External inverse | Local inverse |
| --- | ---: | ---: |
| None | 532 | 548 |
| Result reservation | 508 | 508 |
| Converter commit | 436 | 452 |
| All five credit families | 388 | 388 |

In the original two-calendar comparison, the external placement's
attainable period was strictly below the local placement's lower
bound in 41 of 128 pairs. With only the local result reservation
constraints deleted, none of those 41 strict comparisons is
certified by the retained bounds. With only converter commit
constraints deleted, 34 of the 41 remain certified. The external
attainable schedule is held fixed in both comparisons. A lost
certificate leaves the new ordering unresolved. The experiment
does not provide a faster attainable schedule after increasing a
physical buffer.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49782431236)
checks 6,144 deletion subsets, 222 changed exact ratios and 749,040
original-edge inequalities including the surviving graphs. It
reconstructs the edges and verifies the new timing potentials and
matching cycles. The [archive index](index.json) records the source
and evidence hashes.
