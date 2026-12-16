# Non-prefix precision masks under the same receiving budget

This experiment builds on the [matched convolution error model](../2026-12-16-conv-receiver-energy/README.md)
and [bounded prefix search](../2026-12-16-conv-timed-mask-search/README.md).
It keeps the 8-bit candidate quantizer, the captured activation tiles,
synthetic filters and receiver tolerance of 1 / 64 of the common
reference amplitude. It permits selecting any subset of the native
physical packets before constructing timed candidates. Direct im2col
uses separate native packet error balls. Winograd quantizes transform
planes and includes the inverse coefficients in the receiving query.
ReLU uses the exact archived preactivation as diagnostic context.

For one packet and receiving coordinate, the ceiling of the square
root of the packet error energy times the squared row norm yields
an integer upper bound in the common output lattice. Packets may
be selected only if the sum of those upper bounds in each receiving
coordinate remains below its budget. The linear contrast budget is
the common tolerance. ReLU adds the available margin below its zero
threshold to that tolerance. The same inequalities reproduce the
old prefix decisions exactly in the tested cases.

The bipartite graph of packet choices and nonzero receiving
coefficients identifies disjoint numerical components. Exact
enumeration within each component counts every integer-certified
mask by cardinality. A convolution of these count tables gives the
full tile catalog. The timed search retains the original prefixes
and three deterministic representatives at each feasible cardinality:
minimum total certificate mass, lowest physical bitmask, and highest
physical bitmask. Accounting for the converter and feed dependencies
can still favor different shapes of the same size.

The Cartesian product of these representatives is searched using the
previous local-chain, resource, and full periodic bounds. The
auditor verifies the coverage of this product and independently
counts the full numerical mask family. Its weaker aggregate resource
floor also applies outside the representative family. The lower
bound over representatives cannot establish a full-family optimum.
The elapsed periods are computed under the modeled shared link and
finite queues, with the FFFFR calendar and 10,240 bytes of matrix
result storage. Every timed policy pays the configured observation
charge, including zero-mask controls.

## Results

All periods are abstract ticks per four tiles. The upper endpoint
in each representative interval is a checked repeating schedule.

| Workload, path and receiving operator | Numerically allowed patterns | Packets narrowable in the longest prefix / arbitrary subsets | Maximum-prefix period | Representative search interval |
| --- | ---: | ---: | ---: | ---: |
| SANA/4 positive, im2col, contrast | 4,194,304 | 22 / 22 | 1,124–1,125 | 1,124–1,125 |
| SANA/4 positive, external Winograd, contrast | 432,734,208 | 6 / 25 | 540–552 | 464–530 |
| SANA/4 positive, external Winograd, ReLU | 968,666,050,398,781,440 | 55 / 57 | 436–470 | 400–470 |
| LTX-128/9 signed, im2col, contrast | 17,592,186,044,416 | 44 / 44 | 1,100 | 1,096–3,290/3 |
| LTX-128/9 signed, local Winograd, ReLU | 1 | 0 / 0 | 576 | 576 |
| LTX-128/9 signed, local Winograd, contrast | 65,536 | 1 / 16 | 566 | 484–536 |

For SANA/4 external-inverse Winograd with horizontal contrast, the
synthesized plan narrows 22 packets and attains a period of 530.
This is below the 540 lower bound previously proved over all 16
eligible prefix patterns for the same setting. The representative
family contains 51,968 patterns and 22 were fully timed. Its lower
bound is 464, while the aggregate resource floor over all numerical
masks is 462. The maximum-cardinality numerical plan also attains
530 in this case. On direct im2col with the same workload and
receiver, arbitrary masks leave the maximum count at 22 and the
best witnessed period remains 1,125.

The signed LTX-128/9 local-inverse contrast case narrows exactly
planes 1, 5, 9 and 13 in every tile, numbered in row-major order
from zero. The same four planes appear on all four tiles of the
selected SANA/4 external-inverse contrast plan. They are the
second column of the F(2,3) transform. The horizontal contrast
annihilates that column, which explains why this numerical receiver
can tolerate arbitrary error there. With exact inverse arithmetic,
if the spatial activations have no other consumers, the four
planes can be removed entirely by composing the linear receiver
with the inverse. The measured numerical and schedule experiment
keeps those planes and narrows them. Removing them, changing the
inverse operation order, and handling intermediate rounding are
separate changes to the execution contract.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49807773612)
counts every numerically eligible mask in the six settings and
checks 90 timed patterns, their schedules and the unvisited
representative subtrees. The [archive index](index.json) binds the
input and source hashes. The study uses an offline numerical
certificate and a modeled observation cost. It supplies no
measured hardware cycles, energy, or neural task accuracy.
