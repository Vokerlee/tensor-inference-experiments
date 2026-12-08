# Negative equal-component masking gate

[Complete statistics](results/packed-complex-equal-mask-gate-private-20261208/report.json.gz),
[payload hashes](index.json), [prototype provenance](prototype-provenance.json)
and [verbatim source](prototype.py).

A synthetic native primitive passes12 K/N cases: when two quantized source
components are equal, mask the second source half under the same packed weight
banks, then reconstruct real/imaginary results with two scalar-vector additions.
The real current-header opportunity is zero: none of61,450 selected source rows
has equal nonzero components. Adding7,864,640 comparisons and7,803,190 Boolean
reductions would have no benefit in this scope. Do not implement that detector
from the synthetic proof. These are source/count controls, not a new complete
network, physical gating schedule, timing or energy result.

The original script did not record clean-source metadata. Preserve that limit;
the verbatim prototype/hash supplement must not be relabeled as a committed
execution. No models or numerical output arrays are included.
