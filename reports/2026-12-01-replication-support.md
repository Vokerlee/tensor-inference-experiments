# Source quantization can destroy producer-derived Winograd zeros

Constructed numerical experiment,2026-12-01. [Full data](statistics/2026-12-01-replication-support/README.md)
and [independently audited36cases](2026-12-01-replication-support.csv) are preserved.

Nearest2 expansion makes four equal spatial copies of each original value.
For F2/stride2 output tiling with padding1, each axis has a middle pair of
equal inputs. One row and one column of the transformed4x4tile are therefore
zero: at least seven of sixteen planes. Quantization that preserves those
copies preserves the zero support. This follows from established filtering
algebra, not a new convolution algorithm.

The experiment uses an explicit small example, seeded Gaussian inputs and
seeded spatial range jumps. Source cells have spatial sizes2/4/8, origins0/-1,
channel groups32 and INT4/INT8 codes. Final operand groups are K256 INT8;
working alignment is24bits. All36variants include complete array evidence.

All18origin-zero cases preserve the equal copies and all guaranteed zero
groups. All18shifted cases lose some of that support. In the explicit grid2
INT8 example, the number of zero operand groups falls112->92out of256;
224source values change and copy disagreement reaches0.25. Alignment itself
changes no values in this example. Twenty-one guaranteed zero groups are lost
while one incidental zero appears, explaining the net reduction of twenty.

Some range-jump cases introduce alignment error even at origin zero, yet keep
the guaranteed support because identical copies are transformed identically.
Thus amplitude error and preservation of an algebraic producer property are
separate diagnostics. The example does not establish their frequency or
importance in actual decoder activations.

A smaller count of source-scale intersections can coexist with more nonzero
matrix work. Compare metadata caching, packed transfers, producer retention,
source error and legal zero-group gating jointly. The oracle currently counts
potential zeros; it does not skip actual array issues. Standard F2 with exact
structural-plane elision and fused nearest-convolution are required baselines.
