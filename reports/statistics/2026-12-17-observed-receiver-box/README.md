# Observed-output relative certificates and checkpoint recourse

The replay tests sound relative error admission after an inexpensive
finite route has returned a candidate. The experiment uses fixed
learned SANA spatial fragments, Wan temporal contrasts, and matched
GEMM input row pairs. Spatial and temporal examples compare implicit
im2col and a transformed Winograd lowering. Pointwise ReLU and
ReLU followed by a difference are additional receiving cuts where
both relevant preactivation outputs are available. The arithmetic is a
specified integer/dyadic operand simulation with ordered FP32
accumulation. The output accuracy reference is the exact dyadic
contraction under the specified fixed weight representation, with
the same following affine/vector receiver.

## From operand statistics to a checkpoint score

The observer forms signed bounds on the decoded convolution or GEMM
error from per-packet residual extrema, static weight sign sums,
and a separate rounding allowance. A finer observer variant splits
each existing quantization packet into 32-value subsets solely for
statistics. It preserves activation and weight codes, K issue width,
and finite output. A fixed W8 GEMM control holds the dyadic weights
constant for both the exact reference and all activation modes.
The other controls account explicitly for candidate weight encoding
error.

Let y be an observed finite receiving coordinate, r the unknown
reference, and k the reciprocal relative tolerance. Signed error
bounds and the measured y provide a reference interval. The
relative-debt term is k²(y−r)²−r². Its maximum over the interval
is attained at an endpoint, and the maximum over a product box
adds across coordinates. Endpoint selection compares the sign
of (k²−1)(low+high)−2k²y. With k a power of two, the risk at
the selected endpoint uses one product after shifts and additions.
The independent numerator/denominator bound is a comparator.
For y=5, reference in [4,7], and k=3, the joint maximum debt is
−7 and the separate bound is +20.

The proof can consume exact signed intervals or outward rounded
4- and 8-bit error messages with one dyadic exponent per 32 returned
coordinates. These messages enclose the original error endpoints.
A positive relative debt is rejection by the certificate even when
the realized finite output happens to meet tolerance.

## Finite service comparison

Run groups of 1, 2, 4 and 8 learned blocks, pooling reference-box
debt on one exact dyadic lattice while retaining the already committed
credit. Blocks are grouped within the fixture's declared learned
context. For the sparse SANA samples and different Wan invocations,
these groupings are diagnostic and do not establish native array
utilization. The candidate may release a group only if the resulting
score is nonpositive. Otherwise the projection retains enough raw
data to rerun the wide path. Compare replaying the complete group
with replaying the block of highest currently observed debt and
rechecking, one at a time. This selection uses no score of an
unexecuted wide block. Each decision costs a scan tick in the
projection.

Charge input packet issues, descriptor updates, endpoint
evaluations, result and bound storage, retention until the check,
and each attempted replay. The model uses a wide K128 exact-weight
control, and gives K256 to the INT modes. Wide service is projected
under this declared arithmetic and does not attest native BF16
weight or accumulator accuracy. Serial resource counts do not
measure silicon timing, energy, or long-stream throughput.

The prospective gate uses a signed error box independent of the
candidate result and an interval on the not-yet-produced result.
Its eventual score for coordinate y is the maximum of
−y²+2ye+(k²−1)e² for the two error endpoints e. Over the possible y
interval, the minimum lies at a domain endpoint or at an integer
neighbor of the crossing of the two active affine parts. Adding
these coordinate minima lower bounds the eventual joint score.
If even this lower bound exceeds the committed credit, the
attempt cannot pass this certificate, so the model selects wide
before an array attempt. The test only uses the linear cut in cases
with no output-dependent epilogue error, and charges the existing
observer plus its endpoint search. Skipping an attempt under this
test makes no claim that its actual output would have been inaccurate.

## Accuracy and upper-bound quality

The following counts compare realized finite output quality with
the sound joint test. In the first rows use individual output
vectors, except for the Wan temporal contrast and the stated SANA
ReLU cut. Exact observer intervals are used for pass counts.

| Fixture and finite route | Relative RMS tolerance | Realized pass | Joint certificate pass |
| --- | ---: | ---: | ---: |
| SANA implicit im2col A8, individual | 1/16 | 48/48 | 0/48 |
| SANA spatial Winograd A8, individual | 1/16 | 47/48 | 3/48 |
| SANA implicit im2col A8, ReLU | 1/16 | 47/48 | 16/48 |
| Wan spatially sampled temporal Winograd A8 contrast | 1/16 | 4/6 | 0/6 |
| GEMM A8 with a single fixed W8 bank, individual | 1/64 | 24/24 | 0/24 |

The joint certificate cannot manufacture information lost by
the operand observer. The exact endpoint formula admits the
constructed counterexample above, but none of the learned decisions
in the checked grid passes the joint score while failing the
corresponding separate score. The magnitude of the error bound
identifies the limiting quantity. In fixed-W8 GEMM at A8, the
independent bound's median upper squared error is about **1,110
times** the measured squared error with a packet-sized observer.
With 32-value observer subgroups and compressed E8 endpoints, it
is still about **1,043 times** the measured squared error. The
corresponding median certified fraction of reference energy is
about 89% in both variants. These ratios are for squared error,
not the error norm itself. They use the differences of two saved
scores at reciprocals 16 and 64 to recover the error-energy
and reference-energy coordinates.

Selective replay reduces repeated work in some modeled sequences.
For SANA individual outputs with A8 im2col, 1/16 tolerance, a group
of eight, 128 KiB retention capacity, and update/check rates of
2,048/512, full wide replay pays 500 modeled ticks across the six
cohorts. Selective replay pays 415 ticks; starting wide costs
254 ticks. This comparison uses the fine observer with compact
E8 intervals and includes decision ticks. Neither replay variant
earns a speedup over the wide-only control in this case.

Across the full sweep at paired successful baseline settings,
excluding policies that fell back due to insufficient speculative
capacity, none of 47,632 full-replay profiles, 8,784 selective
profiles, or 3,936 pre-screened profiles beat the corresponding
wide-only service. These are repeated profile comparisons over
the same frozen learned cases, not independent samples.

The prospective screen does avoid futile candidate issues in a
subset of this model. For example, at 1/16 tolerance, with
32-value observer subgroups and E8 intervals, it rules out two
of 48 SANA direct A8 attempts individually even though all 48
realized outputs satisfy the error target. The early rejection is
about the certificate's information, not the realized error.
At group four and candidate direct A8, operator 0 reaches the
certified output in 69 modeled ticks instead of 84 when compared
with speculative issue and full replay. At the same settings its
wide-only control remains cheaper. Before any array issue,
data-dependent observation must therefore earn time or energy
through tighter bounds or avoided work; verifying a tighter
terminal expression alone is insufficient on these examples.

## Evidence

Five hosted replays agree on overlapping receiver and service
coordinates. The [final run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50009694584)
checks 1,472 independently enumerated box and compression
controls and 102 learned arithmetic cases. The
[manifest](index.json) binds the final output capsule, all
five hosted logs, and 70 frozen source or data identities.
