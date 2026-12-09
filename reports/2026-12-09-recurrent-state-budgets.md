# Recurrent writeback budgets: valid control, no matched-quality payload win

An exact small-state prototype tests whether propagated rounding-error budgets
can select the precision of recurrent-state writes. Both scalar lookahead and
a diagonal-coordinate variant meet their declared readout-error requirements
on the constructed traces. Neither beats the best fixed format at matched
actual readout error. The current-query-only controller also exposes a genuine
causality failure: a later precise write does not reconstruct lost history.

## Explicit experiment

The state has two key coordinates and one value column. Four diagonal
transitions are generated from axis-aligned delta updates. Keys, values,
queries and retention coefficients are fixed before any rounding coins.
One trace retains the first coordinate; the other halves retention after
the first update. The final query has magnitude 16 in that coordinate;
earlier queries read the other coordinate.

All arithmetic and branch probabilities are exact fractions. Each write uses
a containing power-of-two scale with signed symmetric INT4 or INT8 codes,
without clipping. Independent unbiased stochastic rounding is exhaustively
enumerated. The ideal exact-write control adds no new rounding noise; it is
not a reset to the independent reference state. Its nominal payload is labeled
32 bits for accounting only, not as a general FP32 arithmetic guarantee.

Six policies are compared: fixed INT4, fixed INT8, current-query scalar
budgeting, scalar lookahead, diagonal-coordinate lookahead, and exact writes.
The scalar ledger carries inherited noise plus the maximum current coordinate
variance. Backward ceilings reserve capacity for later queries. The diagonal
variant instead tracks coordinate variances and backward query weights, using
the diagonal transition restriction. A random path ledger is not interpreted
as a covariance bound conditional on its observed value.

Outputs are measured both before and after the current writeback. The former
is the practical workflow in the inspected STEPQuant implementation and does
not include the current write's new error. The policies conservatively protect
both timings. Tolerances are supplied squared absolute output-error budgets;
no reference output norm or calibration set is available to the controller.

## Results and honest controls

There are 24 complete records: two traces, two late tolerances and six policies.
Earlier readout tolerances are 1/64. Every rounding outcome, probability,
decision, scale, variance ledger and reference state is retained.

| Trace | Late squared tolerance | Best passing fixed bits | Scalar lookahead mean bits | Diagonal lookahead mean bits |
|---|---:|---:|---:|---:|
| Retained coordinate | 1/64 | 8 | 8 | 8 |
| Retained coordinate | 1/256 | 8 | 11 | 8 |
| Forgetting | 1/64 | 4 | 5.25 | 4 |
| Forgetting | 1/256 | 8 | 8 | 8 |

Mean bits are expected nominal bits per element over four writes, excluding
metadata, alignment, RNG and control. Fixed passing means that all recorded
mean-square readout requirements hold, rather than that a conservative ledger
always admits the format. In the retained trace, current-only control uses
INT4 early and an ideal exact final write, yet the final mean-square error is
7/16 against tolerance 1/64. The precise final write cannot repair history.

In the loose forgetting case, scalar lookahead appears better than fixed INT8,
but fixed INT4 already meets the same actual readout tolerance. That is not an
adaptive improvement. Coordinate ledgers avoid some conservative fallbacks,
but still do not improve on the best passing fixed format. A common refitted
grid re-rounds an old coordinate even when only another coordinate is updated.

An initially expected payload improvement failed in the tighter-tolerance
test. The failed expectation and the later diagonal variant are preserved;
the recorded test was corrected to assert the observed equality, while the
independent guarantee and moment checks remained in place.

## Cost and transfer limits

The formula-based ledger illustrates widths 768/1536/4096, head widths 64/128
and chunks of 1/16/64/256. These are hypothetical blocks, not profiles of named
networks. With four dense projections and an expansion-four two-layer FFN,
state update/readout accounts for approximately 0.8–2.0% of modeled MACs.
MAC share does not bound energy share: state traffic, physical accesses,
residency and format conversion remain unpriced. Chunking reduces persistent
boundary writes; an unchunked baseline alone would exaggerate savings.

No additional receiving GEMM is used by the proposed statistics. Nevertheless,
norm/variance reductions, rounding, independent randomness, backward preparation,
scale traffic and controller storage are paid operations. Full-sequence query
envelopes can themselves exceed available memory. INT4/INT8 execution is a
prospective hardware mode, not an existing native throughput claim.

The covariance argument requires fixed future transitions and queries. A
separate exact counterexample lets a query align with earlier rounding noise
and violates the fixed-query bound. Autoregressive execution and a complete
network therefore need different guarantees. No neural model, checkpoint,
GPU benchmark, device timing or energy measurement was used.

## Prior work and reproduction

[STEPQuant](https://arxiv.org/html/2609.38169v1) already combines error
propagation, calibrated lifetime-aware bit allocation and live scale fitting.
[LeapQuant](https://arxiv.org/html/2609.38166v1) already quantizes at window
boundaries without calibration and carries high-precision compensator tokens.
[Ling and Lemmon](https://academicweb.nd.edu/~lemmon/publications/2005/qling_cdc05.pdf)
already allocate bits from propagated uncertainty in linear control. The
present numerical gate is not a new general uncertainty-allocation principle.

The [complete evidence capsule](statistics/2026-12-09-recurrent-state-budgets/README.md)
contains every pilot version and its independent moment/readout audit. Seven
focused tests cover exact conditional moments, both output timings, late
fallback failure, zero queries/resets, feedback-chosen queries and conservative
shared-grid behavior. The result supports a restricted controller diagnostic;
it does not establish a useful main optimization or close the broader field.
