# Projection tolerance sweep with a fixed RMS contract

The [mixed receiver experiment](../2026-12-16-gemm-heterogeneous-receiver/README.md)
found tighter projected error bounds and an unchanged
precision menu at tolerance 1 / 64. Here the RMS tolerance
stays at 1 / 64 and the regularized relative L1 tolerance
of the projection varies from zero through 1 / 64.
The cohorts, numerical actions and hardware graphs are the
same as in the previous experiment.

The minimum projection tolerance of a fixed action is the
largest ratio, over causal prefixes, of the projected error
bound to the acquired reference L1 lower bound plus the
regularizer. We compute this ratio exactly for both the
coordinate and directional certificates. The legal actions
change only at their rational thresholds, so checking every
threshold with the inclusive comparison covers the entire
range. At every threshold the minimum cycle lower bound
and minimum attainable period bound the best schedule.
We reuse the frozen timing certificates and replay more
actions only when their lower bounds permit a better witness.

## Result across the full sweep

The coordinate and directional certificates admit identical
actions throughout the range. Their throughput intervals are
identical, including when four extra ticks are charged per
directional observation. This does not make the frontier
flat as a function of tolerance. For example, the positive
LTX-256 cohort at 8 bits with one result frame and calendar
`FFFFR` changes from an exact best period of 206 to 196
model ticks at tolerance `1980 / 267244291`. Both certificates
make the same change.

## Identifying the binding receiver

| Code width | Cohorts with tighter projected error bounds | Masks narrowing those tiles that pass the terminal RMS certificate | Masks narrowing those tiles that pass the exact visible RMS test |
| --- | ---: | ---: | ---: |
| 4-bit | 8 | 0 | 0 |
| 8-bit | 8 | 0 | 72 |

We join the independently checked [RMS terminal observation menu](../2026-12-16-gemm-rms-wide-observation/README.md)
and [exact visible RMS oracle](../2026-12-16-gemm-rms-periodic/README.md)
by cohort, bit width, residual and tolerance. None of the
masks benefiting from the tighter projection bound passes
the RMS certificate even when all reference observations
can contribute at the terminal decision. Moving the same
observations earlier cannot repair that certificate.
The exact RMS oracle admits 72 such 8-bit masks across the
eight affected cohorts, distinguishing the present
certificate from the receiver's measured error. These
oracle masks are candidates for a better causal bound. The
study provides no timing witness for them as deployable
jointly certified actions.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49793377029)
checks 926 threshold points across 64 cohort, width and
frame combinations, or 1,724 nonempty tolerance cells after
including the two calendars. It verifies 5,556 service
intervals with 514 new repeating schedules. The
[archive index](index.json) preserves both frame-depth
frontiers and the audit. This study compares the declared
admission policies and modeled services on saved inputs.
It does not measure chip energy or native rounding.
