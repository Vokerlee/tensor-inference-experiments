# Certified repeated service of convolution cohorts

Repeat each four-tile sequence from the [buffered cohort
comparison](../2026-12-16-conv-cohort-service), retaining the
same source masks, warm bank acquisition, input and result
capacities, order of service, converter credits, and precision
constraints. The six baseline policies are the isolated-latency
choices, the best first-cohort sequence and four uniform modes.
Each sequence is repeated from the empty pipeline. This
comparison does not yet enumerate the steady-state mixed optimum.

At the end of each repetition keep the live resource state:
transform, converter, matrix, return and vector availability;
the bounded staging and input release histories; and the live
result reservations and their ordered releases. Anchor the
state at the last source-acquisition completion. Expired
constraints can be clamped to that clock, and expired result
reservations can be discarded. If two states agree after
subtracting the anchor, the same future sequence repeats with
a time shift. This certifies the eventual throughput and
distinguishes it from first-cohort completion. A separate
precedence graph independently reconstructs boundary states
and clocks.

## Results

All 1,536 policy/settings pairs certify a one-cohort period
by the second repetition. For 321 policies the period equals
the largest aggregate stage-work bound, including bank reads,
converter initiation, operand issue, FP32 return and vector work.
The rest have a larger period within this ordered service and
capacity model.

Across 256 settings, the first-cohort optimum has a worse
period than another compared policy in 16; the isolated-latency
choice is worse in 38. One of the checked mixed policies
strictly beats every uniform policy in four settings.
Uniform Winograd ties or leads the six compared policies in
250 settings.

In the strongest witness, four positive-filter LTX tiles under
two input slots and 20,480 bytes of fixed result reservation
have a best first-cohort sequence of independent im2col followed
by three Winograd tiles. Repeating that sequence takes 284
modeled slots per cohort. Repeating all Winograd takes 252.
The comparison retains the same numerical admission, declared
converter, transform, matrix and vector service. It does not
assume adjacent tiles share source activations or measure
deployed hardware cycles and energy.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49732964516)
verified all checkpoint states and lower bounds. See the
[archive index](index.json) for frozen inputs and the original
compressed log.
