# Joint schedules for a protected attention decision

## Protocol

Build on [the protected path replay](../2026-12-19-attention-protected-path/README.md).
Select only its positive 804 versus 925 case and its 804 versus 1046
case with a late observation. Preserve both certified per-query
partitions in each case. Synthesize the interleavings rather than
assuming the fastest interleavings for the two outcomes make a legal
common prefix. Matrices and preparation share the original one-panel
and one-stage resources. A miss can bypass the resident panel or
replace it. Preserve per-row packet order and the completion order of
returns.

Both rows arrive in alternating BF16 lanes through an independent
128 B/tick ingress. The observer visits the candidate's narrow spans
in ingress order at 16 lanes/tick. The decision gates the first
operation that differs across outcomes. Every source value needed by
either continuation is stored in exact BF16 until consumed by the
last relevant preparation. The ingress is eager and cannot be throttled.
Release at the end of preparation. Compare 2 and 4 KiB with
4,352 B, which can retain both complete 1,029-key BF16 rows. Include the same arrivals and capacity in the fixed comparison
and in the joint search. The value summaries remain supplied at the
start and scale selection runs at the observer service rate. Local
storage is separate from cached value panels and results.

First compute the best fixed fallback at the same cap. Search common
states and both suffix schedules subject to that deadline. Record the
earliest accepted finish and both witnesses. Expect the case with a
shared initial packet to retain some observation slack when both complete inputs fit.
The harder case may need a different route partition rather than
a different order. Quantify exact failure if all interleavings in
this finite pair miss the proper fallback deadline. This protocol
does not claim the best joint choice over other certified partitions.

## Results

The complete two-row BF16 source occupies 4,116 B. Eager
ingress delivers the rows in 33 ticks. Their first preparation
loads a previously absent panel, so in these calendars no record
has released when all source values have arrived. Neither fixed
layout can finish at 2 or 4 KiB under the stated arrival and
retirement rules. The unresolved-position cap from the previous
report was a separate resource. Its 4 KiB witness by itself does
not supply this whole-source buffer. Backpressure, in-flight
partial release, or pre-resident panels would change this check.

At a 4,352 B source budget, with 4,116 B used by the winning traces:

| Archived case | Observation ready | Best fixed fallback | Fast plan if known | Protected accepted path | Protected rejected path |
|---|---:|---:|---:|---:|---:|
| head (5, 0), pair (1, 3), allowance denominator 64 | 101 | 1,054 | 808 | — | — |
| head (5, 4), pair (0, 2), allowance denominator 128 | 105 | 929 | 808 | 808 | 929 |

The first case has no common preparation for the prescribed
partitions. All legal interleavings start with different packets
on each outcome and the observed earliest decision misses the
first required preparation. The solver returned no protected pair
with the fixed fallback deadline. In the second case one common
preparation suffices. The common-prefix search checks 17 states and
reproduces both independent optima in the protected plan. Synthesis
does not improve the prior choice of prefix in either pair. This
supports a static test for the compatibility of prepared layouts.
It does not rule out a different certified partition, a different
observer or an architecture with early reservation of a common panel.

The search covers row interleavings and keep/bypass choices with
one resident panel. It computes the earliest start for each chosen
link action and observes returns in matrix completion order.
The input arena represents exact probability rows; cached weight
panels, output staging and the observer use the compared separate
service assumptions. No physical bandwidth or task-level claim
follows from the model.

## Reproduction

Run `python3 scripts/compare_attention_joint_decision.py` from the repository root.
[result.json](result.json) records the source cap checks and explicit
schedule witnesses.
[Hosted run 50539344922](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50539344922)
uses [source 41566539](https://github.com/Vokerlee/tensor-inference-experiments/tree/415665390d4fe7e088142db635ef873221a037ff).
