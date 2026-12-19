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
