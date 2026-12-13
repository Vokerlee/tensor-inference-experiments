# A tighter local error bound gives no extra joint mode/data certificates

On every frozen source product, retaining exact finite source values gives
the same constant mode/data certificates as the corresponding real interval
box. The stricter local error bounds from the previous campaign never occur
where the decoded output is constant. This rejects the proposed additional
acceptance benefit for this particular selective-reference use; it does not
reject the finite observer for other questions.

[Complete evidence](statistics/2026-12-13-quantized-observation-fibres/README.md),
[successful second run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49091699977).
Canonical source `7cbb60ccd646561dfd8bb7df27eefee3ec4b4c26`; eight tests passed.
The first failed run is retained alongside the successful result.

## The actual observation and competing methods

An unknown tensor ranges over a supplied Cartesian product of complete native
word intervals. The quantizer uses a symmetric odd positive integer code bound,
the least covering power-of-two step and nearest-even rounding. Scales and
decoded values are ideal real quantities. The source formats include gradual
subnormals; the quantizer is not a full native instruction specification.

The stateless policy tries one low mode. If the maximum absolute reconstruction
error is within a fixed budget, it returns the low-mode label and decoded
tensor. Otherwise it returns the exact-mode label and unchanged source tensor.
The question is whether BOTH returned mode and data are identical for EVERY
admitted source. This is stronger than preserving only a cost comparison or
an approximate final output, and is not imposed on those other questions.

Three methods receive the SAME valid interval information:

- An exact finite-domain error bound followed by decoded-output constancy.
- The corresponding real-hull error bound followed by decoded-output constancy.
- A compiled joint certificate: header agreement, equal rounded endpoint codes,
  then fixed-output endpoint residuals. A point box has a direct fallback case.

The compiled method does not compute a general adaptive worst-error envelope
or perform another matrix multiplication. It still pays to receive, retain
and normalize the intervals and execute exact endpoint arithmetic. The Python
prototype materializes its input tuple. No free bound provider or physical
throughput is assumed.

## Complete finite results

The unchanged parent archive supplies 9,472 scalar intervals, 43,984 ordered
interval pairs and 24 triples: **53,480 cases**, with **1,582,520 admitted
source occurrences** represented by 5,946 distinct point tuples. Complete
source products and all native-format fixture restrictions remain those of
the [parent campaign](2026-12-13-word-interval-envelopes.md).

| Check | Result |
| --- | ---: |
| Constant decoded-output boxes | 4,433 |
| Strict finite-versus-real worst-error gaps | 17,250 |
| Such gaps with constant decoded output | **0** |
| Joint policy queries at deduplicated budgets 0, half the native worst error, and the native worst error | 157,050 |
| Constant joint observations accepted by each method | 5,897 |
| Singleton source boxes, including exact fallback | 1,086 |
| Decoded-output groups | 1,073 |
| All within-group pair interpolations at weights 1/4, 1/2 and 3/4 | 277,539 |

All three methods match the literal policy image on every query, including
the returned payload. The interpolation checks retain a common decoded output
and header, with error no larger than the larger endpoint error. Interpolated
real sources need not be native words: this intentionally tests the real
geometry. These counts describe the complete declared finite domains, not
prevalence in neural networks or an exhaustive test of all real budgets.

The old BF16 three-word example illustrates the distinction: its exact error
bound is 0.25 rather than the real supremum 0.5, but its decoded output varies.
The more accurate error guard therefore cannot certify a constant continuation.
The general geometric proof remains separately maintained; a finite audit
does not execute a universal theorem.

## Controls, failures and scope

Even symmetric bound 2 and ideal asymmetric bounds (-128, 127) retain examples
whose endpoints have the same decoded output while their midpoint does not.
They identify excluded premises, without asserting a separate Cartesian-box
counterexample. The asymmetric example does not attribute this live scale
algorithm to an INT8 standard or vendor implementation.

A raw-maximum EMA distinguishes two BF16 inputs that have equal returned low
mode and data. A local certificate cannot silently discard persistent observer
state, RNG state or a raw-tensor fanout. Such state must be included in the
observation or handled by a justified continuation relation.

The independent auditor uses integer covering inequalities and explicit rounding,
without importing the candidate, producer, old quantizer helpers, NumPy or Torch.
It rejects a changed joint mask, changed decoded point, omitted fibre member
and changed even-code midpoint. All five forbidden-import flags are false.

The first producer failed its final aggregate assertion because the protocol
mis-summed the unchanged domain as 53,500 cases. The correction changes only
two aggregate assertions to 53,480. Its original source tag, full failed log
and capsule remain available; the successful source has a distinct immutable tag.

## Resource accounting and research decision

Hosted tests used 0.08 user CPU / 0.57 wall seconds and 17,240 KiB maximum RSS;
the producer used 14.53 / 14.70 seconds and 41,288 KiB; the independent audit
used 5.98 / 6.05 seconds and 117,092 KiB. These are verification resources,
not simulation timing, target hardware throughput or energy measurements.
No local numerical execution, new network, model download or engine edit occurred.

Property-specific abstraction completeness, filtered exact predicates and
rounding-cell methods are existing approaches. This result is a scoped
usefulness test and candidate query simplification, without an established
priority or practical speedup claim. The earlier finite planning gaps,
source correlations and selective-reference slowdowns remain unchanged.

Another network benchmark cannot overturn this particular zero-acceptance-gain
mechanism under the same assumptions. A useful next application must instead
declare a genuinely different observation, such as a comparison claim permitting
unequal data, and pay for its continuation and interval acquisition. Ordered
precision menus and other unexecuted extensions are outside this finite gate.
