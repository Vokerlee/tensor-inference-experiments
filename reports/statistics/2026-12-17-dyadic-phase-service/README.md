# Paid phase delivery and verification in exact return schedules

The [exact return partition study](../2026-12-17-dyadic-reduction-partition)
used a low-order phase bit of the unknown remainder to certify
that a proposed emitted prefix cannot complete exactly. This study
places the bit on a declared timeline. It matches the earlier
range and free-phase schedules on the same captured GEMM, SANA
and paired Wan cases, then charges three resources: optional
bitplane reads, packed AND/parity probes, and delivery of the
observation. Guard decisions have a separately declared lane
service rate. A shared-return variant reserves the same
nonpreemptive link used by the normal returned values.

The phase of a suffix in its finest lattice is the XOR of the
atom phases on that lattice. Its observation is ready at the
latest required atom delivery, ignoring atoms whose grids are
coarser. A candidate that can fail in several lanes may act as
soon as any one rejecting lane's evidence is delivered. The
audit assumes the signed ranges and lattice exponents are known.
It discards the low-order phase until the delivery event, and
does not consume its value in an earlier decision.

## Costs of checking too late or on the critical path

For the three repeated timing profiles at zero observation wait,
the following totals cover 5,724 schedules. These are service-model
events; the circuits and rates are declared.

| Observer profile | Completed traces | Returns on later-abandoned traces | Portion paid for phase |
| --- | ---: | ---: | --- |
| Paid range control | 3,894 | 6,257 | No phase |
| Instantly available free phase | 3,895 | 5,785 | No modeled overhead |
| Tap at matrix return | 3,894 | 6,257 | Probe and delivery |
| Tap four ticks before return, free guard | 3,894 | 6,090 | Probe and delivery |
| Tap four ticks before return, paid guard | 3,785 | 5,904 | Probe, delivery, and evaluation |
| Independently read bitplane, paid guard | 3,778 | 6,172 | Weight read, probe, delivery, and evaluation |
| Eight-lane independently read bitplane | 3,852 | 6,044 | Sparse weight read and paid guard |
| Cancellation inside return slack | 3,894 | 6,017 | Probes, delivery, and a slack-only guard |
| Cancellation with prefiltered phase work | 3,894 | 6,017 | Only unexcluded probes and messages |

The tap at return suppresses no launch, even though using all
actual suffix bits earlier would refute a candidate in 496 checks
which proceed in that run. The early tap with a paid guard loses
137 of the original completions and gains 28 other completions.
A lower count of returns alone can therefore reflect extra
source expiry. It cannot be treated as a gain in throughput.

For cancellation-only, select the baseline group, and check its
phase only when even the worst allowed checking duration leaves
the same commit and return in the current calendar. A proof of
incompatibility cancels the attempt. Otherwise the baseline
launch has the same arithmetic effect and continuation time.
All 3,894 completed baseline traces and their completion times
are preserved at zero wait, with 240 fewer returns on abandoned
attempts. The observed benefit uses an independent phase service.

## Removing phase work before reading the bitplanes

An encoded prefix interval bounds its positive and negative sign
masses, even if its atoms are regrouped. Try one possible total
in each binary phase class of the suffix interval. If the
absolute sum bound for both witnesses is within the available
significand width on the common lattice, either phase would
admit a continuation to this necessary arithmetic check. If
only one phase class is possible from the interval itself,
the bit supplies no further restriction. Neither test needs
the actual parity. The scheduler retains just the atom-and-lane
phases needed for cuts which survive this filter.

An independent timing test removes all phase work when the
prefetch could not be used by a slack-only check. Under this
pipeline with a fixed return duration $h$, lookahead wait $H$,
and at least one local tick, hiding a positive check duration
requires it to be at most $h-1-H$. When the launch wait is
clamped by an imminent source expiry, it has no spare positive
ticks. No earlier return can hide the first group's check.
These restrictions are applied before scheduling producer jobs.

| Zero-wait cancellation | Word probes | Phase delivery bytes | Check ticks | Returns avoided |
| --- | ---: | ---: | ---: | ---: |
| All phase jobs | 1,671,808 | 77,548 | 1,264 | 240 |
| Phase prefilter and timing gate | 239,268 | 10,064 | 477 | 240 |

The prefilter keeps the same emitted cuts, dispositions and
return times in the matched schedules. With a one-tick wait,
the timing gate eliminates all phase jobs in these profiles
because none of the paid checks can fit. In that case the
unfiltered producer would issue 1,707,648 word probes and
78,816 bytes of metadata without any check taking place.

Even the prefiltered observer emits 10,064 bytes of metadata
for 2,484 bytes of avoided returns in the zero-wait replay.
A byte of internal metadata and a byte on a normal result port
can have different energy costs. If only these two terms are
compared, the return-byte price has to exceed the metadata-byte
price by a factor of about 4.05. Probe, range-mask generation
and check energy tighten that comparison. These observations
were also generated ahead of their decisions under the modeled
lead. No device energy or whole-network speedup is measured.

## Reproduction

The [first replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50052201833)
checks the delivery calendars and fixes the frozen baseline.
The [second replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50052528808)
adds the priced range and sparse sidecar.
The [slack controller](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50052720927)
checks the completion-preservation property.
An [initial mask control](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50053496556)
used a prefix interval in which the early cut really was informative.
The [corrected control and arithmetic mask](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50053562780)
preserve a potentially rejecting phase only where it can change
the interval check. The
[final replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50053797466)
also skips jobs which cannot fit the timing contract. It
checks 6,154 exact timing and availability controls, matches
199 geometry fixtures and 1,908 source/format/receiver rows,
and records 148,824 replayed service profiles. The
[archive](index.json) binds the outputs, overlap checks,
all six logs, and 116 source and input objects.
