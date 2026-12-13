# Context-independent rounded-block summaries: finite verification

A complete fixed-grid test validates an exact block summary for every admitted
incoming accumulator. A separate positive-tape family has identical ordinary
block sums and histograms but distinct continuation functions after a binade
transition. This tests the information needed by a reusable block description;
it is not a new inference benchmark or a measured speed/energy improvement.

## Reproduction and complete evidence

Source `74ec97e5e3464872b0894de37785d79edf528703`, tag
`research/continuation-summary-bounded-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49052416162).
All eleven tests passed, including corrupted domains, wrong parity, changed
source order, saved-output corruption and missing order words.

[Evidence and commands](statistics/2026-12-13-continuation-summary/README.md)
preserve every prescribed tape/query, exact domains, independent audit, complete
logs and six executed-file hashes. Python 3.12.16 standard library only; no model,
weights or external package. The isolated hosted process limit is 256 MiB.
No numerical replay ran in the low-disk local workspace.

## What the two tests compare

The summary uses two parity branches. Each stores a displacement and a complete
admissible interval of incoming integer accumulator codes. Leaf preparation and
ordered composition account for nearest-even ties and every intermediate result
remaining strictly inside one normal binade. The balanced preparation does not
know which incoming accumulator will later be requested. Accepted queries read
the summary; unsupported contexts are rejected. Product availability, preparation,
staging and fallback remain costs. Six integer fields are not a measured physical
storage optimum or a complete GEMM implementation.

The second family concatenates six-term positive blocks `(1,2,2,1,1,1)` or
`(2,1,2,1,1,1)`. They have the same multiset and sum. All zero-initialized
reductions remain exact, but later accumulator choices can make their rounded
continuations differ. Small groups enumerate every binary block-selection word
and every prescribed later context.

| Check | Coverage | Result |
|---|---:|---|
| One-binade summary | 156 tapes, 2,340 queries | 2,132 admitted, 208 rejected; exact complete domains |
| Small two-binade families | 780 tapes, 5,940 queries | Every prescribed continuation and complete-family distinction verified |
| FP32/BF16 lifting | 62 selected words, 1,364 queries | All native and post-suffix BF16 results verified |
| Total two-binade family | 842 tapes, 7,304 queries | No mismatch |

The independent auditor imports neither summary nor producer. It rounds exact
rational values using an independently derived binary exponent/significand rule
and checks every intermediate domain. The producer's positive family instead
uses integer-code rounding. Complete small binary groups have one distinct
continuation signature per word. The FP32 group is selected coverage, not an
exhaustive enumeration of its 2^21 possible words.

The family query ledger contains 421,072 logical native additions, and the grid
ledger 6,450. These counts exclude other checks, repeated scaled paths and
administration; they are not total auditor operations, simulator work or cycles.

## Native-format boundary and interpretation

The fixed lifting uses 126 positive BF16-representable product terms plus two
zeros, FP32 accumulation and all-one BF16 receiving columns. A common scalar
subtraction followed by BF16 conversion preserves the tested distinctions.
Converting to BF16 before that subtraction coalesces them instead. The position
of the actual data boundary therefore changes what must be preserved.

The N128 panel has identical columns: this is a shared-column mathematical
lifting, not 128 independent measured GEMM columns or an array simulator run.
A real receiver needs its own arithmetic graph and costs. No native INT mode,
changed output bandwidth or neural prevalence is assumed.

Distinct continuation signatures support a storage restriction only when one
summary must support any later declared context and cannot access the ordered
tape again. Source-dependent code tables, identifiers and hashes also carry
information. Available operands, further probes, a known single context, relaxed
accuracy or a different observation contract change that problem. This report
proves neither a general replay-work lower bound nor the general state theorem.

Associative scan/recurrence lifting, functional compression, optimistic ordered
summation and stagnation are established baselines. The contribution status of
this particular format-dependent construction remains unestablished. Earlier
negative timing results for actual-state tie-mask replay are not overturned.

## Failure retained and resource scope

The [first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49052276010)
passed eleven tests but failed before campaign generation: Git could not create
threaded index workers under the process memory cap. The repair restricts index
and preload threads; it changes no arithmetic case or memory limit. Its complete
failure log is retained alongside the successful log.

The successful producer used 0.33 CPU seconds / 0.35 wall seconds and 21,376 KiB
peak RSS; the independent audit used 7.91 CPU seconds / 7.92 wall seconds and
19,320 KiB. These are bounded verification-resource observations, not simulator
acceleration, throughput or target-device energy measurements.
