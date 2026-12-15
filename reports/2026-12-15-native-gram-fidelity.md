# Native-reference fidelity and metadata-only model guards

The first frozen gate passed all 16 matrix pairs, 32 receivers, 64 candidate
profiles, two zero-data guard controls and nine retained damaged units.
Independent integer rounding verified all BF16/FP32 words, both reduction
orders, every recorded addition-rounding event, three different error
contracts and every guard decision. This is a fixed constructed corpus,
not trained-network prevalence, hardware conformance or an energy result.

## What the experiment separates

Two receivers can have the same exact Gram matrix while their native FP32
quantization errors differ. The exact Gram is the matrix of column inner
products; it determines the ideal Euclidean quantization loss, but does not
specify rounding during a receiving program.

The corpus uses a diagonal receiver and another obtained by a four-coordinate
orthogonal Hadamard transform. Both are stored in BF16. For dimensions 4 and
128, the declared exponents are `0,1,2,8,16,22,24,26`. Each source is
`(1,1.25,1,...,1)`. Two floor quantizers use steps 1/2 and 1/4; the latter
reconstructs this particular source exactly. The 128-wide cases append an
identity block, preserving the four-coordinate witness. Every matrix
coefficient participates in the producer's matrix products.

Three squared errors are retained separately:

- Ideal decoded quantization: the exact receiving product of the source change.
- Native reference: the quantized FP32 result compared with the same FP32
  implementation on the original input.
- Decoded reference: the quantized FP32 result compared with the exact real
  product of the original stored operands.

For exponent 26, both receivers have ideal quantization error 1/16 at the
coarse mode. Their native-reference errors are respectively 1/16 and zero
under both forward and reverse sequential reductions. At budget 1/32 the
native decisions differ despite identical Gram/source/quantizer inputs.
This establishes insufficiency of those mathematical summaries for this
native query, not a lower bound for every possible observer.

For the transformed receiver, decoded-reference error is 57/16 even with
the exact-operand reconstruction. Zero change against a native baseline
therefore does not establish agreement with a decoded real reference.
The large coefficient span is an adversarial control. Other reduction
reassociations and neural task effects are outside the claim.

## Sufficient guards and their incompleteness

The implemented guard sees current source/candidate exponent extrema and
version-bound static weight metadata. It tests a sufficient dyadic-unit,
integer-width and normal-range condition for exact standard FP32 products
and partial sums. It performs scalar metadata operations, without receiving
products. Original and candidate must both satisfy the guard before the
three error models are equated. Failing the guard means unresolved.

Of 98 observation cases, including the two primitive controls, the global
guard certified 32. Another 50 were unresolved despite exact observed
arithmetic, and 16 were unresolved with an arithmetic difference. Row
metadata certified 6,220 output rows, left 68 exact rows unresolved and
left 52 inexact rows unresolved. All successful certificates matched exact
decoded output values in both orders. These counts describe the corpus,
not false-negative rates on general networks.

Refinement by row metadata resolved all rows in 36 cases left unresolved
by the global guard. It requires more cached fields and row tests. No
complete/necessary exactness criterion is claimed. Primitive controls check
zero weights and zero source without fabricated exponent extrema.

## Paid observation and independent verification

A single weight pass prepares exponent/live-count metadata and updates the
weight fingerprint in the same pass. Runtime identity checks bind the cache
to format, shape and weight version. One current-vector pass obtains each
source/candidate observation; those three observations are reused between
the two alternative receivers in each comparison. Quantization remains a
separate pass. Guard evaluation occurs before the validation matrix products.

The recorded paired-corpus ledger, excluding the two zero primitives, has
262,400 weight words read during preparation, 3,168 current-vector words,
2,112 quantization input reads, 96 global tests and 6,336 row tests. The
guard performs zero receiving products. These are logical counts; they do
not predict target service, port pressure, cycles, physical storage or energy.
Static preparation, reuse and invalidation are part of the cost contract.

The producer uses struct-based binary32 operations and exact Fraction
references. The auditor imports no producer: it decodes BF16 words, forms
integer products, independently rounds products/additions to 24 significand
bits with ties to even, constructs IEEE words and checks all exact references
without first rounding them to FP32. Every loss and budget flag is rebuilt.
Nine complete damages cover paired coverage, Gram entries, native decisions,
decoded-reference loss, row metadata, cached version, rounding event, output
word and a guard flag.

## Provenance and limits

All three sources were frozen before the first hosted push at
`a373db219a97fe5075984b0223f37e177384111c`, tagged
`research/native-gram-fidelity-source-20261215`. Protocol SHA-256:
`0e3573138fed7d390fb95fc986972187704aae2c4a82b4d3e3cfbfd0b9bc6010`.
Schema-addendum SHA-256:
`4bf62c57c99abe4937201ea86fd0d281375aa261e8a07d0e4d5965ed4555f96b`.
[Run 49429730535](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49429730535)
passed on attempt one; no previous gate was rerun.

[The evidence directory](statistics/2026-12-15-native-gram-fidelity) retains
the complete eight-member 55,118-byte capsule, full hosted log and
source/member-bound manifest. The capsule preserves 2,206,373 raw bytes;
SHA-256 `3ba4761f786ea52a0a3b22e4788053eeef54b0a0ebacf1074a02e077135dccdb`.
No raw duplicate was retained. Producer/auditor CPU user times were 2.99/1.66
seconds, wall times 4.61/1.67 seconds and peak RSS 21,304/29,300 KiB. These
are different verification tasks, not speed comparisons or target times.
Python 3.12.16/stdlib ran on bounded standard hosted CPU: 180 CPU seconds,
210 wall seconds and 512 MiB virtual memory per process, ten-minute job limit.
No models, additional packages, caches, artifacts, paid hardware or local
numerical execution were used.

Generic floating-point noninvariance, exact dyadic accumulation and guarded
execution are existing apparatus. This result does not establish a new
framework or a general affordable receiving-quality oracle. It provides
finite controls for studying which reference and model a runtime decision
actually preserves. Native tensor-core arithmetic needs its own contract;
a name such as FP32 does not prove equivalence to the two scalar reductions.
A useful next step must improve a declared decision capability at paid cost,
rather than merely increase guard-case counts.
