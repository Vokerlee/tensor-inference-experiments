# A finite observer law passes; usefulness remains unmeasured

The specified digital dither convention has the intended centered conditional
error distribution on the complete tested phase domain. Its packed integer
observer also matches an independent native-word interpreter, and the explicit
rounding radius encloses its nonzero exact arithmetic error.

This establishes implementation premises, not a practical precision controller.
A constructed nullspace source has zero target error but positive observer
energy in every enumerated state. The added noise can therefore produce
unnecessary refusal even when the observation law is correct.

## Executed and retained evidence

[Run48898339690](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48898339690)
passed **23 tests** at source`5113aa34ed8f06cfaeca20ae8114662ac9ee5d70`,
tag`snapshot/finite-dither-observer-2026-12-12`. Independent replay checked:

- 65,536 distinct phase/dither pairs, each under six integer translations:
  393,216 scalar cells, including negative values and tie conventions;
- four complete conditional joint error histograms and four exact
  fourth-moment expansions, covering1,024 tiny source/sign/dither states;
- five convention/dependence/overload counterexamples;
- 574 FP32 output/radius words and the physical resource ledger.

Tests additionally reject a changed scalar cell, a corrupted joint error and
one changed native output word. The tiny exact means/fourth moments include
hand-derived answers, independently of those corruption tests.

[Complete evidence](statistics/2026-12-12-finite-dither-observer/) contains
the inputs, scalar code tables, joint reconstructions, energy samples, packed
bank, native frame, observation, descriptors, report and audit. Full JSON is
inside the capsule rather than duplicated beside it. Capsule26,858B SHA-256:
`48813d5be7b82cc7f31a5ce7b116cd0ebae5b57de158a9e147e4f8233eababb9`.
Report SHA-256:
`5b529ebab037324d176d28db14881d9a1706dc4d93760a52a0ef6f13fa029902`.
The exact final hosted log is reconstructible from the byte-only archive and
capsule; the complete failed initial log is retained separately.

No neural model, parameter interval or activation capture was downloaded.
All numerical work used the bounded standard hosted CPU runner with existing
owning package pins. Producer0.58s/46,760KiB RSS and auditor3.39s/52,724KiB
are reproducibility information, not accelerator time or energy.

## Precisely specified finite convention

For integer C, fixed block scale b=2^t, t<=8, and a=C/b, require
`|C|<=126*b`. The scale must be selected independently of the current sign
realization, using fixed weight bounds. Let u be exactly uniform over the
256 integers from-128 through127 and set

`q=floor(a+u/256+1/2)`,

`Vtilde=tau*(q-u/256-1/512)`.

Since256a is integer, the normalized error is a permutation of the256 odd
values from-255/512 through255/512. Its mean is zero, variance21845/262144
and fourth moment858949769/68719476736. The latter is below three times the
squared variance. These are exact finite-grid quantities, not continuous
uniform-noise approximations. The containing range prevents clipping.

The independent scalar replay uses Fraction evaluation and floor, whereas
the implementation uses integer division. The tiny joint replay reconstructs
errors by modular residues and separately enumerates independent error vectors.
Thus agreement is checked through different arithmetic constructions.

For the tiny joint example, fixed weight rows are(1,2,1) and(-2,1,1).
Two signs and three independent four-valued dithers yield256 joint states.
The scale is4 and its centered coefficient noise variance is5/4.

| Source D8 | Target energy | Mean observation energy | Second energy moment |
|---|---:|---:|---:|
|(1,-3,5)|0|175/4|67837/16|
|(1,0,0)|5|25/4|1297/16|
|Rows(1,1,0),(0,1,-1)|11|16|901/2|
|(0,0,0)|0|0|0|

Each second moment is at most three times squared mean. The nullspace case's
minimum observed energy is1/4 although its target is exactly zero. This is a
negative information control, not an observed network refusal rate.

## Counterexamples to silent substitutions

At a=1/2 with a four-point alphabet, replacing half-up with nearest-even
produces error bias-1/4. Omitting the centering term gives bias1/512 on the
256-point alphabet. Sharing one dither across two coordinates doubles the
tested energy from5/32 to5/16. Sign-dependent scale selection changes the
conditional variance, invalidating the claimed unchanged conditional law.
Clipping an overloaded example gives bias-3/4; the valid implementation
rejects this input before encoding. None is repaired by assuming unbiasedness
or quoting an analog dither theorem.

## Packed native arithmetic and physical cost

The constructed native case has M3,K517,N129 and63 observation directions.
Fixed weight-column L1 bounds choose compatible scales before the sign fixture.
The bank has63 coarse-code columns,63 full-signed dither columns,one centering
column andone padded zero column. All128 physical FP32 returns remain paid.
The observation is assembled as`Oq-Ou/256-O1/512` with specified FP32 operations.

Residual codes have magnitude at most64; bank codes include-128. A K256
partial has absolute sum at most2^21, making INT32 accumulation and FP32
conversion exact. Normal POT scaling, ordered FP32 tile merges and the two
final subtractions have explicit checks and an outward rounding radius.
The independent replay uses INT64 outer updates and cumulative FP32 merges;
a separate common-integer-lattice oracle computes the exact error.
The measured squared arithmetic error is
`1832063327/1125899906842624`, enclosed by the retained radius.

The fixture requires9 observation issues,2,304 LHS bytes,4,608 FP32 return
bytes and196,608 padded RHS programming bytes. Preparing its coefficients
costs630 high issues before any declared amortization. The fresh dither bank
has32,571 symbols; reconstruction is not assumed free. Assembly has378
subtractions and192 POT scales. These counters do not establish an integrated
schedule, whole-call capacity or energy improvement. INT8K256 remains a proposed
mode, distinct from existing FP8 support.

## Initial failure and comparison scope

[Initial run48898048353](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48898048353)
at`5ad06b854557095c7849de4bade91399689f15d1` passed21 tests and failed one:
a NumPy int32 exponent leaked into Python Fraction internals during exact
offline weight-norm preparation and caused an overflow. The fix converts the
exponent to a Python integer; a regression test checks both exponent types
and exact norm enclosures. The failed source has its own immutable tag
`snapshot/finite-dither-initial-2026-12-12`. No result was silently discarded.

Classical dither laws, randomized norm moments and controlled-quantizer
certificates are established prior art; see
[Wannamaker et al.](https://doi.org/10.1109/78.823976) and
[WitCert, Section4.2](https://arxiv.org/html/2607.28699v3).
This finite/native diagnostic does
not establish a new estimator, PRNG independence, a selected research topic,
neural quality or practical benefit. No unchanged-capture opportunity result
is implied. Exact multi-part coefficient representations remain relevant
strong controls before introducing extra observation randomness.
