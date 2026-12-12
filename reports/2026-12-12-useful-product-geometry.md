# A past ordinary-product key reduces source residuals but adds no bound admissions

Adding one previously processed activation vector to a current affine correction
reduces residual source energy whenever a key is available in this saved corpus.
However, even free exact cache values and oracle selection add **zero** precision
admissions under the tested scalar output-error bound. Park this particular
single-key/bound combination before implementing a native cache controller.
This does not establish that actual corrected outputs or final-network results
cannot improve.

## Computation and strong controls

Let W be the fixed complete n-by-k receiving matrix, x its current source,
q the unchanged rounded source, and e=q-x. A necessary ordinary low-precision
product approximates Wq. An earlier uncorrected product under source v provides
a cache value approximating Wv. Correcting the current result by a multiple
of that value can remove the corresponding component of e without another
receiving GEMM. This classical linear identity is not a novelty claim.

The strong source controls are

```text
Eraw = ||e||²
Ecurrent = min_a ||e-a*q||²
Eaffine = min_a,b ||e-a*q-b*1||²
Ej = min_a,b,c ||e-a*q-b*1-c*qj||², j<i.
```

The vector1 has k entries equal to one. The scalar coefficients minimize source
energy only. Current-key rescaling and a prepared constant-direction product
are strong existing controls, not new contributions. Every additional key is
an earlier captured code vector at the SAME bit precision and fixed W version.
The experiment does not grant a high-precision product or a residual-product
label that ordinary execution never computed.

For a complete receiving matrix, the inherited conditional scalar coefficient
gamma bounds its squared operator norm. The optimistic output test is
`gamma*E <= epsilon²*||W*x||²`. The saved true-output norm is an unpaid offline
denominator. Gamma is the minimum of the parent's exact Frobenius coefficient
and its IEEE-model Gershgorin enclosure; the parent's arithmetic assumptions
remain necessary. No numerical eigvalue is promoted to a rigorous certificate.

Actual finite values require additional allowances. If the current product is
Wq+xi and a cached value is Wv+d, scalar correction c gives the error
`W(e-c*v)+xi-c*d`; zero source remainder does not remove xi or d. Multiple
baseline/cached directions have analogous terms. The implemented test explicitly
checks a nonzero cache defect. Corrected served outputs cannot be reused as Wq
under the original key.

## Population, availability and exact replay

Reuse all eight full-output groups from ConvNeXt V2 and SANA:352 selected source
rows, with128-by768 sources/192 outputs or16-by2880 sources/1152 outputs.
BF16 source values, fixed prepared W8 receivers and G256 containing POT grids
are unchanged. Bits4,6,8 give1056row/bit cases. Valid tails and complete N are
retained;16 source rows are not padded to128. No parameter download, model run,
receiving product, eigensolve or random draw is needed.

The producer computes exact integer SOURCE Grams solely as an offline research
diagnostic. The independent auditor decodes source bytes separately, performs
literal integer dot products and rational Gram elimination, and imports neither
producer nor core. All50928strictly past single-key fits, coefficients and
residualized-key squared norms are retained. Rank-deficient, zero and tied cases
use exact branches, without a numerical near-zero tolerance or negative clamp.

Prespecified lags1,8,128 operate in SELECTED row order. For row i, the latest
allowed key is i-lag; an optimistic oracle also selects the best earlier allowed
key, with earliest-index ties. No eligible key falls back to Eaffine. ConvNeXt
capture rows are subsampled; omitted rows are not invented. These lags do not
measure systolic latency or guarantee that the needed product has returned.
Real source retention, completion ownership, stalls and output correction ports
would need a later schedule and memory model.

## Results and decision

For every case and each of the three precisions, latest and best-prefix keys
strictly reduce Eaffine when eligible:127rows per ConvNeXt group and15 per SANA
group at lag1;120 and8 respectively at lag8. Lag128 has no eligible key in
these captures. A positive energy reduction alone therefore does not establish
an operational benefit.

At all prespecified local budgets0.5%,1%,2%,5%, Eraw, Ecurrent, Eaffine, latest
and oracle-best single-key residuals yield zero admissions. Thus the additional
key adds no decision benefit under this scalar-bound contract even with free
exact values, correction arithmetic, constant-direction preparation and key
selection. This is a fixed-corpus opportunity result, not a uniform class
impossibility or an estimate of actual task-quality failure.

Do not implement this particular scalar-bound cache policy or rescue it with
another threshold/model sweep. Joint many-key spaces, receiver-aware correction
and consumer-quality contracts are different questions. They need strong
comparators and paid finite arithmetic, state, selection and readiness; this
screen proves neither their usefulness nor their exclusion. Generic runtime
product reuse already has software and hardware prior art, while calibrated
activation-residual low-rank compensation is another established comparator.

## Execution and reproducibility

[Run48951349579](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48951349579)
passed five tests, producer and independent complete replay at source
`fb94681842e89e8f7e5041cf76c948187c1bcaeb`.
[First run48951182920](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48951182920)
passed those same numerical checks but failed only at final log export because
the uncompressed report exceeded8MiB. The packaging-only fix compresses without
loss after the audit. The successful report reconstructs the first report
byte-exactly by changing only experiment revision, checked against the first
auditor hash. Both complete logs and the reconstruction recipe are preserved.

[Complete statistics](statistics/2026-12-12-useful-product-geometry/README.md)
retain every fit and the independent audit. All work ran under the bounded
hosted CPU route; its duration is not target-chip time or energy. No engine,
model wrapper, new package pin or network-quality claim is introduced.
