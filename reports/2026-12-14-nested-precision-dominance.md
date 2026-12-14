# Finite BF16/FP8 receiving-error dominance

The first hosted run matched the declared receiving-error ordering criterion
on all **114,411** finite profiles for eleven receivers. It includes a
non-diagonal positive case, an equality boundary, a sharpness counterexample
and a three-coordinate failure despite every pairwise restriction passing.
This verifies the frozen finite cases, not all matrices or a new general theory.

## Fixed numerical question

Each source coordinate is one of the128 BF16 values `s/128`, `128 <= s <=255`.
Coordinates vary independently. E4M3FN and E5M2 use fixed scale zero and
nearest ties-to-even, with no clipping or subnormal issue on this domain.
Both actions use the **same decoded receiving matrix** V. The query compares
their squared Euclidean output errors relative to the real product Vx.
Changing weights between formats, source constraints or native arithmetic
requires another contract.

The128 scalar inputs generate exactly33 distinct error pairs, in units1/128:
`(t,t)` for `-8 <= t <=8`, and `(-t,16-t)`, `(t,t-16)` for `0 <= t <=7`.
Each pair has an actual source representative. Every tuple of these pairs
is attainable, and its receiving-error contrast depends only on that tuple.
Enumeration therefore completely reduces the declared source cube for each
receiver; it is not random source sampling.

The tested analytic criterion, with `G=V^T V`, is
`Gii >= 8 sum(j != i) abs(Gij)` in every row. Each failed row i supplies
actual source units `si=151`, `sj=192+8 sign(Gij)`, whose coarse-minus-fine
loss is `32*(Gii-8*rowsum)/128^2`. The arbitrary-dimension proof and priority
are separate from this finite numerical validation. Diagonal dominance,
quadratic losses and robust/conic descriptions are established tools.

## Complete finite results and controls

| Receiver | Profiles | Criterion / complete enumeration |
|---|---:|---|
| Zero and scalar | 33 each | Both pass |
| Diagonal2 | 1,089 | Pass |
| Non-diagonal equality boundary | 1,089 | Pass, margins `[0,1]` |
| Non-diagonal strict case | 1,089 | Pass, margins `[20,21]` |
| Positive and signed failures | 1,089 each | Both fail; minimum numerator−384 |
| Factor sharpness | 1,089 | Fails; factor7 would wrongly pass |
| Rank-deficient3 | 35,937 | Fails |
| Diagonal3 | 35,937 | Pass |
| Pairwise-only3 | 35,937 | Every pair passes; complete comparison fails |

For the last row, `V=[[10,1,0],[0,10,1],[0,0,10]]` has Gram diagonal
`[100,101,101]` and adjacent off-diagonal entries10. Each pairwise restriction
satisfies the criterion, but the middle row of the complete matrix has
margin−59. Source `(200,151,200)/128` gives loss difference−59/512.
Here a restriction discards outside residuals; this is not a counterexample
to a pair certificate that correctly accounts for unknown outside errors.

The producer decodes finite FP8 codebooks with exact rational arithmetic
and evaluates integer Gram quadratic forms. The auditor imports no producer
code: it independently rounds on integer grids and computes direct receiving
products for every profile. All gap histograms, stream fingerprints, extreme
source representatives, row margins and constructive failures are compared.
The capsule retains those complete histograms and fingerprints, rather than
one serialized row for each profile. Missing sources, false sharpness and
pairwise claims, a changed histogram count and a corrupted native word were
all rejected in five explicit fault tests.

## Declared native witness

A128-output receiver has256 columns with weights
`V[o,k]=(-1)^popcount(o & (k mod128))`. All weights are exactly representable
in both FP8 formats. Its source is192/128 everywhere except positions0
and128, which are151/128 and200/128. The BF16 reference uses two K128
issues and merges their FP32 partials; each FP8 action uses one K256 issue.
All three paths return128 FP32 outputs. There is no M128 constraint.

The producer explicitly rounds every product and addition to FP32. The
auditor independently uses integer numerator sums and verifies an absolute
numerator bound below2^17, making every operation in the declared graph
exact in FP32. All source values, both FP8 code vectors and all128 outputs
of every path are retained. The E4M3 squared output error is225/128; E5M2
has1/128. Its coarser significand is better on this input because the errors
cancel. This is a specified arithmetic graph, not conformance evidence for
an unspecified accelerator.

Both FP8 actions occupy8bits and share the K256/N128 shape. Their choice
does not itself save bytes or issues. The reference/FP8 issue shapes are
declarations, not measurements of target cycles or energy; conversion,
RHS service, memory, observer and result costs are not measured here.
Nor is this a learned-network prevalence or final-task accuracy experiment.

## Reproduction and retained provenance

Immutable source tag `research/nested-precision-dominance-source-20261214`,
commit `9c2c62286fdcbb9aa9eceb626d7c732045a347e4`;
[first successful run49315540344](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49315540344),
job151744445259, attempt1, push event. Source and protocol hashes were recorded
locally before the validation branch push. No numerical code was run locally.
Pinned Python3.12.16 and the four workflow source files require no packages,
models, parameter download, GPU, submodule checkout, cache or artifacts.

```sh
python scripts/nested_precision_dominance.py \
    --output results/nested-precision-dominance \
    --protocol-sha256 9ed96080b42e303663eed5e0362fd5816744ce311dde59e87cdf7a184ae3d1c1
python scripts/audit_nested_precision_dominance.py \
    results/nested-precision-dominance \
    --protocol-sha256 9ed96080b42e303663eed5e0362fd5816744ce311dde59e87cdf7a184ae3d1c1
```

The output directory must be fresh. The hosted workflow caps each numerical
stage at512MiB,180CPU/210wall seconds; the complete job at10minutes.
Producer/auditor used0.71/0.72CPU seconds and1.67/0.73wall seconds, with maximum
RSS18,700/18,788KiB. These are verification resources, not inference performance.

[Complete five-member capsule](statistics/2026-12-14-nested-precision-dominance/evidence.zip)
contains154,913 uncompressed bytes in23,164 compressed bytes.
[Full terminal log](statistics/2026-12-14-nested-precision-dominance/hosted.log.gz)
retains58,805 original bytes; the [manifest](statistics/2026-12-14-nested-precision-dominance/manifest.json)
binds all source files, protocol, members, job and hashes. No failed run,
unreported rerun or changed-source retry preceded this result.

The useful outcome is a stronger finite-domain classification and a concrete
composition failure. Building a full Gram costs O(NK²) with O(K²) storage;
this is not proposed as a cheap extra runtime GEMM. Practical input-dependent
selection still needs a paid observer and a meaningful quality/cost contract.
