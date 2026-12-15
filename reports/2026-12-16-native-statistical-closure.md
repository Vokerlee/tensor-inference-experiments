# Native rounding errors are not determined by input covariance and scalar marginals

The exact finite check passed on frozen source
`ce538af041ba2210a226d2287c7cf2475aaeccb3`, hosted run
[49650961094](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49650961094),
job152923306567, attempt1. It reconstructs 22 source-law families and all1568
ordered source/probability/code/error records, four large-width population
cases, a separate two-level decoder example and a finite stochastic control.
An independent auditor imports no candidate module and regenerates every
scientific field. Eight deliberate corruptions are rejected.

## Numerical contract

The native-format family uses the four BF16 values
`{-129/16, -127/16, 127/16, 129/16}`. The actual block maximum selects the
containing power-of-two E4M3FN scale `1/32`. Exact FP32 normalization gives
magnitudes254/258, and nearest-even E4 conversion maps both to256, decoded
as8 in source units. The four words lie strictly inside their E4 rounding
cells; clipping, subnormals and ties are absent.

For a fixed receiving matrix `W`, the reference is real multiplication of
decoded operands. No native accumulator, RHS-conversion or whole-network
quality guarantee is inferred. Width128/256 refers to source-vector examples,
not an imposed M128 dimension or a physical energy measurement.

Independent and constructed coupled source laws have the same zero means,
input covariance `(64 + 1/256) I`, complete coordinate marginals and scalar
rounding distortion `1/256`. The coupled law retains a common error sign
with a specified coordinate orientation. Source decorrelation therefore does
not remove its error covariance. All prescribed small supports are enumerated;
the 128/256 cases independently check exact binomial populations and moments.

For the SAME all-ones receiving row, the large cases give these exact expected
squared errors. These are finite reference calculations, not neural averages.

| Width | Independent source | Coupled, equal orientation | Coupled, alternating orientation |
| --- | ---: | ---: | ---: |
| 128 | 1/2 | 64 | 0 |
| 256 | 1 | 256 | 0 |

An all-ones receiver is itself cheaply evaluated by a residual sum. The example
does not establish an impossibility for every live observer. Current-block
histograms or indexed observations need not agree between the source laws.
The result concerns the stated ensemble covariance and coordinate marginals.

## Primary-model controls

A separate four-point two-level example satisfies the checked zero-mean,
input-decorrelation and scalar centroid conditions, but its exact linear
projection gain has nonzero off-diagonal entries. Identity decoding has MSE
`1/2`; the declared real two-by-two decoder reconstructs every support point
with MSE0. All three contiguous scalar partitions are checked, so the scalar
quantizer is optimal among two-level scalar quantizers for that marginal.

The check isolates the non-Gaussian diagonal-closure inference. It preserves
the distinction between the exact general projection and stronger assumptions
needed to simplify it, discussed in the
[Bussgang lecture notes](https://arxiv.org/html/2005.01597v1).
The corresponding assumptions and inference in
[nonuniform task-based quantization](https://arxiv.org/html/2208.07525v2)
must be checked before transfer. This is not a reproduction or rejection of
all reported experiments, Gaussian cases or optimization results in that work.

The stipulated adjacent stochastic converter has exact probabilities7/8 and
1/16, source-unit variances7/256 and15/256 and their marginal average11/256.
For each of four probability pairs the auditor enumerates all65536 uniform
16-bit words and reversals; the pair covariance is zero. Different pair words
are assumed independent. This is a declared finite law, not GPU instruction
conformance. Stochastic rounding pays additional scalar error and randomness;
it is not uniformly preferable to nearest rounding. Per-input and ensemble
quality contracts remain distinct.

## Evidence, provenance and limits

[Complete evidence](statistics/2026-12-15-nonlinear-statistical-closure/README.md)
contains the original 25491-byte four-member ZIP and full86245-byte job log,
with immutable Git identities and six source/input hashes. There is no unpacked
duplicate. The first successful version, run49641057765, is retained separately.
Public revalidation removed only an administrative protocol field and updated
its checksum constants; every scientific field and the complete case-record
payload agree with that first version. Inputs and claims were not retuned.

The producer used0.7056597919999987s/18948KiB; the auditor used
0.5511469030000029s/25320KiB; corruption checks used
0.7118585129999957s/28028KiB. These are host verification resources, never
hardware latency, energy or achieved inference speed. Only ordinary hosted
CPU and Python3.12.16 standard library were used, with memory/time bounds.
No models, packages, GPU, cache, artifact service or local numerical replay.

The general attainable-covariance-hull proof, its sharp dimension boundary
and a continuous-density extension are outside this finite execution. No
trained-layer prevalence or scientific-priority claim is established.
Useful consequences still require a paid observation/controller comparison
against static error bounds, direct residual observations, independently
centered rounding and an unchanged higher-precision implementation.

## Reproduction

Use the immutable source tag
`snapshot/nonlinear-statistical-closure-public-20261216` and its checked-in
workflow. The source protocol SHA256 is
`a3202a4d751946e3951283f316e75d48a00cf58aa3998ec1b4f8b485b71eea3d`.
The workflow specifies all three commands and the source manifest. Public
master source files match that snapshot; its revision remains the provenance
of the archived outputs. `verify_evidence_git.py` checks preservation of both
ZIP and raw log; it does not rerun or certify the scientific calculation.
