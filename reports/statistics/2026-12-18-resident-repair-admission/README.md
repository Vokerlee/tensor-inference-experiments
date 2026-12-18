# Admission of a resident repair from completed base products

The [source-correction replay](../2026-12-18-cohort-residual-support)
found 21 of 24 captured GEMM pairs where one resident INT8 repair
packet after an E2M1 base achieved relative RMS error at most
1/16 at both outputs of the diagnostic RMSNorm. This audit asks
whether a decision can be made after the three base K256 issues
and before issuing that fourth packet. It uses the same fixed
K768/N128 map and reproduces all 21 measured passes.

## What the base products can certify

For each K256 packet, decompose the unknown output-error source
residual into a component along the already used activation code
and an orthogonal remainder. The first component can be mapped
using the completed base partial. The remainders use prepared
spectral bounds for all subsets of the three packet matrices.
Likewise, project the proposed repair vector onto its packet's
base codes. This estimates the repaired output norm without
evaluating the repair issue. The bound uses the greater lower
norm of this estimate and the magnitude-only control, and the
smaller of the two error radii. All decisions use only data
available at the declared boundary. The audit evaluates the
repair and reference independently to check the result.

The partial-based bound improves on the magnitude-only check
in 16 of 48 rows. It admits zero pairs. The median relative RMS
upper bound changes from 0.27689 to 0.27637, while the median
measured error is 0.04534. The proposed observer retains up to
three N128 FP32 partial vectors per row if they are materialized
separately, and requires their vector combinations and norms.

## Finite inputs with indistinguishable observations

The relaxed control first rotates unobserved residuals on spheres
orthogonal to the base codes, holding their energies fixed.
It finds a violating alternative for all 45 measured-passing
rows, even when supplied the true corrected output. The finite
test then permutes original source values inside equal-code
classes on unrepaired packets. The latter preserves packet peaks,
covering scales, base codes, per-class residual histograms, squared
residual energies and their signed inner products with the codes.
The repaired packet is left as captured and the cohort's packet
choice is checked again. The base partials and the corrected
candidate are identical. Weight-relative placement of the
residual values changes the wide result.

Of 288 finite trials, 269 keep the chosen repair packet.
They expose a failing alternative for 44 of 45 passing rows
and for at least one row of every one of the 21 passing pairs.
Every such row and pair has a failing repair alternative for
which E4M3FN still passes. In pair 2, the first row's relative
RMS is 0.04257 and the indistinguishable alternative reaches
0.11961, above the 0.0625 limit. An observer restricted to
the preserved state cannot safely accept the workaround on
these matching signatures.

This evidence applies to an observer that sees those moments and
the selected packet. Full per-coordinate residuals or additional
weight-aligned observations can distinguish alternatives. The
pair selector's intermediate per-packet scores are not held fixed.
The generated examples test the observation contract on finite
inputs. They do not measure how often such pairs occur naturally.

## Source service and the failed prefix

After paying 390 B and three base issues, the policy sends a
259 B repair on success or sends the complete 774 B wider source
on rejection. To use less source traffic than the E4M3FN baseline,
its success rate needs to exceed 390 / (774 - 259), or 75.7%.
Each successful row uses four issues and each fallback row uses
six, compared with three in the baseline. This assumes the repair
can reuse its prepared RHS. The schedule models separate source,
array and observer service with a cap on active row records.

At one tick per issue, one tick per guard and four active row
records, the 48-row completion times are:

| Source B/tick | Always E4M3FN | Correct choice before base | Correct choice after base | Actual guard after base |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 2,355 | 2,019 | 2,211 | 3,555 |
| 64 | 627 | 543 | 627 | 963 |
| 256 | 195 | 191 | 208 | 296 |

The perfect-information controls use the observed pair verdicts.
The late control charges the same speculative prefix, guard and
fallback as the implemented bound. It wins in 23 of the 80
service profiles, ties in five and loses in 52. The implemented
guard falls back on every pair and loses in all 80. If the
fallback can reuse the base computation, its byte and issue
equations change. That requires an explicit representation with
compatible narrow and wide arithmetic.

## Reproducibility

The [final hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50217888048)
checks nine directed controls, 24 captured pairs, 288 finite
perturbation trials and 80 modeled service profiles. The final
run agrees with the preceding successful audits on their
overlapping observations and decisions. The first run exposed
a list-indexing error in the spectral bound before the numerical
replay. A directed control covers the corrected path.
The [archive](index.json) binds 192 source and capture objects
and all four hosted logs.
