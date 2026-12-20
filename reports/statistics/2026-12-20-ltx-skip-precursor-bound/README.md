# Can an early matrix-input norm certify a narrower LTX skip?

The [SANA continuation replay](../2026-12-20-sana-skip-continuation-budget/README.md)
showed the difference between knowing a late addend and assuming
it ranges over finite BF16. This transfer tests a different
matrix-vector branch. It uses captured LTX attention-output and
final feed-forward projection inputs, their skip and gate, and the separately
audited fixed-W8 reference projection and norm metadata in the
[LTX archive](../2026-12-02-ltx-causal-projection-risk/README.md).
The W8 matrix and its reference output are a research
substitution for the native projection. Input, skip and gate
are taken from the native capture. The archived native output
plays no role in the decision or validation of the W8 contract.

## Early versus late range information

Fix four blocks, pairs of denoising steps and four evenly spaced
rows per call before the experiment. Keep the matrix branch and
gate exact with respect to the declared W8 branch. The candidate
only changes the stored skip. Test three early range bounds:

- A row L2 norm multiplied by an upper bound on the spectral
  norm of each output panel. Each output column is bounded by
  the spectral norm of its panel.
- The sum across K groups of the product of each input-group L2
  norm and its weight-block Frobenius norm.
- Their tighter combination using the same input-group descriptor
  to also bound the row norm.

The reductions and archived weight metadata round outward to four
bytes. Bound an allowance for FP32 accumulation by multiplying
the matrix magnitude bound by (1+gamma_K), since the same
positive bounds also dominate the sum of absolute products for
a column. The archived reference computation uses FP64. Propagate
the upper bound through BF16 projection rounding, the maximum
absolute gate per panel and BF16 multiplication rounding. The
first possible decision using these input norms is after the
projection argument has arrived. A skip write made before that
point cannot assume the observation is ready.

Round each bound upward to the next public cap in the declared
menu. Above the largest cap, use all finite BF16 continuations.
Compute the exact bounded residual increment as in the SANA
replay, and select raw, INT8 or INT4 on the same row budget.
Check the bound and the finite receiving result for every row.
Compare with the same cap menu using the actual late peak and
with an oracle using the actual finite receiver error.

## Storage and service charges

Compare 32-byte aligned panel storage and use the resident raw
skip as the static control. Charge one or all input-group
descriptor words with 32-byte alignment, plus its write and
read on the single-path byte comparison. Static weight metadata
can be reused across rows and its footprint is listed separately.
Each early decision needs a reduction over all K inputs, either
on the existing stream or with an additional (2K)-byte input
read. The byte comparison omits reduction cycles, a second skip
read and simultaneous raw/packed allocation. It gives transformed
panels their write plus late read and raw panels only their late
read. These assumptions favor compression. The calculation
gives no device timing or end-to-end video quality guarantee.

## Results

The 32 rows provide 1,024 N128 panels. The raw skip occupies
8,192 B per row. Every certified row satisfies the sampled
finite residual check.

| Source of range or error | Rows with net capacity saving at 1/128 | Median saving at 1/128, B | Rows with net capacity saving at 1/256 | Median saving at 1/256, B |
| --- | ---: | ---: | ---: | ---: |
| Early row norm | 2 | −32 | 0 | −32 |
| Early K-group norms | 0 | −160 | 0 | −160 |
| Early joint bound | 2 | −160 | 0 | −160 |
| Late actual panel peak | 32 | 1,824 | 32 | 720 |
| Future-aware error oracle | 32 | 2,352 | 32 | 1,152 |

The two positive row-norm decisions at 1/128 save 64 B each
after the descriptor. K-group input metadata needs 64 or 256 B
per row, depending on projection width. Combining the grouped
bounds with the spectral metadata brings no additional admission.
A separate input scan costs 8,192 or 32,768 B. Even the oracle
fails to save bytes on the charged write-plus-read path. No
timing benefit follows from fitting the narrower skip alone.

This extends the SANA result to a different residual branch
under fixed-W8 arithmetic. Magnitude bounds derived from
global input norms admit almost none of the savings associated
with a known signed projection. The gap remains before charging
the live reduction. A useful next comparison is an observation
already managed by the matrix schedule, such as a mandatory
partial result plus a bound on the unread suffix, if it becomes
available before the placement decision.

## Reproduction

Run `python3 scripts/ltx_skip_precursor_bound.py --output /tmp/ltx-skip-precursor-bound.json`
with the pinned NumPy dependency and archived capture and
probe inputs. The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50575131833)
produced the [result](result.json) from
`snapshot/ltx-skip-precursor-bound-20261220`.
