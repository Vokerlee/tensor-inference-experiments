# Reusing low-precision matrix work for residual refinement

This experiment uses 48 archived ConvNeXt FC2 activation rows, K768 and
N128, with frozen E4M3-prepared weights and bias shared by every route.
The reference takes six BF16 K128 issues in a declared FP32 accumulation
order. A narrow candidate takes three K256 issues with E4M3 or diagnostic
E2M1 activation packets. It can append up to three separately encoded
E4M3 residuals without discarding its first result. Each appended tile
uses the original prepared weights. The narrow, refined, and wide paths
are checked after the same imposed regularized RMSNorm. The mixed-operand
E2M1 case is a modeled control. It does not imply the existence of a
physical E2M1-activation and E4M3-weight instruction.

## Runtime information and comparisons

The narrow route uses the realized low output energy and raw-to-decoded
operand error estimates. There is no additional reference matrix product
in the decision. A static operator bound on each tile and the measured
operand error energy give a radius in the returned vector space. A bank
of 37 verified weighted spectral bounds tightens that radius using
weighted sums of the same tile energies. A conservative FP32 allowance
includes the reference and candidate accumulation trees.

The reference replay evaluates all relevant correction masks. The
oracle uses the realized receiver error to choose a representation.
The fully prepared refinement instead generates every possible
correction packet before the decision and uses its measured residual
energy to rank corrections. The deferred alternative uses only the
peak and squared energy of the first residual before choosing what to
encode next. A covering-scale half-gap bound gives the possible
improvement without forming all correction codes. A future-length
ceiling and a best possible certificate radius can also stop refinement
when this certificate cannot pass. These shortcut conditions do not
decide whether the actual result could have passed.

## Issue inventory

Each line covers 48 rows. The fixed-wide route takes 288 issues. The
speculative narrow-then-wide baseline runs a complete wide path for any
row without a low-pass certificate. Its issue count is 432 in these
settings. All certified adaptive outcomes use the same wide reference
when falling back. Counts include the correction and fallback issues.
The static actual and per-row oracle columns use retrospective receiver
error and are diagnostic lower inventories, not deployed policies.

| First codec | RMS budget | Actually passes first pass | Best fixed actual mask | Per-row actual oracle | Prepared refinement | Deferred refinement | Deferred certified without wide fallback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E4M3 | 1/32 | 48 | 144 | 144 | 235 | 226 | 48 |
| E4M3 | 1/64 | 48 | 144 | 144 | 276 | 276 | 48 |
| E4M3 | 1/128 | 44 | 240 | 148 | 288 | 288 | 48 |
| E4M3 | 1/256 | 0 | 288 | 225 | 288 | 288 | 48 |
| E2M1 | 1/32 | 0 | 288 | 244 | 294 | 288 | 48 |
| E2M1 | 1/64 | 0 | 288 | 287 | 402 | 335 | 40 |
| E2M1 | 1/128 | 0 | 288 | 288 | 576 | 539 | 0 |
| E2M1 | 1/256 | 0 | 288 | 288 | 576 | 497 | 0 |

On the mixed E4M3 cohort at `1/128`, the best static realized-error
mask refines two of the three tiles for every row, while an oracle
can mostly retain the original narrow outputs. The causal policies
certify none of the 44 actually acceptable first passes and eventually
refine all three tiles on every row. At this cut the median causal
radius is 9.24 times the observed preactivation discrepancy. Supplying
the observed radius to the same test would accept 43/48 initial
E4M3 results. This separates the acquisition and bound problem from
poor accuracy of the narrow result. The deferred policy gains issue
headroom over the six-issue wide baseline at looser E4M3 tolerances,
where a fixed three-issue narrow path is already correct on these rows.

The E2M1 prepared shortcut stops earlier than fully prepared
refinement at `1/128` and `1/256`, using 436 and 432 issues,
respectively. It still loses to choosing the wide route initially.
The deferred policy has a looser early-stop premise because it does
not know all future correction packet errors. It spends more issues
than the prepared shortcut at those strict tolerances. Preparation
traffic, control latency and reuse of the raw source must be priced
before drawing a comparison between the two available observers.

A conditional execution retains one running FP32 N128 vector (512 B)
and access to the original 1,536 B BF16 source per row for possible wide
fallback. Keeping all pre-encoded E4M3 corrections adds up to 768 B
before scale headers. Deferred encoding avoids that additional record
but may need to revisit the retained source or narrow operands to
materialize a correction. The issue inventories omit these transfers,
mode-specific weight presentation, and evaluation of the scalar
bound bank. They describe neither measured hardware time nor energy.

## Verification

The [verification record](index.json) binds 11 frozen source and input
objects and the three successful hosted logs. The
[final replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50187181978)
checks 460 synthetic cases and 96 learned row/first-codec cases. All
shared numerical fields are identical across the successive extensions.
