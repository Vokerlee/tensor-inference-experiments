# Positive FP32 projection-risk references

These CPU references evaluate a whole-row stochastic-rounding decision using
outward FP32 scalar arithmetic. They are separate from the complete-generator
adapter, whose existing policy still uses FP64. No target instruction, timing,
energy saving or final-network accuracy is implied by a local decision.

## Numerical contract

`positive_fp32.py` represents a nonnegative upper bound as an FP32 value and a
validity flag. Addition and multiplication use nearest FP32 rounding followed by
`nextafter` toward positive infinity; exact zero stays zero. Unsupported
subnormal operands or positive subnormal intermediate results, overflow and
invalid inputs invalidate the bound. Invalid values are stored as zero, so a
consumer **must** use the flag rather than treating that zero as a valid bound.
Static FP64 metadata is converted upward separately.

`downward_budget` computes a lower bound for `tau² * lower_norm`. The tolerance
is the exact value of the supplied Python float. Its squared coefficient is
prepared once, then rounded downward; the per-row product is also rounded
downward. The supplied residual squared norm must already be a valid FP32 lower
bound. Its producer/domain flag remains part of the decision.

`pot_scale_bits.py` selects the smallest normal power-of-two step `s` satisfying
`maximum <= 127*s` for a supported current group maximum. For a positive normal
FP32 maximum with biased exponent `E` and mantissa field `M`, the step exponent
is `E - 127 - 6 + int(M > 0x7e0000)`. This is a containment test using exponent
and mantissa bits, without a division or logarithm. A zero group is inactive and
has zero noise proxy; unsupported scale/proxy domains invalidate the observation.

These contracts assume ordinary FP32 nearest rounding for the implemented
operations. They do not establish the behavior of another arithmetic unit or
an implementation using flush-to-zero, approximate arithmetic or reassociation.

## Weighted and compact receiving metadata

Let `g` index source groups of at most 256 coordinates and `p` index output
panels of at most 128 coordinates. Fixed weights provide nonnegative bounds
`F[g,p] >= ||W[g,p]||_F²` and `S[p] >= ||W[:,p]||_2²`. Their validity is a
precondition, not proved by these modules. Bias is unchanged. For the current
invocation-wide broadcast gate `h`, define `a[p] = max_{j in p} h[j]²`.

The weighted preparation forms `d[g] = sum_p a[p]*F[g,p]` and
`s = sum_p a[p]*S[p]`. A row supplies current quantizer proxies
`v[g] = step[g]²/4` for active groups. The trace and spectral bounds are

```text
V_weighted = sum_g v[g]*d[g]
L          = max_g v[g]*s
```

Compact preparation instead retains `Fmax[p] = max_g F[g,p]` and forms
`D = sum_p a[p]*Fmax[p]`. Its trace bound is

```text
V_compact = sum_g v[g]*D >= V_weighted.
```

This conservative relaxation replaces `G+1` prepared coefficients per row by
two: `D` and `s`. Fixed norm metadata changes logically from `4*(G*P+P)` to
`8*P` bytes, before descriptors and alignment. The comparison prototype retains
both variants in one `Prepared` object; its actual allocation is not reduced.
Current-gate collapse, source maximum reductions, proxy sum/max, buffering and
flags remain work. The deployed decision requires no receiving matrix product.

For source-row width `K`, both variants evaluate the existing finite-SR16 bound

```text
Q = (17/16)*(2*V + 3*t*L) + (17*K/2^32)*L.
```

All positive arithmetic is enclosed upward. The `tight` preset uses the FP32
constant `t = 6.931472301483154296875`; the `integer` preset uses `t = 7`.
Both exceed `ln(1024)`, checked by an exact rational lower series for `exp(t)`.
The budget is enclosed downward. A row is selected only when both bounds and
the supplied lower-norm flag are valid and `Q <= budget`.

The probability assumptions and finite stochastic-rounding correction are
inherited from [the projection-risk contract](stochastic-projection-risk.md).
Outward evaluation of this formula does not prove PRNG independence, static
norm validity, receiving arithmetic equivalence or final-model quality. Compact
preparation can reject rows accepted by weighted preparation; it preserves a
sufficient bound rather than the weighted accepted set.

## Checks

```sh
python -m pytest -q tests/test_positive_fp32.py \
    tests/test_pot_scale_bits.py tests/test_projection_risk_fp32.py
```

Checks include exact rational enclosure, all 32640 nonnegative finite BF16 bit
patterns widened to FP32 for scale containment, boundary maxima, zero gates,
invalid-domain fallback and the probability constants. Large live-model
measurements require their own captured-input, independent-replay and complete
modified-network evidence; these unit checks provide none of those results.

## Native-row reproduction without a model run

The following commands consume the native capture, fixed-weight local probe and
independent local audit described in
[the complete LTX controls](ltx-adaptive-projection.md). Input report hashes,
unique call coverage and fixed-weight inventory must agree. Install the pinned
diffusion requirements for the RMS producer; the independent auditors use NumPy
and the standard library. No checkpoint is loaded and no GPU is used here.
Commit the sources before running; every output directory must be new.

```sh
python scripts/probe_ltx_rms_statistics.py \
    --capture "$TASK_CAPTURE" --probe "$TASK_PROBE" \
    --probe-audit "$TASK_PROBE_AUDIT" --output results/rms-probe
python scripts/audit_ltx_rms_statistics.py \
    --capture "$TASK_CAPTURE" --probe "$TASK_PROBE" \
    --probe-audit "$TASK_PROBE_AUDIT" --evidence results/rms-probe \
    --output results/rms-audit
python scripts/probe_ltx_projection_fp32.py \
    --capture "$TASK_CAPTURE" --probe "$TASK_PROBE" \
    --probe-audit "$TASK_PROBE_AUDIT" \
    --rms results/rms-probe --rms-audit results/rms-audit \
    --output results/fp32-probe
python scripts/audit_ltx_projection_fp32.py \
    --capture "$TASK_CAPTURE" --probe "$TASK_PROBE" \
    --probe-audit "$TASK_PROBE_AUDIT" \
    --rms results/rms-probe --rms-audit results/rms-audit \
    --evidence results/fp32-probe --output results/fp32-audit
```

The RMS probe saves the actual CPU mean, version-checked lower statistic and both
ordinary/observed normalization outputs as BF16 bit arrays. Its independent audit
checks their equality, exact rational residual norms, source-scale reconstruction,
current-row decisions and aggregate counters. The separate ordinary normalization
is validation work, rather than a second deployed normalization.

The FP32 audit imports none of the candidate arithmetic, scale decoder or risk
functions. It checks exact rational enclosures relative to the provided fixed
norm metadata. It explicitly requires a valid normal-domain corpus; unsupported
domains are refused. Fallback behavior for such domains is covered by the
numerical-module tests and must also be checked in a deployed controller.
Optional `--compare` checks every common array against an earlier completed
FP32 probe. A successful replay inherits native execution, producer binding and
static-weight norm validity; it does not re-execute the generator or certify
PRNG independence, actual receiving arithmetic or final-network quality.
