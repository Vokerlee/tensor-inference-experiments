# Two-key correction and a protected receiving bound

The [mass conservation comparison](../2026-12-16-attention-mass-preserving)
uses stored DINOv3 probability and value arrays, unsigned 4-bit
and 8-bit codes, tile widths 64 and 256, and three receiving
tolerances. Keep that setup. Select the value coordinate with the
widest whole-head range for one shared scalar probe. In each tile,
the required mass adjustment is `δ = sum(p - q)`. The desired
adjustment in the observed coordinate is `μ = sum((p - q) z)`,
where `z` contains that coordinate of each key's value.

## Reachability and protection

With anchor values `z[a] <= z[b]`, decoded weights `q[a], q[b]`
and `δ >= -q[a] - q[b]`, feasible nonnegative weights give the
projection interval

```text
[δ z[a] - q[b] (z[b] - z[a]), δ z[b] + q[a] (z[b] - z[a])].
```

Let `lo, hi` attain the extreme values. Find keys `L, H` maximizing
`q[i] (z[i] - z[lo])` and `q[i] (z[hi] - z[i])`, respectively.
For negative `δ`, search only nonzero weights. With these prefix
codes every nonzero weight can supply the entire negative mass
correction. The interval of `(lo, L)` attains the global minimum and
the interval of `(H, hi)` attains the global maximum. For positive
or zero `δ`, the interval of `(lo, hi)` connects them through
adding all mass at either extreme. For negative `δ`, the interval
of `(L, H)` connects them through removing all mass from either
selected donor. The union thus needs at most three pair intervals
and a linear scan. Select the closest attainable target among those
intervals with minimum total adjustment as a tie break among those
pair choices.

The finite-grid method rounds one adjustment to a dyadic grid and
uses the exact mass complement at the other key. The finite-significand
control rounds both adjustments separately to 24 significand bits.
It can lose exact mass. Both formally certify the final values they
actually execute. A fixed-pair control uses only the extreme values
and falls back to one key when they cannot carry the mass.

The damped method starts with the exact one-key correction and
moves toward the finite-grid pair. Along that segment, squared
coefficient-error energy is a convex quadratic of the interpolation
parameter. Its minimum uses scalar products over at most three
changed keys. After rounding the interpolation, keep it only if
it preserves nonnegativity and mass and does not increase coefficient
energy or the absolute local projected error. If it increases the
absolute projected error accumulated over the current prefix, use the
one-key candidate instead. For a common certified prefix, this
preserves the one-key observer's bound at every coordinate. The
numerical checker verifies that implication at each decision where
the damped candidate is tested. The check controls the bound on
the full vector; its realized error remains a separate measurement.

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49878133347)
verifies 20,007 short target projections against all possible
pairs, and evaluates 576 row/settings. Of 992 positive-mass
tiles, the linear scan can match the target on all 992 in
unrestricted rational arithmetic; the fixed pair can match 763.
After gridding the selected transfers, the searched correction
improves the measured coordinate over the one-key correction
on 928 tiles. On 491 of those it worsens the maximum error
across the whole unnormalized tile vector, compared at equal
mass on the same codes. Damping reduces the squared coefficient
error on 642 tiles and worsens the full-vector error on 236.
The prefix-level safeguard selects the one-key candidate on
457 tile visits across the three tolerance settings.

| Policy | Rounded keys, 4 bit | Rounded keys, 8 bit | Nonzero vector corrections |
|---|---:|---:|---:|
| Independent nearest-even | 98,668 | 164,748 | 0 |
| One key | 95,965 | 161,848 | 1,738 |
| One key and the scalar probe | 95,793 | 162,237 | 1,743 |
| Fixed pair and exact mass complement | 95,926 | 162,301 | 3,313 |
| Searched pair and exact mass complement | 95,729 | 161,262 | 3,466 |
| Searched pair, two 24-bit significands | 95,783 | 160,809 | 3,448 |
| Damped candidate with prefix protection | 96,187 | 162,493 | 3,061 |

Each column covers 185,760 key instances, including padding.
Every policy satisfies the declared final and exact-suffix error
checks. Damping admits 650 more keys than the one-key mode
with the same scalar probe, and admits fewer keys than
independent rounding at both widths. The protection compares
candidates at the same prefix. It makes no claim that greedy
allocation with different prior histories produces the same
tile decisions.

The scalar probe requires a residual product per key. Searched
pairs need two further scalar scores per key after identifying
the extremes. Applying the correction uses up to two selected
value vectors, or three for the damped combination with the
one-key correction. The counts assign these operations to the
declared policy and do not infer time or energy. A hardware
implementation would also price the finite-width arithmetic,
retention or reread of the selected values, and acquisition of
the supplied whole-head value bounds. The replay does not
reconstruct native score exponentials or online maximum updates.

The [archive index](index.json) binds the retained cases,
frozen source and original logs. The earlier runs establish
reachability, add the matched local-error ledger, and then
evaluate damping before adding the prefix-level safeguard.
