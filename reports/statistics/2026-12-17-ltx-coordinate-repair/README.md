# Reference probes and selective repair before RMSNorm

The 105 paired regions of 20 learned LTX decoder convolutions have
an actual channelwise RMSNorm receiver before timestep modulation.
The inputs to the receiver are archived INT8 implicit im2col and
Winograd preactivations with one common spatial FP64 reference.
The replay keeps the two hardware lowerings distinct and starts
after the candidate convolution output is available.

## Information and actions

Suppose the total error has squared radius E, and selected reference
coordinates have been acquired. Subtract their measured squared error
from E. The remaining reference lies in a ball about the unrevealed
candidate coordinates. An acquisition can either tighten the check
on the existing candidate or supply values to replace. RMSNorm
recomputes the scale of each candidate, so these two actions have
different effects. There is a pure-gain control where a partial
exact overwrite makes the normalized result worse.

For a candidate with augmented squared length A, a reference with
augmented squared length B, stabilizer mass eta, visible inner product
H and squared relative tolerance t, the signed error budget per
channel is

```text
2 - t - eta/A - (1-t)*eta/B - 2*H/sqrt(A*B).
```

With nonnegative possible H and at least two unobserved coordinates,
fixing the axial projection makes the worst remaining vector lie on
the residual sphere. On that sphere H is affine in B. The derivative
sign gives one cubic root in sqrt(B), clipped to the possible
length interval. This maximizes the visible relative budget
directly. The pooled maximum adds these signed budgets over sites.
The replay uses a trivial bound when the sign premise fails.

A second result concerns zero-epsilon unit normalization. If the
observed exact squared length is s, the candidate unseen squared
length is v, and the remaining squared radius is e with 0 < e < v,
the minimax gain on the repaired exact coordinates is 1+d, where

```text
s*d*d + (s + v - e)*d - e = 0, with d > 0.
```

At the optimum, one worst reference has its projection onto the
two-dimensional candidate plane parallel to the repaired
candidate. That reference witnesses optimality by Cauchy–Schwarz.
With positive epsilon the replay uses the rounded gain as a
candidate and checks its error with the regularized formula.

## Scope of the replay

Initial radius factors of 1 and 1.25 multiply the true
preactivation error norm, giving an oracle diagnostic. Exact
probed coordinates are read from the archive and treated as
available after the candidate return. No early observation of
those values or cheap acquisition is assumed. The verifier
evaluates all receiver arithmetic in binary64, and the controller
chooses among unchanged output, unit overwrite and dyadic
overwrites using the bound alone. Its finite-arithmetic protection
on the target and the cost of the missing radius source remain
open. Complete panel footprints quantify only fixed N128
acquisition without repacking. Full layer timing, device energy
and end-to-end video quality are outside this run.

## Matched outcomes and physical placement

Cells below show how many of 105 regions pass the certified relative
RMS threshold 1/128 with the 1.25 radius factor. Keep uses the probes
for the test only. Repair overwrites the probed input channels with
their exact reference values before executing RMSNorm.

| Probe per site | Fixed N128 panels over all sites | im2col keep | im2col repair | Winograd keep | Winograd repair |
|---|---:|---:|---:|---:|---:|
| None | 0 | 89 | 89 | 30 | 30 |
| First 32 | 3,360 | 89 | 98 | 30 | 40 |
| First 64 | 3,360 | 89 | 102 | 30 | 57 |
| Largest 32 magnitudes | 7,648 | 89 | 98 | 30 | 52 |
| First complete panel | 3,360 | 102 | 105 | 47 | 97 |
| Complete panel of greatest candidate energy | 3,360 | 102 | 105 | 47 | 99 |
| Complete panels covering the 32 largest magnitudes | 7,648 | 102 | 105 | 85 | 105 |

The full reference covers 7,680 panels for either route. A scattered
32-channel request nearly saturates the fixed-panel budget. If the
physical path returns whole panels, using the other computed lanes
can be much stronger at the same panel count. The first complete
panel achieves all 105 realized threshold passes for both routes,
while only 97 Winograd regions are certified. The candidate-energy
choice requires the candidate panel sums; both full-panel cases
include 40 regions whose reference has just one panel total.
At 1/192 the first complete panel certifies 90 im2col and 62
Winograd repairs, versus 25 and 18 without probes. The zero-epsilon
gain can improve some site bounds but adds no region admissions
in these grids. Partial unit replacement of the first 32 channels
raises actual error at 108 of 3,360 im2col sites and 120 Winograd
sites. These site-level negatives are compatible with pooled gains.

The [final LTX hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50060199427)
checks 84,673 geometry and numerical controls and the 105 paired
regions. The [archive](index.json) binds all 37 source and input
blobs. The initial job used the wrong manifest field for a legacy
compressed ledger; checking both archive and decoded digests fixed
it. Later replays preserve the common controls and outcomes while
adding the gain and complete panels. The [transfer replay](../2026-12-17-coordinate-repair-transfer)
retains separate 4-bit and 8-bit cases.

## Demand-driven escalation

Start with the candidate run and the no-probe radius check. For a
region that fails it, either obtain the full wide reference immediately,
or acquire one panel per site and check again. If the second test
fails, complete the full wide reference. Given the same arithmetic
and no repacking, the wide-reference inventory for a rescued region
is the number of panels probed. For a region still failing, it is the
full panel count if acquired panels can be reused, or the full count
plus the probes if they must be repeated. Subtract these totals from
the immediate-fallback baseline. This comparison shares the cost
of the original low-precision attempt in both policies.

At tolerance 1/128 and radius factor 1.25, the energy-selected
panel rescues 69 of 75 Winograd regions requiring escalation.
Those cases would use 3,680 reference panels under immediate full
fallback. Conditional acquisition uses 2,592 with reuse and
2,784 if all probed panels in failed cases must be repeated.
A fixed first panel uses 2,656 and 2,912 respectively. The 16
direct cases requiring escalation have only one panel each and
gain nothing in reference panel count. At 1/192, conditional
acquisition with the energy-selected panel costs 4,256 instead of
4,736 reference panels for Winograd if reuse is legal. With no
reuse it costs 5,600 panels. The tighter test changes the ranking.

Run `python3 scripts/audit_coordinate_repair_fallback.py` to
recreate the 24 scope-matched inventories. These are counts of
required reference panels. Different channels and spatial
positions can have different K-block counts, filter-residency
costs and timing. Candidate buffering, waiting, probe service,
per-site panel selection and an implementable initial radius
all affect whether escalation is advantageous.
