# Error radius and axial information at native LTX RMSNorm

The replay uses 105 common regions from 20 archived LTX-Video
decoder Conv3d calls. The actual consumer of these convolutions
is their block's channelwise RMSNorm with epsilon \(10^{-8}\).
The input arrays are the same archived implicit im2col and
spatial Winograd finite preactivations and their common FP64
spatial reference. The receiver is evaluated in binary64 before
timestep modulation. This replay loads neither model weights
nor new convolution results.

## What the information is worth

Write \(Y=\|y\|\) for the returned preactivation norm and
\(r=y+h\) for the unknown reference, with \(\|h\|\le E\).
Let \(d\) denote the signed component of \(h\) along \(y\).
The transverse uncertainty after observing \(d\) has squared
radius \(E^2-d^2\). When the reference is in the positive
axial half-space, the largest squared tangent at a given
\(d\) is \((E^2-d^2)/(Y+d)^2\). For any signed interval on
\(d\), its maximizing point is \(-E^2/Y\) clamped to the
interval. Outside the positive half-space the implementation
uses the diameter bound for the chord. Bounds on reference
length and the chord translate through RMSNorm to an upper
error energy and a lower reference energy for each site.
The region decision pools these energies over all 32 sites.

The replay supplies an **oracle radius** equal to the true
preactivation error norm, or a multiple of that norm.
It then reveals zero, one, two, four or eight axial bits per
site, or the exact signed axial component. Each code conveys
one equal-width interval in \([-E,E]\). The oracle measures
how much more information a practical observer would need.
The radius and axial statistics are derived using both
archived preactivations and have no causal hardware cost
assigned in this replay.

## Matched-region results

Each cell is the number of admitted regions out of 105 for
the indicated route. Factors multiply the true radius at
every site. Actual output counts use the known reference
after RMSNorm.

| Route and RMS tolerance | Actual | Ball at 1× | Ball at 1.25× | Exact axial at 1.25× | Exact axial at 1× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Implicit im2col, 1/128 | 102 | 102 | 89 | 91 | 102 |
| Winograd, 1/128 | 85 | 82 | 30 | 31 | 85 |
| Implicit im2col, 1/192 | 67 | 63 | 25 | 26 | 67 |
| Winograd, 1/192 | 25 | 24 | 18 | 21 | 25 |
| Implicit im2col, 1/256 | 25 | 25 | 25 | 25 | 25 |
| Winograd, 1/256 | 21 | 14 | 8 | 9 | 21 |

With the exact radius and a 1/128 tolerance, the ball admits
both routes in 82 regions, only implicit im2col in 20, and
neither in three. The exact axial observation adds Winograd
admissions in three of those 20 im2col-only regions. A 25%
increase in the radius gives 30 dual admissions and 59
im2col-only admissions. Even with the exact axial value that
looser radius gives 31 dual admissions and 60 im2col-only
admissions. At the tighter 1/256 threshold, four axial bits
with the exact radius give the same 21 Winograd admissions as
the exact axial value. This last number is an information
budget at the receiver, with acquisition overhead unspecified.

The median squared axial fraction of the preactivation error
is 1.37% with im2col and 3.20% with Winograd over 3,360 sites
per route. Inflation by 25% adds \(0.5625\|h\|^2\) of
uncertainty to the transverse squared budget at fixed axial
observation. Removing the measured axial component offsets
that energy increase in 101 im2col and 100 Winograd sites.
This energy comparison precedes the nonlinear angular
denominator. It explains why improving the radius is the
dominant opportunity for this particular capture and why
some sites still benefit from axial information.

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50017052030)
checks 9,413 analytic and enumerated controls and 105 paired
native regions. The [manifest](index.json) binds the source
snapshot and all 35 source or data identities. The same
regions have a separate [hardware delivery and memory schedule
comparison](../2026-12-17-ltx-banked-lowering-schedule).
Timing, native finite receiver arithmetic and video quality
are separate evaluation scopes.
