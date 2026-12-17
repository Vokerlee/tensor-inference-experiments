# Exact secant bounds at piecewise vector receivers

The replay measures what a certificate retains when a quantized
matrix result passes through ReLU and disjoint spatial differences.
It follows 48 rows of a fixed-W8 GEMM, six temporal contrast panels
from Wan, and 48 matched spatial fragments from SANA. Both hardware
convolution lowerings read the same frozen source and learned filters.
The numerical comparison uses exact decoded dyadic products.
Winograd uses exact transformed coefficients to isolate activation
encoding. ReLU and the contrasts in this replay are diagnostic
receivers. The SANA archives retain selected output channels and
input contributions, so the results do not give native N128
occupancy or network-level quality. Actual GPU and accelerator
accumulator corrections are outside the certificate.

## Contraction, ReLU, and differences

Let \(y\) be the observed preactivation and \(a\) the lift of the
observed activation residual projections into the output. The
reference belongs to \(c+Q^{1/2}\{u:\|u\|^2\le R\}\) with
\(c=y-a\). Here \(Q\) is the Gram matrix of the conditional
receiver map and \(R\) bounds the unseen part of the source
residual energy. Use an outward radius \(\rho_i\ge\sqrt{RQ_{ii}}\).
The change from \(\operatorname{ReLU}(c_i)\) to its reference can
be written as an unknown secant gain \(s_i\) times the hidden
preactivation perturbation. If \(c_i+\rho_i\le0\), the gain is
zero. If \(c_i-\rho_i\ge0\), it is one. On an interval crossing
zero from a negative center, the gain is at most \(1+c_i/\rho_i\).
This upper bound is rounded up to a power of two in
\(\{1/4,1/2,1\}\). The secant audit compares this with a binary
mask that only detects guaranteed zero lanes.

For a difference of two ReLU outputs, the residual energy
depends on the diagonal terms and the signed covariance. Its
row trace is
\(s_i^2 Q_{ii}+s_j^2 Q_{jj}-2s_is_jQ_{ij}\).
It is a convex quadratic of the two gains. A maximum over
their interval endpoints bounds the pair. Summing these
row bounds gives a trace ceiling on squared spectral gain.
Two other ceilings use the static global spectrum bound and
the static diagonal absolute-row-sum majorant of \(Q\).
All three are valid under the same unknown source vector.
The certificate evaluates a scalar triangle bound with the
known center displacement. It also compares the previously
used joint relative risk over independent output intervals.

The guard accepts if \(\sqrt{p}+\sqrt{q}\le\sqrt{t}\), with
\(p,q\) the known and hidden squared bounds multiplied by
\((k+1)^2\) for relative RMS tolerance \(1/k\), and \(t\) the
observed squared norm in the same lattice. One exact comparison
checks \(t-p-q\ge0\) and \((t-p-q)^2\ge4pq\).
In the compact test a common binary exponent rounds \(p,q\)
up and \(t\) down before the same comparison. The predicate
is monotone in all three quantities, so an accepted compact
decision certifies the full-width test. Only the terminal
comparison uses the compact significands. The projection,
variance accumulation, and scale alignment have their own
precision requirements.

## Matched learned comparisons

These configuration counts use A8 and zero signed block
observations, retaining the source residual norm. “Global”
uses a uniform contraction bound. The contrast for Wan precedes
ReLU. The contrast for SANA follows ReLU.

| Fixture and receiving cut | Relative RMS tolerance | Realized pass | Global | Active mask | Dyadic secants |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed-W8 GEMM, ReLU | 1/16 | 48/48 | 33/48 | 33/48 | 33/48 |
| Fixed-W8 GEMM, ReLU | 1/64 | 48/48 | 0/48 | 0/48 | 0/48 |
| Wan implicit im2col, temporal contrast then ReLU | 1/16 | 3/6 | 0/6 | 0/6 | 0/6 |
| Wan Winograd, temporal contrast then ReLU | 1/16 | 4/6 | 0/6 | 0/6 | 0/6 |
| SANA implicit im2col, ReLU | 1/64 | 41/48 | 0/48 | 14/48 | 14/48 |
| SANA Winograd, ReLU | 1/64 | 38/48 | 0/48 | 17/48 | 17/48 |
| SANA implicit im2col, ReLU then spatial contrast | 1/64 | 37/48 | 0/48 | 14/48 | 14/48 |
| SANA Winograd, ReLU then spatial contrast | 1/64 | 39/48 | 0/48 | 17/48 | 17/48 |
| SANA implicit im2col, ReLU then spatial contrast | 1/16 | 46/48 | 0/48 | 15/48 | 15/48 |
| SANA Winograd, ReLU then spatial contrast | 1/16 | 47/48 | 2/48 | 19/48 | 19/48 |

On the matched spatial contrast at 1/64, both routes pass the
realized target on 35 fragments, only implicit im2col on two,
only Winograd on four, and neither on seven. The active mask
certifies both on 14 and only Winograd on three. The extent
of certificate coverage depends on the route and the receiver.

Across 1,512 learned receiver, format, and observer combinations,
the active mask reduces the centered global hidden bound in 463.
The dyadic secant bounds further reduce the mask bound in 151.
The additional reduction produces one extra admission over the
three tested tolerances. It occurs in A8 implicit im2col on the
SANA spatial contrast, after ReLU, with 16 signed blocks at 1/16.
The counts are repeated comparisons on the same captured data.

The largest exact terminal input is 367 bits. Across the 796
admissions from the full-width secant comparison, the compact
versions lose 25 at 8 bits, two at 12 bits, and zero at 16 or
24 bits. With 16-bit aligned energies, the square test can
use unsigned 32-bit products. It computes the products only
when \(p+q\le t\), in which case \(4pq\le(p+q)^2\le t^2\).
The incoming energy accumulators have separate widths.

## Service interpretation

The pricing model applies to the GEMM rows and complete Wan
panels, with K128 for wide service and K256 for narrow service.
Charge the operand residual statistics, projected lift when
used, terminal vector guard, the narrow issue, and every wide
retry. Each projected vector primitive occupies one scalar slot.
At 2,048 scalar slots per tick, the GEMM ReLU A8 case at 1/16
with a norm observer costs 378 modeled ticks using the active
mask and 426 using dyadic secants. Always-wide costs 288.
Both narrow policies admit the same 33 of 48, and their matrix
work alone costs 234 ticks including the 15 wide retries. Thus
54 modeled ticks across these 48 rows remain available to the
observer and guard before a speedup exists under serial service.
GEMM and Wan show no gain from the tested admission policies in
this pricing model. The replay does not calibrate memory stalls,
operand transport, the physical latency of wide primitives,
or device energy.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50015514383)
checks 96,228 independent controls and 103 learned geometry cases.
The first hosted run left out 78 spatial cases after the fast
static Gram path proved their coefficient range too wide for
int64. The later runs use an exact wide static path for these
four-lane fragments and check the full im2col and Winograd
pairing. All three runs agree exactly on overlapping decisions
and bound values. The [manifest](index.json) binds all three
attempts, the result capsule, and 74 source or data identities.
