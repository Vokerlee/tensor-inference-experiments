# One mixed source in a five-product filter: a small additional opportunity

Adding a center-sharing five-product realization saves **0.863–0.865%** of
N128-weighted source vectors on the frozen SANA decoder sample and
**1.344–1.349%** on existing Wan video windows, beyond the specified previous
menus. These are source opportunities before overhead, not energy or speed
improvements. Neither complete-model fidelity nor a new convolution identity
is established by this study.

## Compared realizations

For two overlapping three-tap outputs,
`y0=a*u+b*v+c*w` and `y1=b*u+c*v+d*w`, the center-sharing realization uses
`P=(b+s*c)*v`, `Pa=a*u`, `Pc=c*(w-s*v)`, `Pb=b*(u-s*v)` and `Pd=d*w`, with
`s` equal to ±1. The outputs are `(Pa+P)+Pc` and `(Pb+s*P)+Pd`.
It needs one live mixed source, versus two in the previous signed/mirrored
five-product family, but uses two pairwise prepared-weight banks. Ordinary
bilinear filtering and exact integer reassociation are established techniques.

The source guard admits active POT exponent spread at most one and a mixed
signed code vector within ±127. W7 kernel codes, shared per-output tap scales
and K≤256 bound every reconstruction prefix by
`8*127*63*256 = 16,386,048 < 2^24`. Within the declared exponent range and
cross-K order this preserves the specified binary32 result. Inactive zeros
must not select an artificial fine-scale anchor. Wide-scale reassociation
does not generally preserve that result; the retained counterexample differs
by eight. This is not a certificate for arbitrary matrix-core arithmetic.

The strong source controls include zero and signed-code reuse, both signs and
orientations of the old five-product family, and a four-product path with
optimistically free transformed-weight legality. A separate five-only menu
removes the latter assumption. Counts use actual `ceil(Cout/128)` panels.

| Source-vector menu | SANA DC-AE | Wan decoder |
|---|---:|---:|
| Signed-code direct reuse | 530,216 | 507,240 |
| Previous five-product menu | 442,298 | 471,106 |
| Previous menu plus optimistic four-product path | 441,221 | 470,200 |
| Above menu plus center-sharing family | 437,404 | 463,868 |
| Five-only menu plus center-sharing family | 438,481 | 464,762 |
| Increment with optimistic four / without it | 3,817 / 3,817 | 6,332 / 6,344 |

The intervals divide the smaller incremental count by the larger baseline and
the larger count by the smaller baseline. They describe only these two menu
controls; they are not bounds over every possible convolution algorithm.

## Existing source population

SANA uses 48 frozen operators: 24 DC-AE decoder layers and two earlier input
sets, with 16 fixed 6×6 native regions per operator. Vertical starts 0/2 and
horizontal starts 0–3 form four-plane, three-tap rows. There are 27,136 row/K
groups. This concerns the decoder, not SANA's denoiser.

Wan uses 126 previously recorded calls from 18 available layers over three
clips. First/middle/last available occurrences per layer were already selected
by the [cache-code study](2026-12-08-wan-cache-code-deltas.md). Here every recorded
native output pair within each selected call is used, giving 22,572 row/K
groups. No pair joins separate calls. The longer vtest clip comes from the same
video as the shorter vtest clip and is not an independent dataset.

This Wan replay freshly encodes each native source plane with A8/POT/G256.
It does **not** reuse that earlier study's P6/G128 persistent-cache codes or
execute a changed P6 trajectory. No new model loading, capture or generation
was performed. Complete per-capture counts and every row decision are retained.

## Verification and next physical question

Seven public tests cover source-coordinate mapping, guarded exact products,
all 16 two-exponent patterns, signs, inactive-zero metadata and invalid-domain
rejection. A wide-scale counterexample remains explicit. Independent archived
recount checks every row plan and source hash, both manifest identities and all
48 SANA operators against the developmental implementation. Historical failures
and corrected fraction metadata are retained, rather than silently replaced.

[Complete statistics and replay instructions](statistics/2026-12-09-single-mix-filters/README.md)
include both original reports, 174 row plans, 18 developmental files, input
manifests and clean public source identities. Public source tests and both
replays completed under the 3 GiB cap without high/max/OOM events; largest
recorded memory peak was 572,227,584 bytes.

The proposed integer mode keeps the 256-byte source interface and N128 FP32
output. Native FP8 availability does not establish native INT8 execution.
Source encoding, guard reductions, source/output transforms, compaction,
weight residency/programming, metadata and memory ports remain unpaid.
Signed/mirrored old paths already contain the pairwise weight combinations,
so two *new global copies* must not be assumed. Their within-cohort residency
and switching still need a physical cost comparison. The small increment
does not justify another full SANA replay on its own.
