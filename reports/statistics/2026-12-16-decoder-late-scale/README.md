# Late-scale consumers in recorded decoder paths

Investigate whether a delayed normalization multiplier can be applied
after the next matrix operator. The earlier
[channel and spatial readiness audit](../2026-12-16-decoder-channel-readiness)
identified explicit reduction rejoins and fused GroupNorm on convolution
paths. This screen adds directly recognized RMS chains in the same four
traces, including ones whose producer-side path crossed an opaque edge.
A direct RMS chain must contain the same logical input through a square,
recorded mean dimension, positive epsilon, rsqrt and multiply.

Follow checked aliases and coordinatewise affine operations from each
normalization output. Record native casts, variable offsets and first
nonlinear, matrix or unresolved exits. A pointwise convolution candidate
requires a 1-by-1 (or 1-by-1-by-1) weight shape and one explicit delayed
scale per spatial position of its active input. This condition makes
moving the scale algebraically possible for the same source position.
It does not price the new state or allow changing native rounding.

| Decoder | Normalization starts | Starts with nonlinear exit | Starts with matrix exit | Starts with same-position scale and pointwise convolution |
| --- | ---: | ---: | ---: | ---: |
| LTX-Video | 41 | 41 | 0 | 0 |
| SANA Sprint | 28 | 1 | 21 | 9 |
| SDXL | 29 | 29 | 0 | 0 |
| Wan2.2 TI2V | 90 | 87 | 3 | 3 |

An exit on any reached branch counts its start and categories can
overlap. SANA has 22 starts with affine exits not resolved by the
current rules and six with other unresolved operations. No result here
classifies those branches. For LTX, SDXL and 87 of 90 Wan starts, the
verified nonlinear exit is SiLU. Its argument must retain the delayed
scale unless an alternative numerical representation or approximation
can be certified. ReLU is homogeneous under positive scale on a
zero-offset branch, which is not the same contract.

## Candidate controls

For an affine numerator `r*a + b` and real linear op `W`, applying the
scale after the projection gives `r*(W*a) + W*b`. An already prepared
`W*b` or a fused correction could make the rearrangement useful. It
would otherwise have to be projected. A correlation between spatial
positions' scales changes which contributions can be grouped together.
A spatial convolution with separately varying input-position scales
cannot in general be reduced to one post-convolution scalar product.

All 12 observed same-position candidates expand channels in the
canonical matrix output. SANA has six 1024-to-8192 and three 512-to-4096
pointwise projections. All nine have a dynamic full-shape residual
among the affine offsets. In the concrete event-37 chain, the normalized
value is cast to BF16, multiplied by a channelwise coefficient, shifted
and added to a residual before event 43. The direct real-arithmetic
factorization would accumulate eight times as many output coordinates
as retaining the original numerator and requires the residual's
projection to preserve the same operator. This compares canonical
buffers, not a minimum-state lower bound. Wan's three pointwise
candidates expand 1024 to 3072 and do not have a recorded dynamic
additive offset on the reached affine branch. A smaller output-state
realization is not established by this trace.

The [independent indexed replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49707291406)
checks the same transfer rules over 188 starts and explicit anchors in
all four models. The archive retains all branches and options.
These are graph constraints for narrowing viable rewrites. No native
arithmetical parity, inference quality, hardware timing, or energy
measurement is claimed.
