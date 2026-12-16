# Shared-link service projection for convolution paths

The [archived decoder shapes](../2026-11-30-decoder-geometry) and
[axis work counts](../2026-12-04-winograd-reduction-axis-costs) cover
206 eligible recorded calls in LTX-Video 0.9.7, SANA Sprint, SDXL and
Wan2.2 TI2V decoders. Each call retains its individual spatial and
temporal boundaries. Candidate lowerings are packed implicit im2col
and all valid F(2,3) transform axis subsets. We retain all 4,120
call/width/retirement/ratio cases.

## Model

A matrix issue consumes one 256-byte link token and an externally
returned vector consumes two tokens (128 FP32 lanes). A call with
`I` issues and `R` returns has projected service cost
`max(s*I, I + 2*R)`, where `s` is the available shared link tokens per
matrix issue at peak rates. The cost is in equivalent link-token
units. This is a lower bound with ideal overlap of matrix and link
service. The two sides of the link share one budget. The matrix
engine either retains K reductions locally and returns one vector
per completed contraction with external inverse, or returns each
partial. The ratio grid is 1, 2, 3, 4 and 8. Neither implementation
is asserted for any particular device by this projection.

The pure baseline chooses the best single axis subset including
im2col, separately for each recorded call and condition. The fluid
alternative takes convex combinations across repetitions of that
one call. The finite alternative uses exactly 32 repetitions and at
most two paths. This compares only the arithmetic projection of
multiple calls in flight. Pipeline precedence, weights and their
switching, transform cycles, bank conflicts, data lifetime, staging,
launch costs and numeric admissibility are outside the projection.

## Results

At two link tokens per peak matrix issue with local K accumulation:

| Profile | K | Calls improved by 32-call mixture | Aggregate reduction in projected cost versus best pure |
| --- | ---: | ---: | ---: |
| LTX-Video 0.9.7 | 128 | 12 / 45 | 4.60% |
| LTX-Video 0.9.7 | 256 | 11 / 45 | 2.14% |
| SANA Sprint | 128 | 8 / 25 | 4.07% |
| SANA Sprint | 256 | 7 / 25 | 3.67% |
| SDXL | 128 | 6 / 33 | 2.77% |
| SDXL | 256 | 7 / 33 | 4.10% |
| Wan2.2 TI2V | 128 | 0 / 103 | 0% |
| Wan2.2 TI2V | 256 | 12 / 103 | 2.95% |

Aggregate cost sums all eligible projected calls in each profile and
that width. The 63 strict improvements match exactly the set with
strict fluid improvements in the tested grid. One uses im2col and a
one-axis Winograd path. The other 62 use different Winograd axis
subsets. No strict improvements occur at the other four tested ratios
or with every K partial returned. Under partial retirement `R = I`,
all demand points lie on one ray and the smallest issue count
minimizes both resources.

As one checkable example, LTX call 0 at K128 under this condition has
service demands `(36,864, 30,720)` for two spatial Winograd axes and
`(32,768, 49,152)` for all three. Using the latter for 8 of 32 calls
reduces total projected cost from 1,179,648 to 1,146,880. The best
fractional share is 3/11. This identifies a profile-supported
opportunity to compare joint scheduling against the best fixed
choice. It gives no target speedup or energy estimate.

## Independent verification

A separate verifier reconstructs all axis work from the four original
geometry archives. It proves an exact convex lower bound using a
common resource weighting across every candidate, checks the attained
mixture, enumerates all two-path integer allocations of 32, and
rejects three damaged controls. The
[hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49699960360)
uses standard-library Python and the frozen input hashes. The archive
retains every projection and the complete verifier summary.
