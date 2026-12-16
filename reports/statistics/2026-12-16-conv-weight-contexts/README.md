# Weight-context traffic in finite convolution scheduling

This experiment adds prepared BF16 weight contexts to the
[finite LTX tile schedules](../2026-12-16-conv-tile-overlap). The
convolution, geometry, packed K128/N128 matrix interface, local K sums,
and charged final writes are unchanged. Compare direct im2col, spatial
Winograd, two other fixed axis schedules and two mixtures of spatial
and full 3D Winograd on complete temporal pairs. The spatial tail is
unchanged except for the fully direct baseline. The 384 cases cover
four cohort sizes, two context layouts, two within-cohort issue orders,
16 or 48 cache slots and one or eight repeated calls. Each N128 panel's
spatial sites are contiguous in the top-level order.

## Context identity and service

One K128-by-N128 BF16 context occupies 32 KiB and consumes 128 shared-link
tokens. The separate layout distinguishes transform families. The
canonical layout identifies exact original-kernel coefficient tables
within one output panel. Standard Winograd F(2,3) endpoint rows are
the two endpoint selectors. These contexts can be shared with a path
that leaves the corresponding axis untransformed, provided both paths
prepare the resulting weight block with the same scale, rounding and
layout. The verifier derives dense coefficient tables independently of
the producer's labels. This identity does not validate network results
or quantization when those settings differ.

The model uses cold LRU at the start and retains cache state across calls.
The grouped order keeps one context across compatible contractions
before advancing their K chains and reserves separate live accumulator
payloads. For each epoch, extra weight-load service uses the same link
as LHS, raw returns and final output. Report a lower bound `max(D+W,A,V)`
and a constructive upper bound `max(D+W,A+W,V)`, where `D` is base link
service, `W` weight transfers, `A` array service, and `V` inverse service.
The construction serializes fills and dependent issues, using remaining
link slots for ready base transfers. Capacity checks include the full
cache reservation, prepared inputs, raw buffers and grouped accumulator
state. There are 272 capacity-feasible cases. Actual bank ports,
activation transforms, matrix programming additional to a fill,
quantized outputs and joules remain outside this model.

## Results

The lowest constructive upper bound for K128 with a 16-context cache,
one call and fixed mode is **91,776** equivalent link tokens. It uses
spatial Winograd, grouped contraction order and cohorts of 16 with
384 context fills. Direct im2col's best constructive bound in that
condition is **141,600**. The best feasible mixed lower bound is
**150,528**, with 896 fills. With 48 slots, the corresponding fixed spatial
upper bound is **86,736**, and the mixed lower bound is **216,704**. The
larger reservation displaces prepared LHS staging under the same 2 MiB
capacity limit, so these optimized finite cases need not improve
monotonically as the nominal cache grows.

Under canonical layout, both proposed mixes use 640 distinct contexts,
versus 896 for separate mode caches. Canonicalization does not necessarily
reduce fills by that ratio. For example, the quarter mix with a two-unit
cohort, grouped order and 16 slots still fills 5,120 contexts in either
layout. Identity, locality and residency are separate conditions.

The rejection also holds for an optimistic cache-independent bound under
the same cold, dense, shared-link contract. One mixed call requires at
least 640 distinct fills and 34,816 link tokens for its LHS and returns
(quarter mix) or 35,840 (half mix). Thus **116,736** tokens is a lower
bound for either single-call mix, even if each required context is loaded
only once and timing dependencies are relaxed. It exceeds the checked
spatial schedule's upper bounds.

For eight sequential matrix calls, at most 64 complete contexts can
cross a call boundary in the entire 2 MiB argument memory. The total
fill count for either tested mix is at least
`640 + 7*(640-64) = 4,672`, giving the optimistic combined link bound
`4,672*128 + 8*34,816 = 876,544`. The spatial constructive schedule
uses 688,848 with 48 cache slots. This assumes every mixed call uses
both modes with the declared shares and weight contexts. It allows
arbitrary intra-call order and replacement in the lower bound. On-demand
generation, pre-existing resident weights, a separate programming link,
or mixing across different calls requires a separate model.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49701935340)
rebuilds weight identities from rational coefficients, verifies layout
and independent recency replay over consecutive calls, checks exact
storage/service arithmetic and detects three corruptions. The archive
retains every projection and the original job log.
