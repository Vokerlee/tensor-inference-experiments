# Directional observations at a learned temporal-convolution receiver

This replay uses the same [matched Wan activation windows and W8
coefficient panels](../2026-12-17-learned-wan-receiver-admission)
for 24 cases across three trained convolution layers. The first
temporal output remains wide. The matrix and ReLU/readout definitions,
BF16-to-INT8 packet choices and finite FP32 summation order are
unchanged. Numerical comparisons use the same physical set of
candidate suffix masks. A separate service sweep checks whether
the enhanced observation can reach a legal commitment time.

## Orthogonal signed projections

Each 32-lane source group supplies signed and absolute sums and a
squared norm. Additional observations are inner products with
selected Walsh sign rows. They use signed additions on the source
and on its candidate INT8 residual, and their coefficients against
the known W8 rows are static. With an unnormalized Walsh basis,
\(P\) the orthogonal projection onto its retained rows, and \(n=32\),
the center of \(n\,x^\top w\) is the sum of products of observed
signed coefficients. Its residual radius is
\[
  \sqrt{\bigl(n\|x\|^2-\|H_I x\|^2\bigr)
         \bigl(n\|w\|^2-\|H_I w\|^2\bigr)}.
\]
This follows from Cauchy--Schwarz on the two unobserved components.
The test encloses the root with the earlier dyadic shift-add bound
and intersects with the original 32-lane certificate. The rank-zero
control retains the constant row only and reproduces the previous
metrics exactly.

The two layouts use either shared weight-energy-ranked directions
across the layer or directions selected separately for each kernel
block. The second can concentrate projection energy for one block.
The source then needs the union of all directions that consume
its activation or candidate residual. The timing sweep counts
this union, descriptor residence, the downstream coefficient
updates and the original wide fallback. One modeled receiver
update unit accounts for one group/column term. Available update
rates are architectural scenarios. They do not measure SRAM
bandwidth or actual projection throughput.

## Coalesce the temporal reference

The two temporal outputs overlap in two source frames. Their exact
reference difference has four input coefficient planes
\(-W_0, W_0-W_1, W_1-W_2, W_2\). The coalesced guard bounds this
difference directly using the same signed source projections.
It intersects the result with the difference of the independently
bounded preactivations, and applies ReLU with the first output
as the known wide anchor. The difference enclosure also tightens
the second preactivation used to propagate its residual error.
No new source projection is required by the extra RHS coefficients.
Their receiver updates still use service.

The diagnostic controls separately grant the exact readout reference
peak or the exact signed finite preactivation errors. The latter
still propagates through the uncertain ReLU state and reference
interval. Neither control authorizes a hardware format choice.
They identify how much headroom comes from reference normalization
and how much comes from learning the residual direction.

The static rank diagnostic uses exact integer Gram matrices for
the first contiguous 32-lane group in every learned kernel block.
For any rank-\(r\) orthogonal input projection \(P\),
\(\operatorname{tr}(P W^\top W) \le
\sqrt{r\,\operatorname{tr}((W^\top W)^2)}\).
This gives a necessary rank for uniformly shrinking every
receiver row's weight-tail radius. It uses no observed residuals
and makes no assumption that a particular activation occupies
all of the unobserved directions.

## Numerical results at fixed masks

Each count is out of 120 settings: 24 cases at five relative
tolerances from 1/512 to 1/32. A setting passes when at least
one nonempty candidate mask satisfies its receiving contract.
Rows share the original physical mask menu; service below
restricts which observations can actually use that menu.

| Observation | Local preactivation | ReLU sum | ReLU difference |
| --- | ---: | ---: | ---: |
| Constant row only | 34 | 7 | 0 |
| Shared, four extra directions | 44 | 12 | 0 |
| Shared, eight extra directions | 46 | 14 | 0 |
| Per block, eight extra directions | 46 | 16 | 0 |
| Exact finite-error acceptance | 109 | 110 | 36 |

With eight shared directions, the exact reference peak alone
raises the observed counts to 46, 40 and 0. Exact signed
preactivation errors alone raise them to 109, 80 and 0.
Granting both quantities admits 109, 104 and 24. At that point
the remaining enclosure still has to account for the ReLU
regime of each preactivation. The coalesced temporal reference
does not improve the receiver-wide scalar anchor or maximum
error bound on any of the 120 nonempty case/mask pairs at any
tested shared rank. The coalescing identity is exact, but the
result still loses information when projected onto separate
scalar intervals, and uses an additional coefficient update
for each distinct source.

For 57 of the 81 sampled coefficient groups, the exact Gram
lower bound requires rank above nine, counting the constant row,
to cut every coefficient row's Euclidean tail radius in half.
The necessary ranks run from 6 to 14. This is a restriction on
uniform weight coverage by any orthogonal subspace. It does not
rule out a useful lower-rank observation for structured activation
residuals or a different receiving quantity.

## Price of observing the directions

The baseline gate is tick 67. At eight projection reductions per
tick and 4,096 receiver terms per tick, adding one shared direction
puts the gate at tick 99 and admits 35 local and seven sum settings.
Two shared directions reach tick 155 and leave no nonempty mask.
At 128 reductions and 16,384 receiver terms per tick, eight shared
directions reach tick 79, preserving the fixed-mask count. The
same rank with per-block directions arrives at tick 90. Coalescing
the reference moves the eight-direction shared gate to tick 98 at
this rate, with no numerical gain on the difference. These are
calendar results within the specified capacity and service model.

The [successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49924810103)
contains 8,161 arithmetic controls, including full-basis recovery
on four lanes and checks of the dyadic root bound. Two earlier runs
hit the per-process CPU cap, and a third failed because a refactor
omitted a group-size argument. The fourth ran all cases in two
bounded phases. Its per-case results and calendars reproduce
exactly in the fifth run, which also adds the Gram diagnostic.
The [archive index](index.json) binds all five hosted logs, the final
results and 39 frozen inputs. The learned coefficients and archived
activations support a local numerical replay. The imposed ReLU and
readouts, hardware service rates, and weight-tail geometry do not
establish decoder quality, physical time, or measured energy.
