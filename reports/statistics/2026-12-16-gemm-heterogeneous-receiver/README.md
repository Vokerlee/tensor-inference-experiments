# Directional projection bounds beside an RMS receiver

This study extends the [shared GEMM fan-out](../2026-12-16-gemm-dual-receiver/README.md)
to receiving operators with different numerical contracts. One
branch applies a residual addition and recomputed RMSNorm. The
other emits a signed channel and row sum for each of four tiles,
packing the scalars into one result packet. It uses a regularized
relative L1 tolerance. Both branches share rounded GEMM results
and a frame remains live through the last return.

The projection uses the repeating output sign pattern
`[+1, -1, +1, +1]`. The coordinate certificate projects
the intervals already computed for the GEMM outputs. The
directional certificate instead bounds the projected reference
and perturbation by applying the same source group moments to
the product of the fixed projection and GEMM weights. It
intersects both interval estimates. This preserves cancellations
between contributions from the same uncertain input. The
orientation uses stored, model-specific weight extrema and
requires no second GEMM per input. The two receiver prefixes
must both admit every narrow issue.

## What changed at the tested tolerance

| Code width | Tile cases with a smaller projection error bound | Safe plans with coordinate bounds | Safe plans with directional bounds | Certified throughput wins |
| --- | ---: | ---: | ---: | ---: |
| 4-bit | 32 / 64 | 86 | 86 | 0 / 64 |
| 8-bit | 32 / 64 | 3,198 | 3,198 | 0 / 64 |

Across both widths the largest reduction in the projection
error magnitude bound is 46.15%. The projected reference
energy floor is the same in all cases. At the two receiver
tolerances of 1 / 64, the tighter perturbation intervals admit
the same actions in the same causal prefixes. No narrow mask
that passes the exact visible RMS error test fails the exact
visible projection error test on these inputs. At the level of
certified observation plans, both projection bounds exclude 30
plans that the causal RMS certificate alone admits. Neither
projection bound enlarges the timed menu relative to the other.

Charging four extra model ticks per observed tile leaves every
best witnessed period and every corresponding menu lower bound
unchanged in this grid. The observer cost can overlap with other
service under these assumed resource orders. This is a timing
sensitivity test and the study has no measurement of the
physical implementation cost of the observer.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49791210325)
reconstructs the signed coefficient projections and verifies
2,180 hardware graphs, 1,128,968 original edges and 530 repeating
schedules. It also checks the grouped return and preservation of
the original input staging limits. The [archive index](index.json)
records the source and evidence hashes. The results are scoped to
the stated projection, tolerance, saved inputs and exact-lattice
arithmetic. They do not measure native error accumulation or
chip energy.
