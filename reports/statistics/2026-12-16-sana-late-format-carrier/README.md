# Late format carrier, receiving tolerance, and joint repair budget

The [bounded hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49693556977) checks exact future codes on all 33,153 arithmetic BF16 values in the normalized domain `[-6, 6]`. For the containing power-of-two scale menu, E2M1 queries require 29 distinct source signatures. Adding strictly coarser INT4 does not increase that count. Adding same-scale INT4 splits four E2M1 query classes, at adjacent late payload pairs `(-6, -5)`, `(-5, -4)`, `(4, 5)` and `(5, 6)`. The exact mixed menu therefore requires 33 signatures, which cannot fit five fixed bits. Evaluation on the endpoints and interior representatives of the continuous partition gives the same classes.

## Output tolerance can merge late INT4 states

Retain exact behavior for E2M1 and strictly coarser INT4. For the late same-scale INT4 query, allow a native action whose receiving output stays within `beta` times the tile and kernel L2 norms in each of four coordinates. The captured E2M1 shared-source header defines the scale. One extra pair can share a state if the two receiving outputs are within tolerance. The audit checks this endpoint criterion directly over all allowed INT4 actions. In the ReLU experiment all other channel contributions are held at their captured preactivation offsets. This is a one-source-at-a-time contract.

| Tolerance factor | Five-bit sites, linear | Five-bit sites, after ReLU | Feasible five-bit sites with a joint linear budget | Necessary upper bound, joint linear |
|---|---:|---:|---:|---:|
| 1/2 | 534 | 675 | 441 | 602 |
| 1/4 | 412 | 639 | 331 | 540 |
| 1/8 | 281 | 581 | 254 | 485 |
| 1/16 | 198 | 541 | 177 | 442 |
| 1/32 | 139 | 510 | 126 | 404 |

The counts cover 752 sites in 47 nonzero fragments. The archive also retains the zero-norm fragment. The joint columns total the feasible prefix for each fragment and the corresponding upper bound. These two columns concern the linear convolution output before ReLU. The individual columns do not certify simultaneous compression.

## Simultaneous compression and orientation

When several sites use the shorter carrier, each may contribute zero or one directed scale step. For a fixed sign choice, the maximum positive and negative error in each linear output row is a sum over the corresponding independent sites. The worst-component radius equals half the sum of the unsigned row mass and the absolute signed row sum, maximized over rows. Choosing signs can reduce the second term. It cannot remove the first term. Sorting each row's magnitudes gives a necessary upper bound on the number of short-state sites under the joint budget.

The report compares using the smaller code at every site, a causal greedy orientation over a fixed order, and the exhaustive optimum when all 16 sites use five bits. The optimal orientation improves on using the smaller code in all 47 nonzero fragments and attains the half-mass floor in 12. At `beta = 1/16`, the half-mass lower bound rules out using five bits for every site in all 47 fragments, irrespective of orientations. The greedy prefixes nonetheless retain 177 of the 752 sites in five bits under the joint fixed-header contract. Neither this simulation nor the per-site test includes late joint ReLU guarantees, native bit packing, measured throughput, or energy.

The independent audit checks all normalized BF16 values, 768 individual receiver sites, 48 joint prefixes and six independent exhaustive orientation searches. Four corruptions were rejected. In the first hosted attempt, the computations and audit passed, and the evidence export failed on a stale workflow filename. The corrected run changes only the workflow provenance path. Both logs and the full signatures and receiver evidence are in the [index](index.json).
