# Reusing prepared weights under grouped activation scales

This replay studies 32 archived BF16 input tiles from LTX and SANA. Each
tile has 256 channels. The source quantizer chooses a covering
power-of-two INT4 exponent per contiguous group of 256, 128, 64, 32, or
16 channels. The same quantized source is supplied to implicit im2col,
spatial Winograd, and the specialized two-tap integer contraction where
applicable. Four deterministic synthetic signed filters are evaluated
with an exact spatial reference. A right-hand-side (RHS) context contains
the rows using the same filter-coordinate linear form, route, archive and
channel band. A whole context may contain several input or output sites.

## Feasibility of one prepared weight layout

Let the exact scale interval for source row $r$ and group $g$ be
$[l_{rg},u_{rg}]$. Multiplying the integer RHS for that group by $2^{b_g}$
allows one post-dot exponent $a_r$ provided $a_r+b_g$ is admissible for
the activation group. All recoded RHS values must fit exactly in INT8.
Each packet's original common RHS factor is held outside its dot before
testing additional group shifts. This normalizes the fixed factor used in
the real-arithmetic comparison between direct and transformed weight forms.

Set $s_g=-b_g$. Eliminating the restoration exponents leaves the difference
constraints $s_i-s_j\le u_{rj}-l_{ri}$ for every pair of active groups in
every relevant row. The additional two bounds per group implement INT8
weight representability. An interval whose lower end exceeds its upper
end rejects that row even with arbitrary RHS shifts. A negative cycle
rejects the common layout. Feasible shortest-path potentials give integral
shifts and each row's output exponent follows by taking the maximum
translated lower bound. On a fixed contiguous stream with equal cost per
fresh layout, the longest feasible prefix minimizes the number of runs.
Rows that individually require a fallback are counted separately.

A control with three cyclic pairs of active groups is infeasible as a
whole even though each pair of rows can share a layout. Its infeasibility
persists after removing all RHS shift limits. This proves that checking
layout compatibility pairwise can fail at a larger batch boundary.

## Results with INT4 operands at the array input

For group size 32, the table gives the number of rows fitting one uniform
left-hand-side (LHS) scale with original weights, rows individually fitting
after exact RHS recoding, and complete contexts admitting one shared
layout. The last column is the minimum number of consecutive runs for
the individually admissible rows, with every inadmissible row acting as
a boundary requiring other service.

| Convolution and layout | Exact rows without RHS changes | Exact rows with individual RHS layouts | Contexts sharing one RHS | Exact runs |
| --- | ---: | ---: | ---: | ---: |
| Dense, im2col | 275/1,152 | 1,152/1,152 | 9/81 | 206 |
| Dense, Winograd | 73/512 | 281/512 | 15/144 | 204 |
| Two taps, im2col | 51/256 | 256/256 | 2/18 | 45 |
| Two taps, Winograd | 23/192 | 96/192 | 2/54 | 76 |
| Two taps, specialized | 75/192 | 191/192 | 9/27 | 56 |

In both dense and masked Winograd profiles, every individually rejected
row already contained a group that could not be represented at its own
scale. RHS recoding can merge legal groups into one issue. It cannot
repair a group whose own maximum and exact divisibility conflict. For
dense im2col at size 16, all 1,152 rows allow individual recoding, while
none of the 81 contexts admits one common layout. The lower bound on runs
for those rows is attained by 235 runs. With a single source scale per
256-channel tile, dense im2col already needs just 81 unchanged-weight runs.

All measured counts of complete shared contexts agree with a control
that removes the RHS shift bounds. In this experiment, allowing larger
integer RHS values therefore recovers no further complete contexts.
For these source groups the obstruction is at the activation group or
cross-row compatibility level. With an INT8 LHS at source group size 32,
dense im2col fits all 1,152 rows with unchanged weights. Dense Winograd
fits 505 of 512 without recoding, and every context fits with one shared
RHS layout. The fitted layouts reproduce the exact reference dot for
each of the four synthetic output filters.

## Original source error and physical scope

Reducing the source group size improves the archived-sample relative
RMS discrepancy between BF16 and the quantized-source convolution.
All exact lowerings agree at the spatial output, so the discrepancy
after ReLU and disjoint horizontal differences is shared. The vector
continuation and synthetic weights provide a diagnostic comparison.

| Source scale group | Dense spatial | Dense after ReLU and difference | Two-tap spatial | Two-tap after ReLU and difference |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 55.608% | 70.313% | 33.845% | 40.764% |
| 64 | 37.887% | 58.544% | 23.841% | 29.287% |
| 32 | 33.218% | 48.399% | 21.309% | 27.400% |
| 16 | 25.278% | 40.512% | 17.659% | 22.374% |

These are retrospective feasibility counts. Choosing a layout that covers
many rows requires their scale intervals to be available before committing
the corresponding RHS weights. A physical comparison has to price weight
updates and use the actual exponent, matrix width and accumulation contract.
The recorded controls preserve exact integer or dyadic sums. They establish
neither an implemented live policy nor full-network quality, device time or
energy savings.

## Verification

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50153184985)
checks 401 constraint/segmentation controls and 3,240 cohort profiles.
The [manifest](index.json) binds the run log and complete result to their
14 frozen source and capture objects.
