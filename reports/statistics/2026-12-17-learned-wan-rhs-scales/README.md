# Joint scale recoding on learned Wan weight panels

This replay reads three archived Wan VAE weight banks, layers 14, 17 and
18, and 24 matched activation tiles from six captures of the same video.
Each selected spatial site has a captured $3\times3$ stencil at four
temporal positions. The two output positions along time are evaluated
both with direct im2col and temporal Winograd $F(2,3)$. The spatial
stencil stays in the direct spatial representation in both paths. Each
activation group has 256 channels. The 256 learned output channels are
split into two N128 panels for the simultaneous scale test. The trained
reference for this replay is the archived INT8 weight representation
and its per-output and per-tap exponents.

## Simultaneous weight and activation representation

An activation group $g$ of row $r$ may use a binary exponent from its
exact interval $I_{rg}$. A group of column $n$ has a weight exponent
interval $J_{gn}$. One restored post-dot exponent per row and column
requires these exponent choices to have the form $a_r+b_g$ on the
activation and $c_n-b_g$ on the weight. The test inserts the weight
columns as rows with negated intervals alongside the activation rows.
The resulting difference-constraint system is the same one used for
sharing an already constrained RHS. Here both operand templates and
per-output fixed weight exponents may be selected. Exact weight
representation is checked across all N128 lanes; integer dot
reconstruction is checked on three columns of each admitted panel.

Direct temporal filter taps already have INT8 weights. The exact
Winograd weights use integer transforms of those stored codes and one
fixed factor of two, applied at the spatial output reference. An
additional Winograd control rounds each transformed output column to a
covering INT8 step. A wide control keeps the exact transformed weights
with a symmetric limit of 511. That wider control is an arithmetic
comparison and has no assigned array issue geometry.

## Exact admission on learned weights

Rows here are contractions presented to the matrix unit. Each direct
cohort gets 16 such rows from two output times over eight tiles for its
layer. A Winograd cohort gets one row per tile, eight in total. The RHS
contexts are specific to their learned layer, tap, temporal plane or
offset, and N128 panel. The table uses source quantization groups of 32
channels and an INT4 LHS. The individual column allows a different RHS
profile per row. The shared column requires one common RHS across all
rows of its context.

| Lowering and weight contract | Weight-only eligible contexts | Individually eligible rows | Contexts sharing one RHS |
| --- | ---: | ---: | ---: |
| Im2col, original INT8 | 162/162 | 840/2,592 | 2/162 |
| Winograd, exact INT8 | 108/216 | 691/1,728 | 28/216 |
| Winograd, independently rounded INT8 | 216/216 | 1,075/1,728 | 54/216 |
| Winograd, exact wide control | 216/216 | 1,315/1,728 | 93/216 |

Exactly half of the exact Winograd panels fail INT8 on their weights
alone. Increasing LHS precision cannot remove that restriction. With
an INT8 LHS and the same 32-channel source quantization, im2col admits
all 162 contexts and the rounded Winograd path admits all 216 contexts.
The exact Winograd route still admits 108 contexts in INT8. The wider
control admits all 216. No activation exponent choice is inferred from
these results for the physical wider backend.

## Numerical references and cost scope

The all-integer spatial sums agree exactly between direct and temporal
Winograd when both use the same archived weights. This holds for the
original BF16 activations and for both source quantization granularities.
The preparation that rounds Winograd weights is evaluated separately.
The channel normalization diagnostic uses all 256 outputs and a fixed
L2 normalization core scaled by the square root of the channel count.
For convolution 1 that core is the non-affine part of the receiver's
normalization. This replay uses no learned affine normalization
parameters or convolution bias and does not run later model layers.

| Source scale group | Discrepancy from source quantization, convolution | Discrepancy from source quantization, after normalization | Extra discrepancy from transformed W8 rounding, after normalization |
| ---: | ---: | ---: | ---: |
| 256 | 72.653% | 52.424% | 0.720% |
| 32 | 16.184% | 14.334% | 0.532% |

The source discrepancy uses the original BF16 source with the archived
W8 filters as reference. The effect of transformed W8 rounding uses
the exact convolution of the same encoded source as reference.
Combining both approximations at group size 32 gives 14.347% relative
RMS after normalization. Error ratios sum squared differences and
reference energies across the selected tiles before taking the square
root. The magnitudes do not generalize to other input quantizers or the
network's end-to-end output.

## Weight updates after admission

In a second replay, each context starts with a weight-only feasible template
and reuses it whenever the next observed row fits. Otherwise the solver
selects one feasible new group profile for that row, if one exists. A row
outside the menu needs a separate fallback. For a fixed new group profile,
choose the compatible per-output headers that minimize whole-group
rewrites. On a nonzero weight block, the old and new codes are identical
exactly when the change in its output header equals the change in its
group shift. The entire group can be kept if this holds for every
nonzero output column. The choice of the new group profile itself uses
the constraint solver, so the resulting policy is not a minimum-traffic
schedule over all possible profiles and the whole stream.

The following table concerns source groups of 32 and INT4 LHS issues.
Exact Winograd is compared only on its 108 RHS-compatible contexts.
An INT8 weight group is $32\times128$ bytes in this account. The update
columns exclude the first prepared layout, metadata and the alternative
service for ineligible rows.

| Route | Rows admitted by the edit policy | Profile changes | Whole groups written | Groups if each change rewrites all eight |
| --- | ---: | ---: | ---: | ---: |
| Im2col | 840/2,592 | 48 | 315 | 384 |
| Winograd, exact INT8 | 691/864 | 20 | 140 | 160 |
| Winograd, rounded INT8 | 1,075/1,728 | 20 | 140 | 160 |

Against a packed INT8 LHS with unchanged weights for direct im2col, 840
admitted INT4 rows reduce LHS payload by 107,520 B. The observed partial
updates change 1,290,240 B of RHS storage, twelve times the LHS saving.
The traffic balance is unfavorable if those writes are priced as full
transfers on the same link. Local recoding, stable cached alternatives,
or a scaled reduction that leaves the weights fixed would have different
resource use. This comparison assumes a layout can be held for each
context and gives no measured time, energy or complete cache schedule.

## Evidence

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50155478150)
uses 24 archived tiles and nine independent scale checks that decode
activation and weight grid exponents before evaluating reference dots.
Earlier replays used the activation base exponent twice at that
normalization boundary. Their relative linear errors and feasibility
counts agree with the corrected replay. Normalization results above
use only the corrected scale. The [manifest](index.json) binds the 19
source and capture objects, complete hosted results, and three logs.
