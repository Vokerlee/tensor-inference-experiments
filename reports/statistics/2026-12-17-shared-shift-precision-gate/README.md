# Source-observable precision at a shared nonlinear receiver

The [LTX Winograd replay](../2026-12-17-ltx-common-mode-gate)
found few common planes that could be omitted before a ReLU
contrast even with retrospective bounds. This experiment
changes the action to precision selection and uses an ordinary
learned GEMM. It also checks whether observing the candidate
activation in addition to its quantization residual improves
the decision under a common deadline.

The learned ConvNeXt V2 stages.1.blocks.0.mlp.fc2 panel has
K768 and N128. Forty-eight captured rows are rounded to BF16.
The first 512 reduction lanes remain wide and supply the
shared finite partial accumulator. The last 256 lanes use
either BF16 or a symmetric covering dyadic INT8 or INT4
quantizer with nearest-even rounding. The fixed coefficient
and bias values are the archived panel. Each matrix issue
rounds its accumulated result to binary32 in the declared
order. The two wide tail issues and one narrow tail issue
therefore have different rounding allowances. The measured
discrepancy is incremental relative to this finite wide
execution.

The diagnostic receiver evaluates
\(\operatorname{ReLU}(y+b)-\operatorname{ReLU}(y)\), with
the panel bias \(b\) reused as a known offset. The full
projection \(y\) already includes its native bias. The
diagnostic receiver evaluates the residual and its difference
on the exact dyadic lattice, without additional vector
rounding. It is an imposed continuation of the learned node,
with no assumed ConvNeXt task-quality implication.

## What the observer learns

The source stage can obtain signed masses and squared norms
for \(x\), its decoded quantized form \(q_x\), and its
residual \(q_x-x\). The three quantities use the same
weight extrema and optional centered weight moments for each
32-, 16-, or eight-lane group. The range descriptor uses
signed masses and extrema. The centered control encloses the
root exactly by integer arithmetic. The shift-add variant
uses an outward power-of-two bound to avoid a receiver square
root. All controls include the modeled finite matrix arithmetic
allowance.

After exchanging arms when needed, the receiver is a clip of the
shared contribution plus a known offset, to the interval
\([0,d]\). Let \(X=[x_l,x_u]\) be its wide input enclosure,
\(Y=[y_l,y_u]\) the narrow enclosure, and \(E=[e_l,e_u]\) the
signed displacement enclosure, with the same offset absorbed
in both input intervals. Set
\(L=\max(x_l,y_l-e_u)\), \(U=\min(x_u,y_u-e_l)\) and
\(t=\min(d,y_u)\). The greatest possible positive change at
the receiver under these constraints is
\[
    \max(0,\min(e_u,t,U+e_u,t-L)).
\]
This follows by maximizing the overlap between
\([x,x+e_u]\) and \([0,t]\) for \(x\in[L,U]\).
The greatest negative change is symmetric in \(X,Y,-E\).
The exact supremum over this interval model is the greater
of the two. The two-observation control instead uses
\(Y=X+E\). Bounds derived from all three quantities thus
need no guessed sign or active-set state.

## Issue model

The first four K128 issues occupy slots 0 through 4. A
wide suffix uses two further K128 issues once its data are
available. A conditional compact mode issues one K256
operation. The observer sees the complete raw suffix at
slot 0, 2, or 4 in three declared scenarios. It takes one
slot to finish source statistics. A separate service
resource then updates one term per source group, output lane
and observed vector, at the stated aggregate rate. A separate
prefix tap and final test may incur additional delay. The
controller uses wide execution if the bound is too late to
preserve the wide deadline. One decision covers all 128
active output lanes.

The ready-at-zero data scenario assumes the suffix has been
buffered upstream. It is a conditional service comparison.
The observer uses two input vectors for the two-observation
control, or three for the joint bound, and holds an assumed
three 32-bit summary words per group/vector. A K256 narrow
issue brings the same 256-byte LHS interface reservation as
each BF16 issue. The INT4 payload is 128 bytes before such
interface padding. Final hardware timing, port contention,
source conversion and energy need architectural measurement.

The original two-interval replay still uses the candidate
moment interval to tighten its accumulation-roundoff allowance.
Its two-vector calendar counts the inputs to the receiving
interval test. A strictly two-moment implementation also derives
that rounding allowance from the wide and displacement intervals.
The [selective replay](../2026-12-17-shared-shift-selective-refinement)
executes and separately audits this stricter path before the
suffix products.

## What survives both tests

The relative budget is a fraction of the largest absolute wide
receiver output on the panel. The gate uses a lower bound on
that amplitude from the wide interval. Retrospective exact
acceptance uses the actual wide amplitude. The separate
prefix-scaled control uses the already known largest absolute
wide partial accumulator as the common scale.

| INT8 observer, relative budget 1/64 | Displacement alone | Two intervals | Three intervals |
| --- | ---: | ---: | ---: |
| 32 lanes, range | 3 | 6 | 6 |
| 32 lanes, centered root | 35 | 44 | 44 |
| 32 lanes, shift-add | 35 | 37 | 37 |
| 16 lanes, shift-add | 35 | 44 | 44 |
| 8 lanes, shift-add | 35 | 48 | 48 |

These are panel counts out of 48. The realized INT8 error
meets 1/64 on all 48. The extra narrow-input interval yields
no tighter INT8 panel maximum in this capture, at any tested
group size. For INT4, it tightens the 32-lane shift-add
bound in 44 panels, yet no sound test admits a panel under
the relative 1/64 budget. The realized INT4 error meets that
budget in 44 panels. Finer groups leave this INT4 gap in place.
At the looser, prefix-scaled 1/32 budget the 16- and eight-lane
centered or shift-add tests each admit one INT4 panel already
with two intervals.

At 1/64, the root-free two-observation geometry shows a timed
tradeoff. With raw suffix ready at slot 2, four wide prefix
issues, no additional prefix tap/test delay and 4,096 terms
per slot, 16-lane grouping admits 44 panels at slot 4 and
finishes narrow at slot 5. Eight-lane grouping admits 48
panels numerically but reaches slot 5 and finishes at slot 6,
equal to the wide baseline. At the same rate the three-input
eight-lane bound reaches slot 6, after its latest useful
commit slot, while admitting the same 48 panels numerically.
With the raw suffix ready at slot 4, all tested service
scenarios miss the useful decision deadline. A one-slot
prefix tap already consumes any otherwise available one-slot
array win. These examples keep the same input-ready interface
and downstream arithmetic; a change in real overlap or
resource order would change the calendar.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49929636845)
checks 49,740 small receiving problems against exhaustive
state enumeration, 515 format controls, and 1,600 shift-add
radius inequalities. It reproduces both original 32-lane
observer results from the [first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49929196902)
and retains 324 service calendars. The [archive index](index.json)
binds both run logs and the nine frozen source/input files.
