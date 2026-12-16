# Mixed Winograd plane precision at a receiving separator

Each transformed product plane can use the fused BF16 input preparation or
FP32 preparation decomposed into three exact BF16 significand slices. Both
choices retain the finite partial-return and inverse arithmetic defined in
the [matched format study](../2026-12-16-conv-finite-format). The reference
is exact spatial convolution on the same captured activations and synthetic
filters. All comparisons use the same output-amplitude-normalized tolerance.

## Exact selection and sufficient certificates

The first inverse stage acts within each coefficient column. The left output
column depends on coefficient columns 0, 1, and 2. The right depends on 1, 2,
and 3. Fix the precision decisions of all planes in columns 1 and 2. The
outer columns then minimize the remaining number of promotions independently
under a spatial per-coordinate error budget. The same separation holds under
a pointwise ReLU. The solver evaluates 8,192 local alternatives per tile
instead of enumerating all 65,536 complete assignments. It minimizes promotions,
with ties broken by mask value. This objective counts issue cost. Finishing
time still depends on which planes were promoted and when each is ready.

The matrix oracle uses realized finite products. An alternative certifies
the error without those products. It computes signed residual masses and
uses precomputed weight minima and maxima to obtain a signed interval, with
explicit radii for finite matrix accumulation and both inverse stages.
Compare one interval per 256-lane packet with the sum of eight intervals
from 32-lane groups. The ranked policy tests only a prefix of promotions
ordered by their reduction in the worst grouped interval radius weighted by
inverse fan-out. The exact numerical optima and the prefix are evaluated
with the same finite arithmetic and accuracy requirement.

The horizontal output contrast couples the two output columns after the
same rounded inverse. Its absolute error is a coordinatewise difference
of the two signed spatial errors. After fixing the same shared planes, the
solver now tests pairs of outer-column assignments for compatibility. Separate
left and right minima do not suffice. The test uses the same reference-amplitude
scale for both receiver contracts so changes reflect the receiver, not different
normalization.

## Availability of the precision choice

The known-mask calendars make the decision available before preparation.
They price mixed precision issues and use the same source bank, overwrite,
return, preparation-gap and capacity settings as the fixed-mode reference.
The endpoint masks reproduce both fixed Winograd schedules exactly. The
adaptive comparisons instead wait for all plane descriptors of a tile. They
either retain both prepared representations until that decision or keep the
source words and replay preparation after the first pass on the shared unit.
The stash reserves 2,048 operand bytes per waiting plane. Both methods reserve
128 descriptor bytes per plane and sweep a further selector delay of zero and
eight modeled ticks. These schedules use an optimistic post-observation
latency range. The cost of the numerical search and reductions has not been
mapped to a physical implementation. The best realized fixed reference is
selected using after-the-fact error to provide an oracle, while the certified
fixed reference uses the prior study's pre-multiplication enclosure.

## Results

The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49894235644)
checked 5,120 matched calendar cases on 20 captured tile/filter pairs. It
cross-checked the separator optimum against 327,680 complete masks across
five captured cases and evaluated 230 additional masks through the original
finite inverse. On the spatial contract, at tolerance 1/1024 every tile
has a realized solution with at most six promoted planes. The certificate
requires at least 14 of 16 planes on 10 tiles. The 32-lane interval grouping
never lowers the minimum promotion count at any tested tolerance. A separate
ReLU or contrast requirement changes the needed assignments. At 1/1024,
seven spatial-optimal masks violate the contrast tolerance, and 12
contrast-optimal masks violate the spatial tolerance.

| At 16 KiB | Cases per tolerance | Realized mask known early, earlier than im2col | Certified mask known early, earlier than im2col |
| --- | ---: | ---: | ---: |
| 1/64 | 320 | 320 | 200 |
| 1/256 | 320 | 320 | 160 |
| 1/1024 | 320 | 288 | 96 |
| 1/4096 | 320 | 160 | 0 |

At 1/4096 and 16 KiB the best fixed-mode calendar chooses im2col in every
case. The realized mixed mask wins in 160 cases when available before
preparation. This gap is a measure of the opportunity within the specified
menu. It assumes retrospective knowledge of the matrix outcomes for the
assignment, and its validity is limited to the captured inputs and controls.

Stashing both representations exceeds 16 KiB at both selector lags. At 64 KiB
the zero-lag stash beats
the best certified fixed reference in 32 of 1,280 cases. At eight ticks it
beats that reference in zero cases. Shared-frontend replay fits in 3,840
cases at each lag and is slower than im2col in all of them. A sound runtime
method needs both a sharper or differently structured certificate and an
observation available before the relevant matrix issues. These results rule
out the tested wait-for-tile and replay schedules as a general speedup in
this grid. They are modeled comparisons without target timing, energy,
or whole-network quality measurements.

The [archive index](index.json) binds the frozen inputs and both complete
hosted logs. The final capsule also tests the coupled contrast requirement.
The original spatial calendar results are identical across the two runs.
