# Spatial output readiness through the Winograd inverse

This replay compares implicit im2col and Winograd F(2,3) on 16
four-tile cohorts from the [audited matched INT8 archive](../2026-12-16-conv-timed-format-service/README.md).
It uses the frozen joint direct masks and Winograd masks at the same
ordinary ReLU tolerance, including their declared wide and narrow
matrix issues and converter deadlines. The captured inputs use the
archived filter fixtures. The experiment changes execution order and
result lifetimes under a declared warm, prepared-input model. Fixed
matrix reductions and receiver arithmetic remain paired.

A dense separable Winograd inverse needs 24 vector add/subtract
operations. The streaming implementation uses the same three-term
parenthesization at each vertical and horizontal node. Its two
vertical results reuse the source slots for plane rows zero and one
in every column. The horizontal partial and its final spatial value
share a dedicated output slot. The result arena still reserves all
20 vectors at the first matrix issue. Implicit im2col reserves a
512-byte slot per completed spatial site, starting at that site's
first matrix issue. The shared vector server carries inverse and
receiver operations, and a separate return server carries completed
matrix vectors.

The barrier control waits for the last matrix plane before performing
the entire inverse and then releases 16 plane slots. The streaming
hold control starts inverse operations whenever their dependencies
are ready while still releasing all 16 plane slots at inverse
completion. The precise control gives each original or aliased plane
slot back after its last read. A spatial output releases its slot
after the same receiving operation in each control. Raster and
first-site plane orders preserve the masks and merely reorder their
per-plane converter demands. The latter visits the supports of the
four row-major output sites in order and visits shared coordinates
once.

An independent audit verifies the earliest possible plane-count
milestones for 1, 2, 3 and 4 completed spatial sites as 9, 12, 15
and 16. These are prerequisite counts, before paying for the inverse
or output link. They differ fundamentally from one completed matrix
contraction per site in direct im2col.

## Matched rankings

| Inverse and plane order | Winograd drains the first cohort earlier | Winograd has the shorter steady period | A mixed period improves on both pure paths |
| --- | ---: | ---: | ---: |
| Whole barrier, raster | 88/96 | 96/96 | 6/96 |
| Whole barrier, first site | 89/96 | 96/96 | 6/96 |
| Stream and hold planes until inverse end, either order | 96/96 | 96/96 | 0/96 |
| Stream and release each plane at last use, either order | 96/96 | 96/96 | 0/96 |

Timing is in half-slots of the archived service model. Under the
second service profile and a 10,240 B result budget, one LTX cohort
finishes at 790 for direct im2col and 804 for barrier Winograd with
raster order. Starting the same inverse as planes become ready
moves Winograd to 620. Its steady period is 508 versus 736 for
the direct case. The finite path ranking reverses despite the use
of the same numerical masks and the same inverse operation count.

The separate effect of precise plane release appears at 11,264 B.
For raster order its Winograd period improves in 32 of 96 settings
for that order's full grid, and the same count holds for first-site
order. The improvements are confined to the 11,264 B budget in
this grid. For the LTX cohort under that budget, the raster periods
are 676 with the barrier, 500 with streamed inverse and whole plane
retirement, and 492 with exact per-slot lifetimes. This comparison
holds the arithmetic and the initial allocation fixed. At the larger
20,480 B budget several cases improve only the first result and
drained latency because another resource limits the period.

First-site order makes Winograd's first spatial output earlier than
raster in all 96 streaming precise settings compared here. Direct
im2col still produces the earlier first output in 93 of the 96
first-site comparisons. End-to-end ranking therefore depends on
the required output boundary and the pipeline state, even in this
grid where pure Winograd always has the lower steady period.

The [independent hosted audit](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49775187239)
checks 9,216 periodic paths and their initial outputs, with an
independent inverse dependency graph and in-place slot checks.
The [archive](index.json) contains the witnesses. Weight programming,
physical bank and link rates, and energy are outside the replay.
