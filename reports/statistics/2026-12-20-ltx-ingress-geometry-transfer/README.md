# Geometry-only LTX ingress storage on a second stencil shape

The [mid-block replay](../2026-12-20-ltx-exact-ingress-fifo/README.md)
selected a smaller FIFO representation from spatial coordinates and
crossed a cold-weight reuse threshold. Here the same rule is frozen
and applied to both convolutions of the first decoder upsampling
block. This is a different graph location and geometry in the same
clip and decoder. Each operand has 512 channels, a 16 × 16 spatial
grid and three output frames, for 48 patches in each convolution.
Each patch comprises three input frames and uses the same spatial
SFC46 mapping. An interior patch has no geometrically omitted stripe.

For each contiguous raster batch, the code derives its zero positions
from the declared stencil and patch coordinates before opening the
numerical capture. It prices the same 256 B/tick ingress and cold RHS
services, separate FIFO read and write service, and the same two
matrix traversals as the mid-block. The raw comparison includes
every contiguous raster partition with the direct-capture calendar
and independently selects its best legal matrix traversal for each
batch. The packed comparison charges bank ownership, circular
allocation, staging and the four-byte descriptor lane as before.
Both include the materialized normalization and activation bridge
and the final residual add. The calendar finishes a batch before
starting the next one.

| Argument cap | FIFO | Whole cold RHS passes per convolution | First convolution and bridge (ticks) | Pair finish (ticks) |
| --- | --- | ---: | ---: | ---: |
| 1.25 MiB | Raw | 8 | 2,153,920 | 4,295,552 |
| 1.25 MiB | Static padding elision | 7 | 2,025,792 | 4,039,296 |
| 2 MiB | Raw | 5 | 1,763,296 | 3,514,304 |
| 2 MiB | Static padding elision | 5 | 1,760,306 | 3,508,324 |

One or three ticks in each direction give the same selected times for
the packed cases. With 1.25 MiB, the raw optimum uses eight batches of
six patches. The packed plan uses 7+7+7+6+7+7+7 patches, with a peak
FIFO reservation of 648,160 B at one tick in each direction. This
exceeds the raw winner's 626,176 B because the packed plan admits
larger batches. The minimum argument allocation for the most
demanding packed batch, including two RHS slots, is 1,272,592 B.
The concurrent FIFO payload reaches 512 B/tick for the winning
packed schedules. This implementation uses separate read and write
bandwidth.

At 1.25 MiB, removing a cold pass from each layer shortens the pair
by 256,256 modeled ticks (5.97%). At 2 MiB, five batches already
reach the lower bound imposed by the 2 MiB result arena and its
resident residual, which limits a batch to ten patches. Packing
then saves 5,980 ticks (0.17%) through a different distribution
of RHS credits and batch boundaries. The decision therefore
depends on which arena limits the cohort and whether storage
changes the number of weight passes.

For each convolution, the [native archive](../2026-12-02-ltx-native-convolution-captures/README.md)
supplies eight sampled two-frame regions. All 16 corresponding spatial
patches per operand agree with the predicted positive-zero padding on
the archived BF16 words. Geometry determines the representation on
the full 48-patch plans. The numerical check covers the archive samples.
The reported times are modeled for these two convolutions and associated
vector operations. They do not measure accelerator latency or decoder
latency. The search covers the fixed SFC46 mapping and direct-capture
family described above.

## Reproduction

Run at the [verified source revision](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/ltx-ingress-geometry-transfer-20261220).

```sh
OPENBLAS_NUM_THREADS=1 python3 scripts/check_ltx_ingress_geometry_transfer.py --output /tmp/ltx-ingress-geometry-transfer.json
```

[Hosted run 50668125453](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50668125453)
produced the [bundled result](result.json.gz) with the input identities,
batch partitions, calendar hashes and reservations.
