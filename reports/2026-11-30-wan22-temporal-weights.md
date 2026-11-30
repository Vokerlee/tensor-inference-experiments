# Temporal-transform weight headroom in Wan2.2

Exploratory,2026-11-30. [Complete report and provenance](statistics/2026-11-30-wan22-temporal-weights/README.md)
and [all180rows](2026-11-30-wan22-temporal-weights.csv) are preserved.

The screen examines30pretrained decoder tensors with3x3x3kernels. It compares
ordinary spatial-im2col reduction followed by temporal F(2,3), and spatial
F(2,3) followed by that temporal transform. Weight scales are shared over three
temporal taps for each reduction block/output column. Each prepared K256/N128
window is eligible only if all transformed weights fit symmetric INT8.
This uses the established temporal Winograd identity, not a new filter.

| Weight codes | Temporal-only eligible groups | Spatial F2 + temporal eligible groups |
|---|---:|---:|
| INT6 in INT8 containers | 5,263/5,263 | 9,456/9,456 |
| INT7 in INT8 containers | 4,059/5,263 (77.12%) | 6,568/9,456 (69.46%) |
| INT8 | 2/5,263 (0.038%) | 1/9,456 (0.011%) |

These aggregate group counts are not inference MAC or energy shares: they
have no executed M or temporal-chunk weighting. Ordinary INT8weights almost
always exclude this particular exact temporal fast path. INT6guarantees the
weight guard because three signed magnitudes of at most31sum to at most93.
INT7is a potentially less aggressive precision trade-off, requiring actual
source eligibility and complete model-quality evaluation.

Source activation constraints are independent. Four transformed products
replace six grouped direct products only when operands fit, outputs can be
paired, and tails/padding do not erase the advantage. Compare packed direct
reduction2*ceil(3R/K) with fast4*ceil(R/K) for compatible scales, not simply
four versus six per padded group. Causal zero history can further reduce the
direct baseline, while output pairing may add latency. Prepared transformed
weights also increase storage/programming work. No throughput or energy gain
has been measured, and no low-bit video-quality acceptability is established.
