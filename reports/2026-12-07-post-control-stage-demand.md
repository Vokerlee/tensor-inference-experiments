# Nonmatrix work can constrain the useful rate of a quantized Winograd backend

A profile of completed decoder controls now accounts separately for input
transforms, output scaling, inverse/K accumulation, source normalization and
corrections. In the complete128px shared-S4 pilot, the declared graph needs an
average488 FP32 additions and352 FP32 products per issued array vector, before
integer queries and other omitted work. Correction-only service models cannot
assume those resources are idle if the stages share a vector unit.

This is derived instruction demand under explicit resource assumptions, not a
measurement of accelerator latency, energy or utilization. Dedicated pipelines,
fusion and different numerical graphs can change its realization substantially.

## Counts checked against completed evidence

The profile reads the completed128px nine-case campaign and the two earlier
256px ordinary12 campaigns. Excluding their original cases gives18 cases and
216 layer records. Recorded source hashes match their historical Git blobs;
geometry, live array rows and inverse counters agree. The interrupted shared
256px campaign is excluded. No new neural forward or hardware run is performed.

Let C be input channels, O output channels and H,W the spatial dimensions.
The admitted ordinary3x3 layers have C divisible by256, O by128, dimensions
divisible by4 and every coordinate row live. Define G=C/256, P=O/128 and
U=HW/4, the number of F2 windows. Then A=16UGP is the issued array-vector
count and S=16UC the transformed source-value count before N-panel reuse.
Short reductions, output tails, skipped rows and other shapes are rejected.

The declared direct input graph uses3S scalar FP32 adds. Source scaling and
weight scaling each use128A FP32 products. The sequential column/K inverse
uses (28G−4)UO FP32 adds, matching saved counters. Shared normalization adds
its explicitly recorded S FP32 products, row reciprocals and2S integer queries;
those query/conversion operations are not assigned a native instruction cost.
Bias, nonlinear operations, observer trees, setup and memory service are extra.

## Requirements per nominal array-vector interval

The complete shared-S4 pilot averages96 distinct source values per array vector:
64 in the C512/O512 layers and128 in C256/O256. The broader spatial stage has
less output-panel reuse, so frontend cost is not amortized as strongly.

| Declared operation | Scalar operations per issued array vector |
|---|---:|
| Direct FP32 input-transform additions | 288 |
| Early inverse and K accumulation additions | 200 |
| FP32 source-scale products | 128 |
| FP32 weight-scale products | 128 |
| Shared FP32 normalization products | 96 |
| Integer grid queries, separately unpriced | 192 |
| Sparse signed128-lane correction steps | 0.48134 vector steps |

Sustaining one array vector per target cycle therefore requires the corresponding
aggregate stage capacity if this graph is implemented literally. It does not
follow that any one unit must provide all of it. The fixed128-scalar FP32 result
interface also demands512B per issued vector; faster multiplication alone does
not widen that interface or increase transform/scaling service.

For an explicitly hypothetical single-issue128-lane unit shared by all these
FP32 operations and corrections, with no FP32 fusion and one instruction per
signed sparse or fused offset vector, define D=F/(128A)+(R+Z)/A. Here F is the
counted FP32 adds/products, R sparse vector steps and Z offset vectors. The
shared-S4 pilot gives D=7.04384; S8 gives8.32297. These are conditional issue
requirements per nominal vector interval, **not measured cycles**. Integer
queries, conversions, reciprocal/observer work and memory remain omitted.

Do not rank unlike policies by D alone: legacy encoders have different omitted
costs. The symmetric8 software reference also re-encodes inside each output
panel; its256 encoding-value visits per vector are not a physical minimum.
An efficient baseline can reuse one prepared source, paying its buffer/ports.
Sharing normalization must not take credit for generic source reuse.

## Stronger input-transform control and cost placement

A retained separable first stage uses2S rather than3S additions. For shared S4,
the conditional issue requirement becomes6.29384, before paying its FP32
intermediate storage, writes, reads and routing. A full first stage costs
64UK bytes; retaining one transform column costs16UK bytes. At U64/K256 these
are1MiB and256KiB, respectively, before other live state. This distinction
prevents charging a full plane to a column-streaming baseline.

Saved fingerprints from the earlier48-operator frontend campaign show identical
FP32 source words for horizontal-first retention and direct rematerialization
on all17891328 captured values. This is a saved-evidence comparison, not a new
transform execution or an all-input arithmetic proof. Retention and its memory
cost remain an existing control; it is not a new convolution algorithm.

Moving scales across inverse/K operations may reduce work, but arbitrary
coordinate/channel scales do not commute freely. Different weight quantization,
common scales or reassociation require an explicit contract and fresh quality
checks. Scale absorption itself is established: [PAW/FSQ](https://www.proceedings.com/content/075/075280-0885open.pdf)
fits factorized scales into inverse transforms using calibration. That does not
establish exact factorization of arbitrary current-row activation ranges.

The useful next comparison is resource-aware placement of existing transforms,
scales, source representation and correction work in a paid memory schedule.
Fewer LOW passes or sparse corrections alone cannot settle it. Native INT8,
vector-unit capacity, clock/overlap and physical energy remain unmeasured.

## Evidence retention without repeatedly rewriting the whole report

The campaign driver now appends completed-layer records to a journal bound to
the case-start report. Full reports are written at case boundaries. Interrupted
prefixes remain recoverable, incomplete final records are flagged, and the
journal is retired only after all layers and a changed full checkpoint. This
is process-interruption support, not fsync/power-loss safety or automatic resume.

Nine tests pass. Actual replay recovers all96 saved nested layer records across
eight modes, writing2527783 logical journal bytes at55040KiB peak RSS. A separate
serialization estimate reduces the old116 full-report writes/496.2MB to20
boundary writes plus roughly2.53MB of journal data, about85.2MB total (~83% less).
The estimate omits small new header/statistic overheads and does not measure
filesystem/VHD allocation or reclaim current Windows space. No new complete
neural inference validates the integrated driver yet because the host guard
still prevents heavy runs.

The [capsule](statistics/2026-12-07-post-control-stage-demand/README.md) retains
all typed layer/case counts, historical source bindings, journal replay, commands,
source snapshots and write-estimation code. No models or large tensor copies
were added. The journal and stage-demand changes support subsequent experiments;
they do not by themselves establish a PhD novelty or hardware energy result.
