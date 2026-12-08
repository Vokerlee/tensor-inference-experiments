# Exact code differences inside the P6 video cache: a weak increment

Lossless differences on the existing six-bit Wan cache grid provide a small
local increment beyond ordinary compression: **3.87% horizontally and 3.46%
temporally**. This exact-code variant does not justify a full-network replay
by itself.

## Existing grid and true neighbors

Reuse bear, held-out vtest and longer vtest native captures. Select every
sampled residual-convolution layer and first/middle/last available occurrences,
without inspecting compression. The expansion covers 126 calls and eighteen
layers; the first 21-call subset remains unchanged.

Each window contains four consecutive frames and a 3×3 patch. Its eight sampled
anchors are widely separated. Exclude implicit spatial/temporal padding,
deduplicate pixels and reset sequences at gaps, calls or sixteen-cell bounds.
Each axis covers the same 86,040 unique source cells.

Use the existing G128/P6 cache quantizer, current POT scales, continuation-based
RNE and cached class12 header rewrite. Direct FP64 rounding and
`PackedFrame.compress` unpacking agree. This is not the LTX amax/RNE127 grid.
Every current cached header remains, including where code rows change scales.

Strong controls include fixed-width P6 and exact sixteen-value signed-width/mask
containers. A six-mode raw codec uses three-bit tags; a universal four-mode
codec uses two bits and expresses other cases through ordinary containers.
Their optimistic whole-call minimum is the control, not a causal whole-call
selector. The candidate adds two delta formats to the six-mode codec, still
three bits. Bodies align to 32 bytes; modes round per natural run; class12
headers pack across sample cells.

## Complete local counts

| Expanded sample | Horizontal | Temporal |
|---|---:|---:|
| Unique cells | 86,040 | 86,040 |
| Strong raw control, bytes | 8,263,572 | 8,258,488 |
| Delta candidate, bytes | 7,944,092 | 7,972,644 |
| Incremental saving, bytes | 319,480 | 285,844 |
| Additional delta cells | 10,816 | 9,361 |

There are no all-zero or repeated code cells in this interior sample. Deltas
preserve the chosen codes and current headers; they remove no matrix products
and do not narrow the full-width array interface. Unfavorable calls remain.

## Layer geometry is not full activation coverage

Equal sample counts do not give equal full-layer memory weights. The eighteen
sampled layers account geometrically for 76,677,120 of the old 80,670,720
P6-cache bytes. The other ten cached layers lack paired-window samples.

For a diagnostic only, assume measured ratios represent each entire layer and
leave unsampled layers unchanged. Temporal projections give 70.11–73.79 MB of
P6 history; adding the old 22.07 MB of remaining raw caches gives 92.18–95.86 MB.
Horizontal projections give 98.90–100.97 MB including those raw caches.
These are decimal MB and **extrapolations**, not measured cache capacities.
They omit further layout/pointer costs and use native inputs, not a changed
P6 trajectory. No fit, energy or task-quality result follows.

## Verification and implication

Independent coordinate reconstruction matches the existing pixel-deduplication
helper. BF16-maximum and class12-header quantizers agree; all cached headers
reproduce. All 172,080 axis-specific row bodies are independently priced;
40,354 actual delta containers roundtrip. All 21 overlapping operators match.

[Complete evidence](statistics/2026-12-08-wan-cache-code-deltas/README.md)
preserves four payloads, streaming operator details, dependencies and prototypes.
Published campaigns peak below 979 MB without high/max/OOM events; the equivalent
private preliminary audit peaks below 999 MB. No model or new capture is needed.

Keep this weak representation control. It does not reject prediction on physical
activation values, whose correlation can differ from independently normalized
code correlation. That lossy question needs fixed-rate controls, current-scale
arithmetic, error propagation and hardware costs. Adaptive prediction already
has precedent in [activation prediction modes](https://patents.google.com/patent/US11516473B2/en)
and [Diffy](https://doi.org/10.1109/MICRO.2018.00020).
