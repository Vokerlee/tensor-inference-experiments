# Source-cell alignment and producer-order accounting

`producer_grid_geometry.geometry` counts unique source scale records and
uncached scale-record requests for stride-one 3x3 convolution windows. It
distinguishes a complete source cell from a partial overlap. A maximum from a
partially overlapping cell may include values outside the window; it gives a
bound but cannot replace the exact in-window range without changing decisions.

Aligning the spatial cell origin with the convolution padding can reduce
window/cell intersections. It also creates boundary cells and increases stored
metadata. Neither fewer intersections nor more metadata equals a count of
physical SRAM transactions: caches, banking, packing and schedules are absent.
The numerical quantizer separately supports shifted cells through `origin`.
`probe_producer_grid.py` and `producer_grid_decoder.py` accept `--origin -1`;
matched controls must use the same origin. Shifting changes source values,
allocated padding and metadata. This geometry ledger itself changes no tensors.

The ledger also contrasts two **assumed** producer schedules. A raster producer
can retain a complete grid-height stripe of BF16 source data until its maxima
are known. A cell-major producer can emit the grid-squared spatial positions
of one N128 output window together, reducing its local raw holding requirement.
FP32 and BF16 payloads are reported separately. These are explicit buffering
implementations, not universal lower bounds. Both exclude tags, scale state,
other output windows, concurrent pipeline stages and weight residency.

Cell-major ordering requires a legal producer M schedule and compatible input,
output and vector-unit accesses. It may change bank conflicts and load costs.
Reordering independent M rows must preserve each row's K accumulation order
if an unchanged numerical contract is required. Shared 2MiB argument memory
cannot be allocated wholly to raw buffering while weights are also resident.
This geometry study establishes no cycle, power or novelty claim.
