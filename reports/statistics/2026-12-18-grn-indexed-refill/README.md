# Spatial row placement across the ConvNeXt V2 GRN/FC2 cut

The pinned [GRN implementation](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/layers/grn.py)
reduces the spatial axes and forms one shared channel-normalization
denominator per sample. Once these statistics are fixed,
[FC2](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/layers/mlp.py)
acts on one spatial position at a time (linear or 1 × 1 convolution).
Thus a complete spatial row may issue before another, keeping each
row's channel order intact. This statement concerns the selected per-row
arithmetic. It does not assert arithmetic equivalence between split
projection and native accumulation. Write each result to its spatial
index before the next spatially mixing operator. Charge a single staged
output row and the output transfer for both read orders. The indexed
output destination and weight/statistics storage are common external
capacity. A consumer requiring immediate raster order must use the
canonical case or price a separate reordering queue.

## Protocol

Reuse the three blocks and 63 positions per block from the
[certified projection replay](../2026-12-18-grn-retention-service/README.md)
with the existing prefix certificate and tolerance. Select the same
compact state before an immutable placement decision. Use the same
projected mode even for a row routed to backing memory. The executable
test compares fixed BF16 with exact static placement, an adaptive route
using a canonical-prefix rule that can decide row by row once sizes are
known, and lookahead software that optimally places already encoded
records in either issue order. Software knows no additional
information about the actual denominator. This isolates what it gains
by coordinating placement under a known ordering constraint.

Versioned service model. Collect all sampled raw prefixes. Encode in a
serial phase before accepting tails and protect the out-of-place
destination and one wide pair. Spilled rows have head and tail stored
in backing; a cold tail needs a 256 B arena landing slot. Read rows after
the full scope statistic arrives, preserving the per-row K order.
Reserve 768 B preparation and 512 B return space together on readout.
Allow one input and one output row at a time. In this protocol, read
scratch can be reused as landing space before the first read.
Account for a common fixed matrix issue time, vector rate, local memory
port and backing port. Report service serialized or as a resource-work
floor, without double-counting serial and overlapped alternatives.
Common norm computation, weights, residual-stream operands and the
unsampled rows are outside the timed model. The projected path's extra
matrix issues and encoding work are charged. Use a 40, 44 and 48 KiB
arena; compute row placement with explicit refill capacity.

Decision. If legal row permutation saves no traffic beyond exact
canonical placement, compiler placement suffices for this trace.
If adaptive projection has a larger service floor than the full raw
calendar, optimization of the placement and overlap under the same
mapping cannot close the gap.
