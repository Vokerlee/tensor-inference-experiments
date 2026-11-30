# Aligning source cells with convolution windows

Exploratory,2026-11-30. [Complete evidence](statistics/2026-11-30-producer-grid-shifted-input/README.md),
[audited cases](2026-11-30-producer-grid-shifted-input.csv) and
[paired origin comparison](2026-11-30-producer-grid-origin-comparison.csv).

A shifted producer-cell origin changes which valid pixels share a source
scale. Leading/trailing zeros make integer window gathering explicit; they
are not extra nonzero activations. The probe tests the same first128SANA
input-convolution outputs as the earlier origin-zero experiment. All20cases
and their outputs are retained, including weaker variants.

For F2/grid2, source scale records increase256->289 and the oracle padded
INT8 allocation32768->36992bytes. The geometry ledger reduces uncached
window/scale-cell requests2116->1024. These request counts are not physical
reads: caching and packing can change the result. Unique source values remain
32768; compact boundary storage is a separate format/scheduling decision.

All six Integer24 variants match their same-source floating-transform control
bit for bit. Five of six Integer16 variants do too. F4/grid2 Integer16 changes
24source-value occurrences after alignment because its scale spread reaches
two bits, exceeding the one-bit exact headroom of that transform/width.
Integer24 removes this discrepancy. Thus better window alignment does not
alone guarantee that a narrow integer preprocessing path remains exact.

The F2/grid2 relative operator MSE changes from0.0011027(origin0) to0.0011000
(origin-1), a small observation on one operator/input. Increased padding,
metadata, range reconciliation, producer retention and real bank accesses
must be evaluated jointly. No final-model or energy improvement is established.
