# Propagated fixed-headroom controls

Thirty compressed reports preserve fourteen complete decoder comparisons,
fourteen independent saved-array/count audits, a fresh two-repeat reference for
the second cached latent condition, and the execution/summary manifest.
Seventy-three attachments retain outputs, input/reference evidence, commands,
logs and portable summary code. Content-identical files are deduplicated in the
archive; new attachments are hardlinked from completed immutable results.

Executed public source: `3a84088d851fa42c36f61bafd418bc4d1d46b7be`.
Every quality comparison modifies only six ordinary C512 residual convolutions,
with identical prepared W8 banks between source policies. It reruns the original
CPU decoder and compares its output bits with the appropriate fresh reference.
Condition0 covers h0/h1/h2 at128px and h0..h6 at256px; condition1 covers
h0/h1/h2/h6 at256px. The second condition is another previously captured latent,
not a newly generated independent evaluation set. These are complete decoder
runs at small resolutions, not complete diffusion generations or FID.

The audits independently recompute saved-output quality using NumPy BF16
rounding and verify all logical product multiplicities. They do not independently
execute the network or reconstruct unsaved source histograms. Source alignment
statistics compare against already producer-quantized inputs, excluding initial
quantization error. Logical vectors are not physical energy or target cycles.

[Manifest](index.json) and [attachment checksums](evidence.json) are verified by
`archive_selective_reference_evidence.verify_all`. The execution folder includes
`fixed-headroom-summary.json` and `summarize_fixed_headroom.py`; run the latter
from an experiments checkout with the preserved result paths restored.
