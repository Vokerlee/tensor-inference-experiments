# Complete-decoder headroom controls: useful h1, but no universal winner

Fixed h1 reduces issued matrix vectors by10.31–13.22% against the established
h6 producer path on the two reused256px latent conditions. Its final image error
is slightly smaller in both. The strongest raw post-transform A8 control still
uses fewer matrix vectors; it has better image fidelity on condition0 and worse
fidelity on condition1. This is a useful quality/work control, not a selected
adaptive algorithm or a measured energy saving.

## Controlled execution

Each comparison executes the complete small-resolution SANA DC-AE decoder,
modifying only the same six ordinary C512 residual convolutions. Other layers
remain unchanged. Source policies use identical prepared W8 banks, K256/N128
products, FP32 inverse and BF16 layer boundaries. The original BF16 decoder is
rerun and matches the corresponding fresh reference bits. Initial producer
quantization and weight approximation remain part of the final error.

Before the integer F2 transform, h limits exponent spread on a common source
window. The common exponent is max(minimum live exponent, maximum live exponent
minus h); nearest-even right shifts introduce additional alignment error.
Smaller h is a numerical control, not fewer fixed-width hardware bits by itself.
No extra receiving matrix multiplication chooses h.

## Results at256px

Counts include actual output-panel multiplicity. PSNR compares clamped images
with each condition's own fresh CPU reference; it is not perceptual task quality.

| Source mode | Condition0 vectors | Condition0 PSNR,dB | Condition1 vectors | Condition1 PSNR,dB |
|---|---:|---:|---:|---:|
|Raw post-transform A8|786432|58.03324|786432|50.22530|
|Producer h0|857360|55.46606|875612|47.15051|
|Producer h1|1071516|57.75145|1110060|50.48349|
|Producer h2|1182212|57.77294|1232968|50.42467|
|Producer h3|1234620|57.59712|Not run|Not run|
|Producer h4|1234728|57.60226|Not run|Not run|
|Producer h5|1234728|57.60143|Not run|Not run|
|Producer h6|1234728|57.60143|1237660|50.45315|

At128px on condition0, h0/h1/h2 issue215060/260932/284376 vectors with
PSNR55.59339/57.53329/57.56858dB. The prior h6 result is288684 vectors and
57.51176dB; raw A8 uses196608 vectors and57.75969dB. These resolutions share a
condition and are not independent samples.

The aggressive h0 control saves30.57%/29.25% of producer h6 vectors at256px, but
loses about2.14/3.30dB. Preserve this failure rather than averaging it into a
benefit. h1 saves13.22%/10.31% and improves PSNR by0.150/0.030dB; its raw-space
relative L2 need not have the same ordering as clamped-image PSNR. All such
metrics and layer-wise work/rounding diagnostics are retained in the summary.

On condition0, h5 and h6 give identical final bits, consistent with the previously
observed maximum source exponent spread of five. Lowering an unused allowance
does not change actual codes or work. h4 has the same vector count but slightly
different output; counts alone do not characterize numerical changes.

## Consequences for runtime selection

A smaller source-alignment error does not guarantee a smaller final decoder
error. The observed non-monotonicity is compatible with several propagation and
rounding mechanisms, but does not identify contraction or mutual cancellation.
That requires paired local-error and downstream-error measurements on matched
inputs, using the existing article's evaluation distinction.

A fixed h1 is not an original dynamic policy. The next mechanism should use
current source metadata and an explicit error/cost rule, without per-network
calibration or candidate receiving products. Compare against these fixed modes,
the existing compact source certificate and raw single-A8 execution. A source
norm certificate must specify whether it includes initial producer quantization;
an alignment-only bound cannot be presented as a network-quality guarantee.

Additional producer vectors require LHS delivery and128 FP32 output scalars.
Their cost must be offset by demonstrated source-storage/transform/reuse benefits
under the same local-memory capacity and output service. Vector reductions from
h6 do not establish superiority to the cheaper raw control, which h1 still
exceeds by36.25%/41.15% at256px. No target energy or latency is measured here.

## Evidence and limits

Fourteen complete comparisons cover two already captured latent conditions and
two resolutions; condition1 has a fresh two-repeat bit-identical reference.
Fourteen independent NumPy saved-array audits recompute final quality and all
zero/one/two-product multiplicities. Every raw-control output is invariant within
a condition/resolution, and h6 repeats the prior condition0 result exactly.
Audits verify saved arrays/counts, not an independent neural-network forward or
unsaved source histogram reconstruction. The changed six layers account for
25.24% of observed dense3x3 MACs at these sizes, not an energy/request fraction.

The [complete evidence capsule](statistics/2026-12-06-propagated-headroom/README.md)
preserves30 compressed reports and73 attachments with exact hashes. Maximum
quality-run RSS is1423184KiB within a1800M/no-swap/two-CPU scope. No model is
downloaded or copied. CPU duration is diagnostic and unrelated to target cycles.
