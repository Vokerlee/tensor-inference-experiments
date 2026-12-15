# Common scale certificates for clamped normalization

This experiment checks a receiving stage of the form `x / max(norm(x), eps)`.
It separates a positive common scale mismatch from the remaining uncertainty
of a low-bit product. If an implemented vector is outside the clamp, the
worst error over an interval of possible common scales is attained at the
smallest scale. A residual ball can still hit the clamp even when its angular
error is zero, so a valid exterior certificate checks both conditions.

For scale fitting, each partial vector has a positive reference-to-decoded
scale ratio and an upper bound on its norm. Divide the triangle-inequality
radius by the proposed common gain. As a function of the reciprocal gain the
objective becomes a weighted absolute deviation. The case producer uses a
weighted median and applies the clamp-derived cap on the reciprocal.

The independent audit checked sharp geometric witnesses in 11 cases and
enumerated every relevant fitting breakpoint in eight cases. It rejected
four invalid certificate controls. Five fitting cases pass the specified
tolerance using the fitted gain, compared with four using gain one. In the
extra accepted case both partials have scale ratio 1/2. Their common gain
accounts for the entire error. A negative case uses scale ratio 1/8; ignoring
the clamp cap would incorrectly authorize a zero-error angular certificate.

The result is exact for the declared rational fixtures. The per-partial norm
bounds and scale ratios are inputs to the certificate. Acquiring them, finite
arithmetic enclosures, scheduling recovery and application quality are distinct
questions. No network execution or accelerator energy measurement is part of
this protocol.

The [verification record](index.json) binds the source and retained records to
the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49676030545).
