# Invocation scope for the paired observation experiment

This is the original 42,826-byte SANA operand-capture JSON report, retained
verbatim; SHA-256 `926f7d3d653d1f884025090f56ec6eb1e2b399e1c1ec400cded3f4100a3d8a58`.
The original producer is `scripts/sana_projection_capture.py`; its recorded
SHA-256 matches the current source. No model or activation arrays are copied.

Calls 0, 14, 27, 28, 42 and 55 correspond to the six existing SANA cases.
The producer maps `[batch, channels, height, width]` into matrix rows by
`permute(0, 2, 3, 1).reshape(-1, channels)`. Each full invocation has 1024 rows,
K=2880 and N=1152. Only 16 evenly spaced rows were captured. Matrix error
measurements on those rows do not establish unsampled-row or whole-model quality.

A bank prepared once can potentially serve fixed-input row groups within one
invocation. This is a causal scheduling opportunity, not validated weight-load,
port, finite-arithmetic or energy behavior. Whole-invocation risk needs a union
budget over all groups even when one bank is shared. No temporal reuse between
diffusion steps is inferred.
