# MXFP8 covering-scale headroom on archived GLUMBConv rows

The proposed combined-exponent correction could avoid a context
switch if relocating a dyadic scale would exceed an ordinary
E8M0 exponent field. This check asks whether that particular
obstruction occurs on the existing SANA-Sprint GLUMBConv
samples under the predefined test radii ±16, ±32 and ±64.
It holds the weight-side offset at zero.

The [parent archive](../2026-12-09-glu-storage-residency/README.md)
contains 56 sets, 16 rows per set and 2,880 channels per row.
Its original, independently checked codec rounded signed INT8
values with a covering dyadic step per 64 channels. This replay
reads only the archived codes and exponents, checks all 56
package hashes and splits each 64-channel group into two
32-channel groups. For maximum absolute code \(q\) and step
\(2^e\), the original maximum magnitude in that half lies
between \(2^e\max(0,q-1/2)\) and
\(2^e\min(127,q+1/2)\). The upper cap follows from the
original no-saturation rule. Tie endpoints are included
conservatively. The checker evaluates both extremes with exact
integer comparisons and verifies every unique boundary with
rational arithmetic.

Use the explicit covering rule \(a=\max(-127,
\lceil\log_2(M/448)\rceil)\) for a nonzero maximum \(M\).
A whole zero parent contributes no active scale. A half with
all zero codes but a nonzero parent is kept uncertain instead
of discarded. This rule produces an envelope for the scale a
hypothetical MXFP8 E4M3 encoder would select. The experiment
does not re-encode or evaluate the original network.

All 80,640 half-blocks lie in the conservative scale exponent
envelope \([-14,-4]\). In 2,465 cases the existing codes leave
more than one possible chosen exponent. There are no all-zero
parent groups or all-zero-code half-blocks. For the zero-offset
view, the entire envelope remains representable after any
compensating integer shift in \([-131,113]\). All 896 rows
therefore pass each of the three predeclared symmetric radii.

This excludes E8M0 field headroom as a justification for adding
a local exponent correction **on these captured operands at
these tested shifts**. The shift intervals are counterfactual
inputs, not observed gate choices. This says nothing about
the error of replacing a gate, product alignment and FP32 range,
metadata timing, accuracy of a new E4M3 mapping or the bounds
for inputs outside the archive. Those restrictions must hold
independently when comparing hardware.

```sh
python3 -B scripts/check_mx_archive_headroom.py --output /tmp/mx-archive-headroom.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50844152510)
at `52157415aa61338458e302a69079eb092b301037` produced
[result.json](result.json). The restored capsule and result
matched their recorded SHA256 values.
