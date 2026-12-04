# Cross-coordinate scale-sharing control

Retains900 per-operator/group/width/coordinate-cluster records and36 aggregate
summaries from the existing25-layer F2 and25-layer F4 native-source captures.
Source `f58d753b` is public. Inputs remain byte-verified in the
[original operator capsule](../2026-11-24-winograd-operators/README.md); no
checkpoints or large arrays are copied here.

The first audit verifies exact numerical replay of the exploratory pilot.
The second independently counts all zero-code vectors from current maxima:
ties-to-even rounds a complete vector to zero exactly when its maximum
magnitude divided by the shared step is at most one half. No quantized-code
array is used by this check. These checks do not validate receiving output or
whole-network quality.

```sh
.venv/bin/python scripts/archive_statistics.py --verify \
    --output reports/statistics/2026-12-04-crossplane-scale-control
.venv/bin/python scripts/probe_crossplane_scale_sharing.py \
    --output results/reproduced-crossplane-control
```
