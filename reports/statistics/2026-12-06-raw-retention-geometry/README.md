# Conditional raw-cache retention geometry

The [complete report](raw-retention-geometry-20261206/report.json.gz) enumerates
uniform rectangular F2 cohort sizes on all 24 frozen SANA decoder layer shapes.
Both capture geometries and their source reports are hash-bound. Two im2col
placements are alternatives. All frontier reservations, valid source-halo bytes,
padded weight contexts and logical transform/vector counts are retained.

This is a geometry/cost model, not numerical inference or physical performance.
It assumes compact raw BF16 and N-outer scheduling. The twelve-plane result
reservation is conservative and can be improved; bank service and complete
64 MiB DAG residency are not proved. The simple full-input/output/weight
arrangement exceeds 64 MiB on 22 shapes, requiring another schedule or spills.

Source 8f77d196 was clean/public. Successful bounded process state/log are
hardlinked. No model or activation tensors are loaded by this probe.
