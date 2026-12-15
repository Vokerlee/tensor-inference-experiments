# Complete normalized-producer FP8 evidence

First frozen [hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49614687791),
job `152793241344`, attempt 1; source
`63fa62de9c92a528f7c663cdf671161efe15e267`.

`evidence.zip` preserves all five original result members: the complete report,
normalization traces and source words; every receiving output coordinate;
source/input provenance; independent audit; and eight damage controls.
`index.json` exposes the recorded report and provenance without numerical
replay, and binds both attachments by size and SHA256. `hosted.log` is the
original complete CLI job log, including the capsule emitted by the runner.
No unpacked tensor/output copies are retained.

The audit independently certifies every declared FP32 rounding with exact
midpoint cells, including square root through squared positive midpoints.
This verifies an explicitly specified word model, not an actual PyTorch or
target-device LayerNorm kernel. The sources are constructed, rather than a
trained-network capture. Receiving arithmetic is exact on the saved decoded
W8 coefficients; native RHS, accumulation and final task quality are outside
the experiment. Hosted resources are not device latency or energy.
