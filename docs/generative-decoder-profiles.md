# Image and video decoder shape profiles

`profile_generative_decoders.py` executes pinned decoder configurations on the
Torch meta device. No weights or numerical activation values are loaded.
It records every executed Conv2d/Conv3d call, including repeated causal chunks,
and checks total matrix/convolution work against an independent dispatch FLOP
counter. The observed root includes post-quantization projections outside the
decoder module; encoder modules contribute no events during decoding.

Run with the pinned modern-model Python environment:

```sh
python scripts/profile_generative_decoders.py --model sana-sprint --output results/sana-decoder.json
python scripts/profile_generative_decoders.py --model sdxl --output results/sdxl-decoder.json
python scripts/profile_generative_decoders.py --model ltx-video-097 --output results/ltx-decoder.json
python scripts/profile_generative_decoders.py --model wan22-ti2v --output results/wan-decoder.json
```

Each default input shape is recorded in the report and can be replaced with
`--latent-shape`. The LTX configuration requires a timestep condition, which
the shape execution supplies. Wan uses its actual chunked decode calls.
Checkpoint revisions, complete VAE configuration, file/source hashes and
Torch/diffusers versions are preserved in every report.

## Interpretation

Candidate flags mean dense unit-stride, unit-dilation kernels with spatial3x3
or full3x3x3 geometry. They do not establish useful integer accuracy, array
utilization, transform overhead, causal scheduling or traffic savings.
Kernel events are not deduplicated by module name. Padding includes internal
causal/cache behavior that cannot always be inferred from `module.padding`.

The denominator is the complete executed decode path's dense matrix/convolution
MACs. It excludes the denoising transformer and text encoder. Percentages are
neither whole-generator energy shares nor measured runtime. Meta input values
do not supply range/outlier statistics; those require real-weight execution.

The papers describing [LTX-Video](https://arxiv.org/html/2501.00103v1) and
[Wan2.1](https://arxiv.org/html/2503.20314v2) explain VAE architecture and causal
state. The later pinned LTX0.9.7/Wan2.2 configurations are distinct identities;
their dimensions are read from the actual checkpoint rather than copied from
the earlier papers.
