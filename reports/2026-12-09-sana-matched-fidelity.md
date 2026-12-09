# Matched-input SANA-Sprint fidelity and temporal correction controls

Four native trajectories provide paired BF16-reference and activation-only
INT8/INT4 reconstruction outputs at **identical denoiser inputs**. Four-point
interpolation correction worsens every measured four-step case at all three
historical anchor positions. Keeping an earlier full residual also worsens
these cases. This rejects these controls for this measured regime, not all
temporal correction or other samplers.

## Population and numerical contract

Use the existing pinned SANA-Sprint0.6B checkpoint, one fixed teapot prompt and
seeds 247019/247020 at each native two/four-step schedule. The
[official model card](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers)
supports one to four steps. Stochastic SCM redraws noise between steps; a
smooth deterministic-ODE trajectory is not assumed.

The probe copies arguments for each evaluation and returns only the unchanged
high output. All four final latents match separate unhooked native generations
bit for bit. Linear and dense1×1 convolution activation inputs use current
symmetric amax ranges over groups of 32, nearest-even INT8/INT4 codes and FP32
scale/dequantization before restoring BF16. Weights and existing arithmetic
remain unchanged. This is a numerical intervention, not native integer GEMM.
All 289 selected module geometries and 6936 quantizer-call records are retained.
Internal low-path ranges follow that evaluation's own layer inputs.

The first campaign completed both two-step traces before the four-step call
failed on an unsupported default intermediate-timestep parameter. Its original
failed report is retained. The corrected second campaign captures only the two
four-step traces. Conditioning recovery for the first prefix is checked against
every recorded conditioning identity, rather than relabelling it complete.

## Local controls and results

Actual four-step model time coordinates are approximately 1.000004, 0.707108,
0.500001, 0.292894. Each interpolation candidate uses three low observations and
one historical high observation. The selector minimizes the absolute-weight
sum using only time geometry, with latest-anchor tie-breaking; it chooses index 2.
Withheld high values only evaluate the prediction. All other anchors, paid
same-input residual anchors, channel-mean corrections and high-only cache
predictions are retained. Their observation costs differ.

The table gives last-step local RMSE divided by uncorrected low RMSE, with the
range spanning two seeds. Values above 1 mean deterioration.

| Field | Activation mode | Interpolation correction | Previous full residual |
|---|---|---:|---:|
| Raw transformer output | A8 |47.050–47.856|1.678–1.694|
| Raw transformer output | A4 |3.857–3.896|1.252–1.260|
| Predicted clean latent | A8 |98.158–105.845|2.489–2.518|
| Predicted clean latent | A4 |8.506–9.281|1.704–1.724|

At the selected anchor, high-field interpolation curvature has clean-latent
RMSE 0.373–0.395. Uncorrected current error is only 0.00375–0.00381 for A8 and
0.0455–0.0469 for A4. Interpolation introduces much larger physical prediction
error. Adjacent residual cosine ranges roughly−0.034 to 0.145 over four-step
traces. At the final step an oracle channel-constant projection explains only
1.24–3.43% of residual energy. This exact projection diagnostic is not a ceiling
for every possible channel correction.

## Reproduction and limits

[Complete evidence](statistics/2026-12-09-sana-matched-fidelity/README.md)
preserves raw observed inputs/outputs, conditioning, complete statistics,
failed-prefix status, analysis and resource observations in about 5.2 MB. No
weights or decoded images are copied. Source revisions/hashes are retained.

Sampler-only replay reproduces all 12 model inputs/timesteps and four final
native latents bit for bit without loading a neural model. Public analysis
reproduces private diagnostic numerical records exactly. Six focused tests cover
polynomial exactness, harmful correction, domain checks, withheld-reference
independence and channel projection.

These are local errors on native high-path states, not complete modified
sampling, decoded-image quality, FID or task acceptance. Once a corrected state
changes, later saved low outputs cannot replace fresh model evaluations. All
paired diagnostic evaluations are paid; no free high reference is claimed.
Host CUDA time and these error ratios do not imply NPU energy savings.

Both model campaigns stayed below the 3 GiB hard memory limit without OOM or
hard-limit events, but reached the 2560 MiB soft limit. Resource records retain
that pressure. Analysis needs no checkpoint load. No extra seeds, phases or
precision sweep was used to rescue the unsuccessful controls.
