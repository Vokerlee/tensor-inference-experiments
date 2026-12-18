# Input observers for choosing the LTX spatial Winograd route

Test all five native conv1 calls at the 256-input-channel, two-output-panel
geometry, 40 regions from the same existing 128px capture. The two
operators where [source-cut waiting](../2026-12-18-ltx-decision-source-cut)
can pay are included, and error labels come from the same archived
relative RMS test after RMSNorm at 1/128. No candidate product, output
norm or label is passed to the runtime score. Scores are:

- Maximum raw magnitude, mean raw square, and their crest factor.
- Maximum group scale, mean nonzero-group scale square, and scale crest.
- Relative squared operand residual and largest normalized residual.

Reconstruct the archived F(2,3) input transform and check group containment
and nearest-code cells against the capture. Quantized codes and scales
are used only to compute scores that would be available after the
corresponding preparation stage. The assumption that a low or high
score is safe is tested by a software threshold with either direction
and an abstain option. Fit it on four operators and evaluate on the
fifth, then rotate. Select by training admissions with zero training
violations, with a predeclared tie order. Also report hindsight
thresholds for each feature separately across all regions. They give a
finite-menu ceiling for the empirical rule, not a numerically certified
controller or generalization to independent videos. The fallback is
archived im2col for cases where its receiver tolerance passes.

Use the same serialized completion prices as the source-cut result for
the two target operators. Give the observer zero processing cost first
and count unsafe admissions separately from speed. Raw-only decisions
still wait for the raw patch in this model. Whole-Winograd scores need
384 K256 packets and the raw fallback. Retaining both throughout the
choice needs 173,568 B before any extra statistic workspace. Releasing
the packed trial and recomputing it on acceptance is a different policy.
In particular, one independent residual update per transformed value
costs at least 768 lane ticks per region at 128 updates per tick
if charged as an additional serial pass. An implementation with
overlapped preparation or fused updates demands a separate schedule.
