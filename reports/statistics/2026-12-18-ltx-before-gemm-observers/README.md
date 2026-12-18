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

## Results

Winograd meets the declared tolerance on 38 of the 40 regions. Test
outcomes pool exactly one held-operator prediction per region:

| Score family | Safe Winograd selections | Invalid Winograd selections | Abstentions |
| --- | ---: | ---: | ---: |
| Raw input | 25 | 1 | 14 |
| Prepared scales | 25 | 2 | 13 |
| Prepared residual | 32 | 1 | 7 |
| Fixed im2col | 0 | 0 | 40 |

Here a safe selection means it passed on this archived sample. Every
fitted family admits the failed region of operator 29 in its held fold.
The scale family also admits the failed region of operator 25. The raw
rule in the operator-25 fold safely selects four of eight regions and
costs 19,664 ticks before paid observation, versus 20,840 for fixed
im2col. Its available margin is 1,176 ticks per call, or 147 per region
on average. A separate raw pass consuming 256 B per tick would require
288 ticks per region for the 73,728-byte patch, before the arithmetic.
For this schedule the raw observation would need to share the input
path or otherwise avoid a full extra read. These timing comparisons
apply to the target calls and follow the frozen complete-source
service contract. An invalid selection cannot claim a timing win.

With hindsight, thresholds on raw crest and maximum cell residual
select 31 and 33 safe regions with no violations. The residual
threshold is approximately 0.50000163 of a quantization step.
It separates values extremely close to the ideal half-step and cannot
be interpreted as a stable signal across arithmetic implementations.
The threshold rules trained on different calls do not validate this
retrospective ceiling. Even when a score is available during existing
preparation, a late full-patch summary may block issue or keep the raw
fallback live longer.

## What the information can prove

Consider rows `(1,1/512,0)` and `(1,0,1/512)`, with common INT8
scale `1/127`. Their whole integer code agrees and their raw and
residual value multisets are identical. Let the unquantized right
operand map the first coordinate to `(1,0)`, the second to zero,
and the third to `(0,8)`. The quantized product is `(1,0)` in both
cases; the references are `(1,0)` and `(1,1/64)`. After RMS
normalization the first case is exact. The second coordinate alone
gives a relative error above 1/128 in the other case, even with
nonnegative RMS epsilon. A deterministic gate that sees the code and
symmetric raw/residual summaries cannot accept the common observation
with a sound guarantee. This fixed-weight control isolates a class of
observers. It does not assert an identical-code collision in the
measured LTX inputs.

The archive tests select low-dimensional scores and evaluate them on
other calls of the same captured clip. It contains two negative
regions, so it cannot estimate safety frequency or prove that another
observer would fail. No matching independent media test of this
selector or full decoder deployment is included.

Run from repository root with Python 3 and the versioned inputs:

```sh
PYTHONPATH=scripts python3 reports/statistics/2026-12-18-ltx-before-gemm-observers/replay.py --output /tmp/ltx-before-gemm-observers.json.gz
```

[Hosted CPU validation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50315379330)
checked 3,932,160 transform/quantizer cells and all held folds.
An initial run stopped on an incorrectly transcribed archive hash for
operator 31. The corrected hash binds the original checked-in
container. [Evidence](evidence.zip) contains region scores and
thresholds. The [hosted log](hosted-log.json.gz) preserves provenance.
