# A bounded repair queue does not select the best precision work

Four current-row work-admission rules now execute inside complete cropped
SANA DC-AE decoder forwards. All four keep repair work bounded, yet all trail
the simpler zero-point8 control on both256 px conditions in both raw MSE and
image PSNR. This first service-only rule has therefore not improved precision selection
under these quality comparisons. Keep its bounded executor and negative data
for subsequent comparisons.

## Executed algorithm and comparisons

The [frozen screen](2026-12-07-refinement-admission-screen.md) declared the rule
and its conservative schedule. Each current FP32 post-F2 row supplies A8 and A9
candidates. A9 is admitted only if its HIGH degree is1–8 and the complete repair
work fits a bounded outstanding-work counter. Otherwise symmetric A8 is used.
Fine/coarse steps and codes are actually applied before integer products and
the subsequent neural operations; later rows arise from the changed trajectory.
No calibration, label, future source row or extra receiving GEMM selects a mode.

One source choice is shared by every N128 panel. The declared schedule drains
LOW/HIGH at each panel boundary and replays all correction work; it neither
credits future service early nor reorders weight panels for free. A dedicated
repair lane is proposed, not presumed spare VCU capacity. Its abstract periods
and the physical source/cache/port obligations remain as in the frozen screen.
The CPU numerical forward does not execute target clock cycles.

Global service settings are one-half or one repair step per array period,
with capacities8/32 steps. All four were chosen before new quality comparisons.
Source batch size16 regions is part of this adaptive protocol. The whole
cropped decoder runs; only six ordinary C512 convolutions change. Original,
symmetric8, zero-point8, S4 and S8 are replayed under the same arithmetic and
match their previous output/quality/count identities. The128 px pilot and all
weak cases remain saved; no new prompts, FID or1024 numerical quality are tested.

## Actual quality and repair work

Image PSNR uses the existing BF16 scale/shift/clamp postprocessing and compares
against the same original BF16 decoder. Raw MSE is also retained. Neither is
population task accuracy or perceptual validation.

| Policy | Image PSNR, condition0 /1 (dB) | Sparse128-component steps, condition0 /1 |
|---|---:|---:|
| Symmetric8 | 58.033 /50.225 | 0 /0 |
| Zero-point8 | 58.787 /51.622 | 0 /0 |
| Fixed S4 | 58.914 /51.377 | 436544 /278544 |
| Fixed S8 | 59.244 /52.137 | 1385364 /1232504 |
| Half-rate, capacity8 | 58.455 /50.865 | 297988 /310644 |
| Half-rate, capacity32 | 58.455 /50.951 | 342072 /360348 |
| One-rate, capacity8 | 58.622 /51.331 | 523748 /528880 |
| One-rate, capacity32 | 58.426 /51.468 | 589364 /628492 |

Every non-original case issues786432 LOW array vectors; no HIGH matrix pass
is executed. One-rate/capacity8 uses more repairs than fixed S4 on both inputs
but has lower image PSNR on both. Capacity32 uses still more work and improves
only condition1 relative to S4; it remains below zero-point8 on both. Half-rate
rules are also below zero-point8. This rejection is not merely an artifact of
the displayed image observer: every admitted variant also has higher raw MSE
than zero-point8 on both conditions.

More accepted work does not imply a better final result. For example,
one-rate/capacity32 degrades condition0 relative to capacity8 despite performing
65616 more repairs. Equal image PSNR for the two half-rate condition0 cases
does not mean equal outputs: their raw arrays and raw MSE differ. No error
cancellation or causal layer-sensitivity mechanism follows from these scalar
comparisons.

## What the allocation diagnostic actually establishes

A same-source diagnostic uses the preserved frozen S8 trajectory to separate
resource allocation from changed-input effects. On those rows, one-rate/
capacity8 rejects10971/5132 of the41272/24815 rows whose fine degree is1–4,
while selecting9628/12976 rows with degree5–8. The latter consume58187/80060
of130973/131900 accepted source repair steps. These are source positions before
four-panel repetition.

Thus the greedy rule demonstrably spends substantial work on expensive rows
while rejecting some cheap rows. It does not show that those choices cause the
observed final quality loss: a different policy needs a fresh trajectory.
A cost-ranked alternative must account for source holding/reordering, hardware
control, complete quality and existing ranking/pruning literature; sorting
alone is not a new inference contribution.

## Work, representation and evidence boundary

The admission counter and independent auditor cap actual current-source work
for every batch; this is a useful feasibility property. Frozen state projections
must remain labeled frozen rather than substituted for fresh network timings.
All shared-panel repairs are counted four times. Physical programming,
source production, bank conflicts, ordinary dequantization/inverse work and
other live buffers remain outside the isolated service model. Its counter
bound is not a whole-RESULT-memory proof or energy saving.

The executable reference actually evaluates both encodings and retains full
arrays. Its declared logical source header contains a four-byte scale plus a
one-byte HIGH degree, followed by two bytes per selected index/coefficient.
It is not a deployed packed source codec; aligned SRAM transactions and source
cache retention are separate requirements. Existing control header ledgers use
different logical conventions, so they are not physical transfer comparisons.

The [immutable capsule](statistics/2026-12-07-service-decoder/README.md) contains
all final arrays, source rows, weak cases, commands and resource logs. Three
independent saved-evidence audits reconstruct decisions using serial completion
times, check reuse/work/metadata and recompute quality from final arrays. They
cover3981312 output words,14155776 logical receiver rows and2654208 trace rows.
All83 affected tests pass, including exact integer receiver comparisons and
old policy regressions. Neither the auditor nor green tests establish
standalone novelty or target energy.

Zero-point8 also performs offset corrections and reads prepared sums, whereas
the admitted symmetric rules do not. Lower quality than that baseline alone
therefore does not prove energy dominance or rule out a useful lower-quality
operating point. Fixed S4 is stronger on condition0 in quality and repair count,
but its queue/drain behavior differs. A matched-quality physical comparison
is still required; this study rejects a quality-improvement claim, not every
service-aware precision mechanism.

Retain the rule as a bounded execution component and a negative quality result.
Next comparisons should broaden operator coverage and improve the quality/work
criterion, with strong affine and fixed controls; another capacity sweep on
the same two inputs is not the next research discriminator.
