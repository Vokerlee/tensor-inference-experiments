# Scalar score gating is real; coarse LTX packet gating is weak

The exact existing selectors need no squared-error or margin contribution where
both reconstructed candidates coincide. This includes nonzero coincidences.
The measured scalar opportunity does not translate into whole128-lane packet
gating on the saved LTX rows. This is a useful implementation control, not a
new quantization method or established hardware energy gain.

## Matched observations

Both runs use the same336 entries and29687808 valid values as the
[microscale source comparison](2026-12-06-microscale-generative-sources.md).
No weights, model, receiving product, calibration or new trajectory are loaded.
Original source hashes/direct FP4 codes are checked; every error-difference,
uncertainty margin and both decisions match the dense integer oracle exactly.
The second run adds an ordinary all-zero candidate-packet control and matches
all first-run source/score/mode identities. All negative cases remain saved.

| Cohort | Inactive scalar lanes | Inactive32 packets | Inactive128 packets | Inactive128 beyond all-zero |
|---|---:|---:|---:|---:|
| sana-dc-ae-post-f2/input0 | 58.7097% | 17.2569% | 16.4869% | 0.0014% |
| sana-dc-ae-post-f2/input1 | 58.6191% | 17.2383% | 16.4926% | 0.0071% |
| ltx-denoiser-projection/self_attention_out | 34.5628% | 0.0760% | 0.0000% | 0.0000% |
| ltx-denoiser-projection/ffn_last | 51.5207% | 1.9864% | 0.0000% | 0.0000% |

Packets are contiguous valid chunks within each existing source row/group;
short tails remain short. They are hypothetical score-unit lane groups, not
observed memory transactions or a new array mapping. SANA post-F2 coefficients
and LTX sampled projection rows have different observation locations.

Coincidence requires an equality test after producing the candidates. Both
candidate queries and range observation remain. A divergent pair can have a
zero squared-error difference but a nonzero uncertainty margin; such a value
cannot be dropped from the certificate. No reduction-tree saving is assumed.

## Research decision

Per-lane operand gating can remove some score arithmetic while preserving
the current quantization exactly. A128-lane all-or-nothing enable is ineffective
on these LTX samples. Scalar gating and compaction need their own control,
ports, routing and timing costs; inactive percentages are not energy savings.
A cheaper rule that avoids producing full score/reference streams is therefore
a more useful next discriminator than assuming a large controller improvement.

The [evidence capsule](statistics/2026-12-06-coincident-lattice-scores/README.md)
preserves both full reports, matching cohort counters and logs.35 focused
gate/selector/frontend tests pass. Host CPU duration is not target timing.
