# Coarse residual mean/range correction abstains on every retained real output

The grouped realized-residual observer offers **zero corrections across
159,744 output coordinates** on eight saved ConvNeXt/SANA input groups, even
with ideal arithmetic and exact metadata. Independent rational replay confirms
every interval. The favorable two-coordinate finite examples therefore do not
justify implementing this particular G256 correction path in hardware.

## Executed scope

[Run 48917397109](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48917397109)
passed five tests, the complete producer and independent scalar Fraction replay
at `10aa1ee56bc2ae22e5e455a8c972b532ccc42505`. The auditor imports neither the
new producer nor its interval implementation. It reconstructs the quantizer
through the earlier independent RNE path and checks all exact centers, radii,
residual statistics, weight summaries, identities and aggregates.

The inputs and complete output domains are unchanged from the earlier
full-output/native-baseline controls. This is **eight groups in two families**,
not the earlier 20 N128 panels in three families and not full-network inference.
No rows are replicated to represent unseen data. All 128 or 16 retained rows
are checked. The SANA final logical reduction group has 64 valid coordinates;
its statistics are not padded to 256.

| Saved groups | Shape M,K,N per group | Groups | Checked output coordinates | Corrections |
|---|---|---:|---:|---:|
| ConvNeXt native224 and full-row captures | 128,768,192 | 2 | 49,152 | 0 |
| SANA blocks 0,14,27 at two saved steps | 16,2880,1152 | 6 | 110,592 | 0 |
| Total | | 8 | 159,744 | 0 |

The source is the same BF16 baseline, followed by the same nearest-even A8
power-of-two quantizer. The receiving weights are the **same fixed W8** values
as in the native parent; the diagnostic does not improve the baseline by
changing weight reconstruction. All input, candidate and weight identities
match their immutable parent records.

## Why no receiving GEMM is needed to rule out this correction

For actual residual e=q-x, the observer computes a center T and radius A for
the receiving error from group sums, minima and maxima plus prepared weight
row sums and centered absolute deviations. For an already computed linear
candidate p, the reference interval is [p-T-A, p-T+A] under ideal arithmetic.
Clamping p changes it exactly when |T|>A. The test can check that condition
without computing p or the reference product.

In every output here, |T|<=A. Adding a sound receiving-arithmetic allowance or
constructing wider outward endpoints cannot remove p from its interval.
Thus finite arithmetic engineering alone cannot rescue the action rate of
this same observer on these saved inputs. This is an exact consequence of
the interval, not a sampled claim about a confidence law.

All centers/radii are retained as complete integer numerators with per-row
dyadic denominator powers. The independent replayer uses scalar Fractions
instead of the producer's aligned-integer accumulation. No receiving GEMM,
spectral computation, random bank or final neural inference is performed by
either implementation.

## Resources and unsuccessful attempts

The successful producer used 6.16s elapsed / 228,092KiB peak RSS; independent
replay used 10.12s / 172,980KiB on the bounded standard hosted CPU runner.
These are reproducibility measurements, not chip timing or energy.

Four unchanged pinned weight intervals, totaling 20,496,384 payload bytes,
were fetched into an owned transient cache on that runner. No full model,
new parameter selection or local parameter download was used. The complete
producer ran twice because the first completed run's auditor parser did not
accept the workflow's positional output directory. Both parameter receipts
and all earlier result bytes are retained. The earlier import failure ran
neither producer nor weight download. The final five-test pass and full audit
follow those two interface fixes; no numerical threshold was relaxed.

The observer would still require O(K) live source work, 2NG prepared S/D values
for N outputs and G groups, and O(NG) control. Its three live statistics per
source group would occupy 12G bytes if represented by three FP32 fields,
**before** quantizer scales and any other protocol fields. Exact descriptors
in this diagnostic do not prove that FP32 field precision is sufficient.
Coefficient delivery, ports, buffers, readiness and all 128 FP32 output lanes
remain paid. With zero useful action, none of these costs has a correction
benefit to offset in the tested interface.

## Decision and limits

Park the **specific coarse mean/min/max residual interval and clamp** as a
practical path for these dense saved receivers. Do not start a smaller-group,
new-model or seed sweep merely to recover a favorable count. A subsequent
algorithm must supply different consequential information, change the
computation/error law, or use a different explicit quality contract.

This does not show that quantization itself is useless, that A8 violates task
accuracy, or that all cheap observers fail. The strong unchanged A8 control
remains essential. Nor does it rule out the logical-mask constructions or
other nonlinear/structured receivers. No native endpoint, task-quality,
physical energy, schedule or novelty advantage is established.

The [complete evidence](statistics/2026-12-12-realized-linear-opportunity/)
retains all intervals, statistics and both complete producer outcomes without
duplicating the eight identical case files. Final capsule: 3,740,069 bytes,
SHA-256 `93ee372f74b7c58ea29f61522d301c056ed1284be2cb2887b82d6fd3d79e8696`.
Report SHA-256:
`7cb71c4e18c0493f21d0fec5d014bc30a828dccfefc997fe74124ac50b6841fa`.
