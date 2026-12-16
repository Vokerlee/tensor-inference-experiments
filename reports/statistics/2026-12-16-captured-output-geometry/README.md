# Output geometry and fixed-weight receiver collisions

This replay uses the same 96 low-bit ConvNeXtV2 projection configurations and
the same imposed clamped length-normalizing receiver as the captured frontier.
It asks whether supplying more weight information or restricting adversarial
sources to the actual quantizer changes the receiver guarantees.

## Weight geometry

For each K128 or K256 panel, the exact output Gram of the archived reconstructed
matrix conditions the allowable residual after that panel product is observed.
The compact comparison uses an output-diagonal absolute-row-sum majorant.
Neither guard certifies any of the 96 cases at the four tested thresholds.
At the loosest cosine 4/5, full-Gram geometry admits a compatible adverse
output in 92 of 96 K128 cases and 93 of 96 K256 cases. The other cases remain
open under the finite search. These witnesses preserve the decoded partials,
the panel source moments and the weight Gram. They can be realized by
continuous alternative source residuals under the same weight matrix because
each panel has spare source-nullspace dimensions. The full-Gram probe does
not restrict those residuals to the quantizer's source cells.

## Same codes and same actual weights

The second search permutes recorded source values only inside one quantization
group and one decoded-code cell. It preserves maxima, scale decisions, decoded
codes, three unweighted source moments, and every implemented partial product.
The independent auditor re-encodes each witness and recomputes its product using
the same reconstructed weights. For each row below, the original passes and
the legal permutation fails the same receiving contract:

| Minimum cosine | Cases where original passes | Legal same-weight collisions |
| --- | ---: | ---: |
| 399/401 | 2 | 2 |
| 143/145 | 26 | 26 |
| 63/65 | 60 | 55 |
| 4/5 | 96 | 32 |

The 32 loose-tolerance collisions span all 12 captured spatial source rows
under at least one setting. They are paired counterexamples, not independent
images or an estimate of occurrence. They show that a sound controller
depending only on the preserved observations must leave those cases
unresolved or recover. No such restriction is established for a controller
with position-sensitive source observations or a separately certified
smaller source domain.

A dense symmetric FP32 output Gram for 128 lanes has 33,024 logical bytes
per bank, versus 512 bytes for a full-width FP32 output diagonal. For reference,
the K128/N128 and K256/N128 FP4 weight bodies are 8192 and 16384 bytes before
headers. This is a storage comparison. The dense policy is an information
control, with neither a proposed live dense guard nor a measured speedup.

The [verification record](index.json) binds all 96 cases, the four rejected
controls, archived input hashes and raw logs to the
[verified hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49683746814).
Two preliminary jobs failed on archive imports. A third stopped when its
auditor passed format and mode in the wrong order. The verified job retains
identical producer case bytes to that third job.
