# A retained bit preserves a restricted future quantization menu

A complete exact replay of65,533 normalized source values preserves every
tested direct quantization code and every permitted sequential update with
an initial symmetric INT8 code plus one retained bit. Ordinary double
rounding disagrees on768 of the589,797 unclipped source/level queries.
These are deterministic finite-domain counts, not neural error frequencies
or hardware savings.

[Complete evidence](statistics/2026-12-12-dyadic-continuation/README.md),
[hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49024770580).
Source `8cebbe44c816ca7705fe3ff7586e397e1e89fedb`; eleven tests passed.

## The exact menu

Let n be nearest-even rounding of x/Δ, with |x|≤127Δ and no initial clipping.
The future step is2^hΔ for integer h≥0. A query may then clip its integer
answer to any supplied symmetric code limit. It must reproduce direct
rounding of the **original** x, rather than rounding an already changed value.

A fine rounding cell meets a coarser dyadic midpoint only at its center n.
For n≠0, that occurs at one level: the number of trailing zero bits in |n|
plus one. A retained bit selects the correct side at that level, including
nearest-even tie ownership. Other levels use n alone; a zero code always
returnszero for this non-finer menu. The implementation and independent
auditor use different algorithms to evaluate this rule.

Unclipped recoding can update the bit and retain further non-finer queries.
It does not retain permission to return to a finer step, recover the original
activation, or overwrite the state with an arbitrarily clipped answer.
This is a numerical state prototype, without packed9-bit storage or a new
native matrix-operand type. Retained rounding bits and correct rerounding
already have established arithmetic precedents; no novelty claim follows
from this finite check alone.

## Complete coverage

The source family contains numericalzero and signed M·2^k with odd M1..255,
k−255..6 and magnitude≤127. It covers the normalized-ratio family of finite
BF16 inputs and the declared current-containing POTINT8 steps by a finite
superset; not every generated ratio is asserted to be an actual input/scale
pair from one physical tensor. Primary checking uses exact integer and
Fraction arithmetic offline, rather than approximate reciprocals or a device.

| Checked object | Complete count |
|---|---:|
| Canonical source values | 65,533 |
| Fine rounding ties | 254 |
| Unclipped queries, h0..8 | 589,797 |
| Clipped queries, bounds1/7/127 | 1,769,391 |
| Further queries after unclipped updates | 2,948,985 |
| Distinct BF16 certificate signatures | 257 |
| Continuation or update discrepancies | 0 |

All higher levels arezero because the source magnitude is below128. Clipping
at other integer limits is deterministic postprocessing, not inferred from
sampling three limits. The257-source BF16 certificate needs more than8fixed
scalar bits for this menu; the code-plus-bit state supplies a9-bit logical
upper representation. This is not a9-bits-per-value lower bound on joint,
variable-rate or distribution-dependent encoding.

Baseline mismatches by h0..8 are0,384,224,96,40,16,6,2,0. A single source can
appear at several levels. Of the source values,63,489 already round tozero;
the family deliberately spans many tiny exponents. These counts must not
be interpreted as a distribution of network activations or an expected
admission/quality improvement.

## Boundaries deliberately preserved

The direct sources3/4 and5/4 share nearest code1. At step2 their correct
codes differ, although ordinary double rounding returnszero for both.
The retained bit distinguishes them.

The same retained state for17/4 and9/2 cannot answer the arbitrary-scale
query380/127: its correct codes are1 and2. Likewise sources3,7,15 collapse
to clipped code1 at step2/limit1, but later step8/16 queries have three
distinct pairs. Answering a clipped query is compatible with the original
carrier; replacing the carrier by that clipped answer changes the task.

Finally, the BF16 payloads(0,0) and(3/4,3/4), each with an unchanged anchor,
have identical scalar states at producer step2. Quantizing their sum at
step2 gives0 and1. Four fixed anchor fixtures use the existing POTINT4/8
encoder and retain complete codes/scales/words. This demonstrates that the
scalar menu is not closed under a mixing consumer; it is not an impossibility
result for every representation of the same size.

Eleven tests include invalid initial clipping, malformed codes/bits/levels,
negative and tie cases, tiny ratios, changed query/update words, altered
certificate/control values and truncated/reordered table records. The
independent auditor imports no producer rounding, encoding or update code.

## Cost and scope

Hosted producer CPU/wall time was3.99/4.03seconds with45,412KiB peak RSS;
the independent audit used7.55/7.58seconds and42,820KiB. These are bounded
reference-validation resources, not costs of an accelerator implementation.
All runs retained the512MiB/180CPU200wall/8-minute/8MiB limits. No models,
weights, neural data or additional receiving GEMMs were acquired or computed.

The capsule stores the complete source/state/output/update table and all
controls. Clipped and subsequent-query arrays regenerate from retained
integers, as specified in the evidence README. Local preservation checked
bytes, JSON metadata and hashes; it did not rerun numerical validation.

The result does not verify physical packing, memory banks/ports, scale-header
service, actual native arithmetic, final-model quality, the universal
real-input transform classifications or the separate whole-block regrouping
criterion. Those contracts and costs require their own evidence. The useful
finding here is narrower: a specified future menu permits retaining less
information than full source recovery, and changing that menu can invalidate
the replacement even for simple scalar or vector operations.
