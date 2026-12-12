# The required observation changes reference-certification coverage

A complete replay of twelve preserved ConvNeXt-V2 and DINOv3 operators,
each with four-chain and Tensor Core candidates, certifies the BF16 absolute
maximum of 26,581 / 27,268 row/panels. Certifying every element numerically
succeeds for 377 panels under the same stored error bounds. This distinguishes
an observation-only reference contract from a full-output contract. It does
not establish that obtaining those error bounds is inexpensive.

[Complete evidence](statistics/2026-12-12-observation-contract/README.md),
[successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/48999972947).
Source `cb6e64837a1dc5bbefea49a93f819a09ac4dba6e`, eleven tests.
No models, weights, neural forward passes or candidate products were generated.

## Reference, observation and guarantees

The reference is the archived ordered FP32 primitive/merge arithmetic,
optional FP32 bias addition and final BF16 nearest-even conversion. The
old four-chain candidate has a source-defined rounding graph. The old Tensor
Core bound remains conditional on its stated arithmetic model. Agreement on
this corpus does not turn that assumption into a universal device guarantee.

For candidate elements c_i, stored nonnegative bounds e_i and reference
pre-conversion elements r_i, the premise is |r_i-c_i| <= e_i. The absolute
maximum of r is enclosed by

    L = max(0, max_i (|c_i| - e_i)),
    U = max_i (|c_i| + e_i).

BF16 nearest-even conversion is monotone on nonnegative numbers and commutes
with absolute maximum. If the rounded finite endpoints agree, that word is
the reference BF16 absolute maximum. One alternative uses

    L_uniform = max(0, max_i |c_i| - max_i e_i),
    U_uniform = max_i |c_i| + max_i e_i.

These are classical interval/norm consequences, not a new verification theorem.
Each panel is one actual row and at most 128 consecutive output columns.
N96 and the final N1000 tail are retained; M is not forced to128. The new
full-element box predicate uses numeric BF16 equality, identifying signed
zeros. The archived stricter acceptance predicate had a bitwise full-output
contract. The independent audit also checks the repaired output bitwise,
including zero signs. All per-element bounds are checked exactly.

The producer widens binary64 endpoints before rounding outward to FP32.
An independent integer-dyadic auditor computes exact enclosures in units
of 2^-149, checks every claim and quantifies any conservative arithmetic loss.
It imports no producer rounding or enclosure routine.

## Complete results

Each backend has 13,634 row/panels and 1,720,552 elements. The two backends
share twelve operators, so their counts are paired, not independent samples.

| Contract or observation | Four-chain | Tensor Core, conditional | Total |
|---|---:|---:|---:|
| Every element: archived strict acceptance | 303 | 73 | 376 |
| Every element: new outward numeric box | 304 | 73 | 377 |
| Every element: exact integer box oracle | 305 | 73 | 378 |
| BF16 absmax: per-element bounds | 13,422 | 13,159 | 26,581 |
| BF16 absmax: one maximum stored radius | 13,340 | 12,968 | 26,308 |
| Absmax certified while numeric box is not | 13,118 | 13,086 | 26,204 |
| Actual candidate/reference absmax mismatch | 0 | 1 | 1 |
| False absmax certificate | 0 | 0 | 0 |

The exact integer oracle gives the same absmax certificate counts as the
outward producer. One full-element box certificate is lost through conservative
endpoint arithmetic. That loss is separate from changing the observation.
The single actual absmax mismatch occurs in DINOv3 operator02 with the Tensor
Core candidate and remains uncertified. All 3,441,104 stored bound inequalities
hold in exact arithmetic. No repaired BF16 output differs from its reference.

All 24 cases, all endpoints, both certificate flags and actual maximum words
are retained. No unfavorable operator was omitted. The prespecified controls
cover ties, subnormals, negative inputs, zero signs, interval widening,
nonmaximal uncertain elements, uniform-radius loss, real tails, invalid domains
and corrupted endpoints/flags/reference/repaired outputs.

## What the result supports, and what remains missing

The old [selective exact-output result](2026-11-24-selective-reference.md)
remains negative: both selective variants were slower than full reference
across every tested operator and whole-model case. This replay does not rerun
or overturn those timings. It changes what must be certified, while reusing
bounds whose computation was already expensive.

In particular max_i e_i is obtained from the old per-output bounds. It is not
a demonstrated cheaper source-only observer. The input capsules do not contain
operands or the source/weight norm metadata needed to price or reconstruct
such an alternative. Certificate coverage alone is not hardware performance.

Knowing an operator's absmax does not supply its complete output tensor.
If later neural layers consume different candidate and reference activations,
matching this one statistic does not establish common future producers or
equal closed-loop decisions. Nor does this experiment construct a native
FP32-absmax interval for an arbitrary controller: the exact certified target
here is specifically the BF16 maximum after the declared conversion.

A useful subsequent question is whether a directly obtainable, paid source
summary can supply a sufficiently narrow enclosure at lower total cost than
the reference work it avoids. Static preparation, live reductions, rounding,
metadata service, buffering and downstream data dependencies must all be
counted. No new neural campaign is justified merely by these coverage counts.
