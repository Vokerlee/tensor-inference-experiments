# Does an already scheduled FP32 partial justify narrow feedback?

The [LTX norm observer](../2026-12-20-ltx-skip-precursor-bound/README.md)
had access to an unsigned matrix-input norm. This replay tests
a stronger observation that is already an output of the
[direct Wan subframe schedule](../2026-12-20-wan-subframe-last-read/README.md).
The first or second portion of a final temporal tap can finish
before the next portion is admitted. Preserve the FP32 prefix
sum up to each tested point. The decision concerns the format
of the persistent feedback word that the same accumulation
reads on its next dispatch. There is no new matrix multiplication,
precision change to the original BF16 operands or early scan
of a missing input.

## Frozen cut and quality contract

Use the paid direct split-dispatch schedule at frame pitch
640, 12 KiB, 128 B/tick local reads, and 128 ticks between
portions. The continuous 48-tick producer at 16 KiB is the
control: it can proceed without the tested partial release.
Choose the boundary where the first or the second portion of
the final tap has just been written. The next fixed input is
its deadline. Test each boundary separately so that a row
never accumulates two additional rounding errors.
Use the archived 128-output direct convolution on the
canonical window samples and the actual matching weights.

The numerical replay reconstructs each portion as a real
contraction rounded to FP32, then combines portions in the
established order with FP32 additions. The wide numerical
replay checks against the existing direct reference. This
models the feedback precision and addition semantics at the
cut, without assuming the chip's inner reduction tree.
The contract is relative RMSNorm-output error at most 1/128
against the wide feedback replay. Compare FP32, BF16 and
block-scaled INT8 feedback. Both narrow records use one
256-byte transfer beat. A format chosen from the completed
result is a future-aware oracle.

Test five declared absolute caps on the unread BF16 suffix.
This is a hypothetical upstream guarantee. A range checked
only after the source arrives does not authorize a format
decision. Report observed coverage separately. Bounds account
for the remaining FP32 additions and the casts of their
portion sums. The row bound applies the reverse triangle
inequality to the norm of the saved prefix and the possible
suffix. The component bound removes from each absolute
prefix coordinate only what the suffix can cancel in that
coordinate, then takes the norm of the resulting vector.
The same upper bound on the change from rounding and storage
feeds both tests. No actual unread input values enter either
bound.

## Service assumptions

Keep the previous dispatch order, fixed intake events and
all other costs. Replacing the return and subsequent read
with one beat saves at most one tick each. Compare an ideal
control with zero conversion cost and a favorable paid
case with one tick each for encode and decode. Also compare
one paid encode tick with decode fused on the read. The model
assumes access to the already emitted FP32 word and direct
delivery of reconstructed values. It includes no extra
FP32 spill, separate reader or extra allocation. Price the
format decision within those optimistic conversion ticks.
For the capacity comparison subtract a free 256-byte half-slot
only across each saved interval. A stronger ideal control also
subtracts it during its save and reload. These are live-byte
comparisons. They rely on already reusable addresses, without
validating bank mapping or a new compact allocation.

## Results

The staggered schedule has four examples of each boundary in
each of 12 archived regions. The prefix is available 16–58
ticks before the next intake after the first portion and
14–58 ticks before it after the second. The continuous
control has neither eligible boundary.

| Declared cap | First boundary within cap | Second boundary within cap | Narrow admissions with coverage, either rule |
| ---: | ---: | ---: | ---: |
| 0.0625 | 0/48 | 0/48 | 0 |
| 0.25 | 0/48 | 0/48 | 0 |
| 1 | 15/48 | 15/48 | 0 |
| 4 | 44/48 | 44/48 | 0 |
| 16 | 48/48 | 48/48 | 0 |

Without requiring trace coverage, the component bound
certifies a narrow choice at cap 0.0625 for 11/48 first
boundaries and 26/48 second boundaries. At the second
boundary it also admits 7/48 at cap 0.25. These caps exclude
the corresponding observed suffixes. They cannot authorize
a narrow store for them. The oracle finds BF16 acceptable
in all 48 cases at each boundary, and INT8 in 31/48 first
and 14/48 second cases.

The first-boundary oracle finishes in the same 3,532 ticks
as raw even with free conversion. The next fixed intake
absorbs the saved return and reload work. At the second
boundary the oracle finishes in 3,531 ideal ticks in all 12
regions. The only remaining saving is one read beat after
the last fixed intake. If decode takes one extra tick, the
schedule returns to 3,532. The peak is 4,096 B for all of
these comparisons, even granting immediately reusable
half-slots. Thus the result supplies two distinct limits:
the certified decision needs a valid and sufficiently small
suffix cap, and this schedule has at most one tick to gain
even with a future-aware decision.

## Reproduction

Run `python3 scripts/wan_feedback_readout_bound.py --output /tmp/wan-feedback-readout-bound.json`
with the pinned NumPy dependency and archived captures.
The [two-boundary hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50575834912)
produced the [result](result.json) from
`snapshot/wan-feedback-readout-bound-20261220`. Its first-boundary
records match the prior [one-boundary replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50575725618).
