# Reversible early return for a guarded Winograd inverse

This compares two adaptive ways to return the eight horizontal
Winograd intermediates of an N128 tile. Both use the same trained
INT8 LTX matrix products, horizontal-first binary32 inverse and
post-convolution RMSNorm. The dataset is the first captured
region of each of the 20 conv1 calls from the
[return-cut study](../2026-12-18-ltx-return-cut), totaling 600
tile/panel cases. Implicit im2col with FP32 returns and fixed
Winograd INT12 returns remain in the service menu.

The late policy waits for every intermediate before sending
either eight BF16 or eight exact FP32 vectors. The staged
policy sends rounded BF16 prefixes as the pairs become ready
and holds the exact refinement at the producer. The receiver
stores the prefixes until the decision tag. A refinement can
restore the original FP32 values without reissuing a matrix
operation or recovering the old inputs. The compared guarantee
is the *additional* error due to the return representation,
relative to the corresponding uncoded Winograd path.

## Reversible rounding and finite eligibility

For a finite FP32 word with high half h and low half l,
the BF16 RNE prefix is h plus the rounding carry. The low
half determines that carry except when l is exactly halfway.
In that case a tie bit distinguishes the two possible high
halves. The packet packs the exact low halves using their
common trailing-zero shift and width, followed by carry bits
for the ties. Its refinement occupies at most 274 B per
N128 vector, including a two-byte description. The format is
restricted to FP32 values whose BF16 prefix is finite.

The sender keeps four outward norm words per intermediate.
The signed inverse supports give a lower output-norm bound
and an upper carrier-error bound, with independent allowance
for finite adds. A reference norm proof is required for each
spatial position. The raw fallback stays exact. The two
horizontal columns have independent supports, so a selective
policy can find the smallest legal suffix mask by solving two
four-vector choices. Refined values contribute zero carrier
error. The bound is valid for arbitrary admitted mixes of
rounded and exactly recovered values.

At 1/128 incremental tolerance, the whole-panel guard chooses
BF16 for 588 of 600 tile/panel cases. At 1/256 it chooses it for
480. In the 120 cases needing refinement at 1/256, selecting
only the necessary vectors sends 176 suffix vectors rather
than 960. The total including prefixes and two-byte decision
tags falls from 1,477,685 to 1,275,408 B. The median full
refinement message is 258 B. Low words barely compress on
these captures. The staging benefit comes from moving prefix
state before policy commitment.

All selected outputs meet the incremental RMSNorm error
budget in the reference checks. Relative to the full binary64
spatial convolution and RMSNorm reference, the whole-panel
and selective policies both meet their same numerical targets
on 14 of 20 regions at 1/128 and seven at 1/256. The remaining
error includes that of the underlying INT8 Winograd calculation.
Underflow, output residual links and full-network accuracy are
distinct contracts.

## The reuse batch survives online admission

The modeled source record is 4,096 B per in-flight tile/panel.
It covers three local FP32 working vectors, eight worst-case
refinements and their summaries within that limit. The
receiver's 4,096 B record covers its early BF16 bases and the
successively decoded row pairs and live vertical inverse
state. It releases each pair as it is expanded and consumed.
The shared encoding/decoding latches are provided separately
and charged against the same per-side storage cap. The
receiver's full-region RMS staging remains explicit and
separately budgeted, as in the parent replay.

At LTX call 1, 36 KiB per side, 128 B/tick, unit clock per
matrix issue, and one summary tick per carrier, the following
are the modeled completions after RMSNorm. Both adaptive
paths here use the same 1/128 whole-panel decision.

| Half-inverse policy | Weight batch | Return B | Prepared RHS B | Completion ticks |
| --- | ---: | ---: | ---: | ---: |
| Fixed INT12 control | 8 | 99,328 | 51,118,080 | 29,198 |
| Late BF16 or FP32 decision | 4 | 131,072 | 102,236,160 | 42,608 |
| Staged BF16 prefix and exact fallback | 8 | 131,200 | 51,118,080 | 30,532 |
| Staged with selective exact refinement | 8 | 131,200 | 51,118,080 | 30,540 |

The call has no refinements at this tolerance. The improvement
over the late decision comes from restoring the eight-tile
weight-reuse batch. At 64 KiB the late path already keeps that
batch, and the difference shrinks to 82 ticks at the same
observer rate. With three summary ticks the staged path is
slower than the late path at that capacity. The staged policy
does not beat the fixed INT12 control in the call 1 profile.
That control has a different precision commitment and lacks
this incremental guard and exact recovery contract.

In the 36 KiB, 128 B/tick, one-summary-tick profile at 1/256,
selective refinement averages 10,508.55 modeled ticks over the
20 calls, compared with 10,643.20 for staged whole-panel
refinement and 14,152.45 for waiting with complete FP32 vectors.
All transfer and observation times are modeled costs.
This result establishes a storage and scheduling mechanism
under the declared rates. It does not measure circuit timing
or energy.

## Verification

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50211630046)
checks 458,778 codec and service controls, including every
16-bit suffix for seven representative high BF16 words.
The rounded prefixes are compared with the established BF16
rounding routine. It validates 1,200 native refinement masks
against exhaustive enumeration of all 256 masks, and replays
480 service configurations. All four successful runs agree
on their overlapping native guard decisions. The
[archive](index.json) binds 92 source and input objects
and all four hosted logs.
