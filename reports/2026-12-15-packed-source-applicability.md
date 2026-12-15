# Source preparation changes the validity of a packed rounding model

On the fixed SANA/LTX samples, power-of-two scaling gives exact16-bit rounding
probabilities for every normalized value. The default packed pairing already
satisfies independence for all raw SANA and LTX attention quads. A local
permutation repairs ten SANA F2 quads and134 LTX FFN quads;113 LTX FFN quads
remain unmatched. This confines the opportunity rather than establishing a
broad speedup from routing every value.

The containing non-power-of-two scale produces many probabilities that the
finite16-bit converter cannot represent exactly. Pairing alone generally does
not restore conditional centering. This is a distinction between numerical
contracts, not evidence that the resulting inference quality is poor.

## Fixed sources and explicit computation

The selection was frozen before code: first four of16 patches of SANA decoder
operator001 (`up_blocks.4.0.conv`,1024 channels), and all four preselected rows
from the first LTX self-attention-output and FFN-last projection captures.
The SANA raw source is also transformed by a declared FP32RNE two-axis F2
butterfly, y before x, at the four frozen subtiles. No model or new capture was
loaded. The transformed word model is not presumed identical to every previous
Torch/device implementation.

GroupK256, E4M3FN; controls use the smallest covering power-of-two scale or the
least finite FP32 scale covering amax/448. Normalization is explicit FP32RNE.
For each normalized word the declared scalar law truncates its exact
away-round probability to a16-bit count. A pair uses one uniform16-bit word
and its reversal. This is a mathematical/source-informed law, not a validation
of NVIDIA hardware or the complete Quack converter. Seed schedule and actual
native mapping remain implementation premises.

An exact-probability flag means centering relative to the **computed normalized
FP32 word**. It does not remove normalization error relative to the original
source, decoder/accumulator error or downstream nonlinear effects.

## Complete measured applicability

Counts below are copied from the full hosted report. Quad independence refers
to the finite centered decisions; exact probability is a separate condition.

| Cohort / scale | Values | Exact probabilities | Default independent quads | Additional repairable quads | Unmatched quads |
|---|---:|---:|---:|---:|---:|
| sana_raw/pot | 147456 | 147456 | 36864 | 0 | 0 |
| sana_raw/linear | 147456 | 22747 | 3344 | 123 | 33397 |
| sana_f2/pot | 262144 | 262144 | 65526 | 10 | 0 |
| sana_f2/linear | 262144 | 125377 | 28836 | 56 | 36644 |
| ltx_attention/pot | 16384 | 16384 | 4096 | 0 | 0 |
| ltx_attention/linear | 16384 | 1214 | 7 | 3 | 4086 |
| ltx_ffn/pot | 65536 | 65536 | 16137 | 134 | 113 |
| ltx_ffn/linear | 65536 | 7538 | 479 | 101 | 15804 |

The power-of-two SANA F2 widths extend beyond those of the raw BF16 input;
the LTX FFN sample also contains more low-range values. A source dtype alone
therefore does not characterize the paired law. All recorded invalid-group
counts are zero. The full width, zero/subnormal and matching-mask distributions
remain in the capsule rather than being reduced to this table.

For the non-power scale, exact-probability quads after choosing a matching are
3149 for SANA raw,28742 for SANA F2,0 for LTX attention and322 for LTX FFN.
The corresponding defaults are3149,28742,0 and319. Thus many nominal pairing
repairs still contain finite-probability bias. That bias is retained per group
and recoverable for every ordered normalized word; it is not flushed away.

## Verification and limits

First frozen source `c571a87deeadeff5553353e90bc32adcfa4df076`,
[run49628064629](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49628064629),
job152841252581,attempt1: success. The independent auditor imports no candidate
modules and reconstructs every source group, scale, normalized word, probability,
flag, bias and matching. It checks3840 groups,983040 coordinates and245760 quads.
All eight frozen scientific corruptions are rejected against independently
regenerated fields, not just producer hashes. The finite-law controls cover5718
complete reduced-width probability pairs, selected16-bit domains and restricted
FP32/F16-mask traces. General HAND proofs remain separate from these checks.

Verification used ordinary hosted CPU/std lib under the frozen limits. Producer,
auditor and controls took4.09,22.31 and21.27 seconds; peak RSS32588,37872 and59452KiB.
These are verifier resources, not modeled hardware timing or energy.

The [complete evidence](statistics/2026-12-15-packed-source-applicability/index.json)
contains all ordered fields, exact source identities, full CLIlog and protocol.
The source tag is retained. No numerical experiment was executed locally.

This gate measures source-law applicability, not receiving-product error,
end-to-end quality, native device conformance, energy or established novelty.
Digital-net, association and matching arguments are existing apparatus.
Any practical controller must price prefix detection, source retention, seed
supply, routing/restoration, metadata and fallback against the standard path.
A repair may improve or worsen receiving error depending on weight geometry;
restoring a statistical premise is a different objective.
