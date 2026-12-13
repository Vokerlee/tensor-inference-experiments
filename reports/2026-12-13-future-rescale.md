# Exact retained state for future rescaling

The declared final positive E4M3 quantizer requires 240 or 256 distinct retained
states for future attenuation by powers of two, for sources bounded by one or
two respectively. A word-based byte encoder and BF16 representative decoder
attain these counts. Repeated state updates preserve the final code in the
complete finite gate. Arbitrary represented FP32 attenuation instead requires
2,305 or 2,433 states for BF16 sources; an implemented packed twelve-bit carrier
attains those counts. The general derivations and priority assessment are
separate from this finite numerical evidence.

## Exact numerical task

The fixed final book contains positive E4M3 raw codes 0 through 120 divided by
256, including zero and clipping above one. Nearest ties select the even raw
code. The zero boundary is beta = 2^-18. The exported answer is the final code
of Q(RN32(a*w)), with ordinary round-to-nearest-even FP32 multiplication and
gradual underflow. Sources are nonnegative finite BF16 or FP32 at most H,
where H is the shared bound one or two. Signed zeros are identified.

For the dyadic task a = 2^-r, for every nonnegative integer r. At H=1 every
r >= 18 gives zero; at H=2 every r >= 19 does. The gate uses the same fixed
r=0,...,19 menu for both bounds. The carrier stores the ordinal of the source's
common rounding cell across all requests. A midpoint representative in each
cell fits exactly in BF16. The retained byte is a state identifier, not an
ordinary E4M3 operand or lossless reconstruction of the original source.

The encoder uses exponent, significand and exact-boundary ownership bits.
A representative is reconstructed by bit operations; the retained evidence
also contains its equivalent 512-byte table. An explicit 5,120-byte transition
table covers 256 states and 20 exponents. Transition r followed by s equals
transition min(r+s,19). The final quantizer, not the original value or raw
normalizer mass, is the observable being preserved.

## Frozen complete verification

Source `9bc4f888a0eae1000c0ce755399d6b09ffd56127`, tag
`research/future-rescale-carrier-source-20261213`;
[first successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49130348871),
job151131728378. No source, row, domain or budget was retuned after execution.

| Independently checked item | Count |
| --- | ---: |
| Every nonnegative BF16 source word through 2 | 16,385 |
| FP32 predecessor/exact/successor boundary sources, plus endpoints | 767 |
| Native source product and final-code queries | 343,040 |
| Representative product and final-code queries | 5,120 |
| Round-to-odd comparator product and final-code queries | 10,260 |
| Repeated-state transition compositions | 102,400 |
| Adjacent BF16 native distinguishing-factor witnesses | 2,432 |
| Unit contracts / corruption categories rejected | 8 / 6 |

Every source query retains its reference FP32 product word and final code.
Candidate products and outputs are recovered losslessly from the source-to-state
binding and complete representative table. All encoded source updates were
checked against the actual rescaled source, not just against each other.
Independent critical points are reconstructed from every quantizer midpoint's
dyadic preimages, including consistent ownership of coincident boundaries.
All 240/256 representative future signatures are distinct.

The sufficiently fine round-to-odd comparator also succeeds. Its ordinary
intermediate format has 481/513 represented values on the respective domains;
these are counts for this comparator, not minimum storage lower bounds for all
round-to-odd encodings. Ordinary E4M3 storage fails: BF16 source words 13953 and
14081 have the same initial final code 1, but after one halving yield codes 0
and 1. Both the actual collision and full signatures are preserved.

## Arbitrary-factor boundary and attaining twelve-bit encoding

For BF16 inputs, all words at or below 0x3680 map to code zero for every
represented FP32 a in [0,1]. Each larger BF16 word is a distinct future class.
The implemented carrier is zero in the first case, otherwise word-0x3680.
Nonzero codes reconstruct the exact source. The full actual twelve-bit packed
payload, its decoded words and zero tail padding were independently checked.

For every adjacent pair above the zero class, the evidence retains a correctly
rounded FP32 factor, both native products and differing final quantizer codes.
The factors use RN32(2*beta/(x+y)); the first pair uses one. The native separation
argument uses BF16 spacing versus FP32 rounding. This is not enumeration of all
FP32 factors and is not a tight arbitrary-factor result for FP32 sources.

The byte state fails under this larger request family. BF16 words 13953 and
13954 share byte code 1, while the retained FP32 factor word 1065158885 gives
final codes 0 and 1. Thus the legal future-factor family changes the sufficient
retained state even with the same sources and final quantizer.

## Physical ledger and exclusions

| K128 payload or shared object | Bytes |
| --- | ---: |
| Original BF16 input payload | 256 |
| Retained byte payload | 128 |
| Packed twelve-bit payload | 192 |
| Decoded BF16 matrix input | 256 |
| Equivalent shared representative table | 512 |
| Explicit transition table | 5,120 |
| 128 FP32 result scalars | 512 |

Source acquisition, encoding, packing, decoding, shared preparation, table
reads and group exponent/quantizer metadata require payment. The table variant
needs enough reuse to amortize shared state; the bit decoder is an alternative,
not proof of cheaper device execution. Neither carrier narrows the existing
256-byte LHS or 512-byte result interface. The retained byte is not a native
FP8 multiplication operand, and INT MAC or photonic integer compatibility is
not assumed. No target cycles, energy, end-to-end speed or network quality was
measured. Verification CPU time is not device or simulator time.

This task preserves newly queried quantized scalars. It does not repair an
already accumulated online PV numerator, preserve the unquantized normalizer
mass, or establish that a source-dependent attention controller can use the
same request menu. Late range headroom and the explicit clipping contract
matter. H=2 is not a conformance claim for an existing attention accelerator.

Softermax already uses integer-max dyadic renormalization and wider internal
unnormalized state; BAPS already adapts precision at runtime and uses dyadic
rescaling. These motivate the request family, but their complete algorithms
and formats differ. Round-to-odd, multi-resolution quantization and complete
abstractions are existing comparators. No new generic framework, algorithmic
priority or drop-in replacement is claimed by this report.

## Reproduction and evidence

[Evidence and bounded reproduction](statistics/2026-12-13-future-rescale/README.md).
The lossless seven-member capsule includes every declared source, full product
and final-code arrays, complete representative and transition tables, all
arbitrary-factor witnesses, report and independent audit. Eleven source/helper
hashes and the complete hosted log are retained. The independent audit imports
neither candidate nor producer; it reuses bound rational IEEE primitives and
an independent earlier book definition. All-FP32 source enumeration, hardware
backend conformance and formal machine-checked general proofs are excluded.
