# Compact residue service: exact components and a vector-ALU rate gate

Two exact service changes reduce backing storage and modular work: keep nine
prepared residue values per kernel instead of 36 expanded values, and perform
the integer inverse transform before the final reduction. They preserve the
declared integer computation. The explicit unfused vector-ALU realization is
too expensive to sustain nominal full matrix issue with one 128-lane,
single-issue ALU. That is a scoped capacity result, not a measured NPU slowdown
or a lower bound against dedicated transform hardware.

## Compared representations and arithmetic

For each modulus, prepare a compact 3x3 kernel by multiplying the quantized
integer weights by the modular inverse of 576. Expand with the matching
integer-scaled F(4,3) transform. Its nine entries become the same 36 centered
residue weights used by the earlier exact implementation, without rounding
or clipping. Full-field backing storage falls by four, but delivery of those
expanded weights into the matrix core remains necessary.

Raw plane products from K256 centered-byte operands have absolute magnitude
at most 4,064,256. Their binary32 accumulation prefixes are exact integers
under the declared ordinary arithmetic. The inverse output's absolute-sum
bound is 1,467,196,416, so this separable INT32 implementation can postpone
36 reductions until the 16 final outputs. Integer linearity preserves all
output residues. These limits do not transfer to K512 or unspecified device
arithmetic automatically.

The inverse must use integer arithmetic. A recorded adverse raw-plane table
has exact output 2^26+1, whereas the tested binary32 inverse gives 2^26 and
changes its residue. Reducing the planes first keeps this floating inverse
within an exactly representable integer range. This is a declared interface
witness, not a neural failure-rate observation.

The prototype also checks a signed base-256 folding reducer for the four
declared near-256 moduli. Eight folds plus conditional normalization give the
correct result for signed INT32 inputs; interval propagation certifies the
entire input range, and explicit signed-edge/random cases retain every stage.
This is not a new general modular algorithm or a reproduced Arm circuit.
Logical folds are not clock cycles.

## Explicit graph and archived workload

| Transform | Scalar add/subtract | Scalar fixed shifts |
|---|---:|---:|
| Input 6x6, per source channel | 168 | 60 |
| Compact kernel 3x3 to 6x6, per channel pair | 72 | 72 |
| Inverse 6x6 to 4x4, per output channel/field | 100 | 30 |

Counters instrument the actual shared-sum graph. Modulo and format conversions
are separate. Fixed shifts can be wires or parts of fused instructions on
another implementation; these counts do not determine its area or latency.
Source sharing across output panels is optimistic, while the declared weight
graph fully expands each used field. This mixture is a particular reference
implementation, not a universal optimum or lower bound.

All 76 earlier SANA admission groups are reused through saved masks. No model,
checkpoint, activation capture or neural inference is loaded or generated.
The original population remains two exploratory captured inputs.

| Quantity, selected residue work | Recorded count |
|---|---:|
| Compact weight backing | 157,483,008 B |
| Expanded weight programming | 567,214,080 B |
| Inline weight add/shift operations | 2,519,728,128 |
| Inline weight modular reductions | 629,932,032 |
| Inverse add/shift operations | 102,186,240 |
| Reductions on 36 raw planes | 28,297,728 |
| Reductions on 16 inverse outputs | 12,576,768 |

The observed backing reduction is about 3.60 rather than four because the
compact graph prepares full fields while earlier activity masks omit some
expanded planes. Expanded programming remains unchanged. This distinction
matters for on-chip data movement and for a proposed photonic weight interface.

## Conditional rate gate

Using the full hybrid's 354,953 issued vectors as a nominal one-vector-per-cycle
budget, the selected residue part alone needs the following average capacities.
These are not hardware cycle measurements; setup, stalls and actual issue rate
are outside this comparison.

| Hypothetical repeated cohorts | 128-lane add/shift slots per issue | 128-lane modulo slots per issue |
|---|---:|---:|
| 1 | 58.48 | 14.51 |
| 4 | 16.89 | 4.11 |
| 16 | 6.49 | 1.51 |
| 44 | 4.29 | 0.96 |

Weights are expanded once in these hypothetical repetitions; non-weight work
repeats. Repetition is an amortization calculation, not additional independent
neural evidence. The rates omit F2 auxiliary work, interval selection, CRT,
packing, conversions and transfers and assume ideal overlap. Modulo has its
own unknown throughput. Therefore the declared one-ALU realization cannot
maintain nominal full matrix issue; this does not establish a slowdown against
a complete measured baseline. Larger or dedicated/fused units are different
implementations whose cost must be included.

Compact backing also does not by itself remove expanded argument-memory
writes or programming. Direct generation into the matrix core would change
that path, but must respect its plane-major demand. Producing all 36 values
with shared subexpressions per kernel and consuming a whole K/N plane are
different orders. Their transposition needs buffers, repeated reads or another
schedule; no free direct-streaming implementation is claimed here.

## Prior work and retained evidence

[Janedula et al.](https://patents.justia.com/patent/20190042923) already disclose
compact preparation and inline shift/add Winograd weights.
[Liu and Mattina](https://arxiv.org/abs/2007.12216v1) already provide residue
Winograd. Their [modulo-unit disclosure](https://patents.google.com/patent/US11507813B2/en)
already describes specialized hardware reduction. Counting all reductions as
generic division would be an unfair baseline; transferring its logical-stage
description into an arbitrary INT32 rate would also be unjustified.

Six new service tests and five existing range tests pass. The [complete
primitive evidence and independent audit](statistics/2026-12-09-residue-weight-service/README.md)
retain all output arrays, fold stages, 76 priced groups, the rate calculations
and resource records. The result parks this ordinary inline-ALU implementation;
it does not close compact/fused/dedicated residue hardware or establish a main
PhD novelty claim.
