# Finite source spacing can change the worst optimal packet count

The prescribed counterfamily passed independent verification: restricting source
activations to representable binary numbers changes the worst optimal packet
count even with independent coordinates, the same symmetric odd codebook and
the same error tolerance. In its specified tolerance band, every finite source
has optimum2 while the universally safe plan costs3. The continuous relaxation
admits an additional source whose optimum is3.

Canonical source: `5e8f0b5370a00e06e6fff939697268ce3dbb5d53`.
[First frozen hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49079612339).
[Complete sources, queries, plans, witnesses, oracle and logs](statistics/2026-12-13-finite-source-composition/README.md).
The [continuous common-adverse-source campaign](2026-12-13-common-adverse-source.md)
remains separate evidence. Its positive result assumes connected real intervals;
this experiment removes that premise rather than contradicting it.

## Numerical contract

Source precision p denotes normalized binary significand precision; mathematical
exponents are unbounded. The tested p values are4,8,11 and24. This does not claim
every such mathematical format is a deployed device type. The concrete BF16
example separately checks actual source words and normal exponent range.

The ideal quantizer uses symmetric integer codes[-q,q], least covering binary
scale, nearest-even rounding and maximum absolute encoding error. Clipping and
scale exceptions are excluded. Capacity2 packets have unit price; exact monomer
fallback is allowed. The score is a packet count, not target energy.

## Family and predicted tolerance band

For odd q>=3, q<2^p, binary step s and r=bit_length(q), define the scale threshold
T=q*s/2, coarse-grid anchor H=(q+1)*s/2 and source spacing g=s*2^(r-p-1).
The source is(s/2,z,H), where z ranges over representable values in[T-g,T+g].
The independent source-format enumeration finds exactly three consecutive values:
T-g,T,T+g. Both other coordinates are fixed, so the uncertainty is an independent
product of finite sets. No correlation or asymmetric codebook is introduced.

For action A on the first pair and B on the last pair, literal quantization gives:

| Middle source | Error of A | Error of B |
|---|---:|---:|
| T-g | min(g,s/2-g) | s/2-g |
| T | 0 | s/2 |
| T+g | s/2 | s/2-g |

For tolerance in[s/2-g,s/2), A fails only at the upper state and B only at the
middle state. Each action can fail, yet no admitted source makes both fail.
Every finite state admits at least one pair, giving cost2; neither pair is
universally safe, giving a guaranteed plan of three monomers. The band width
is g and its ratio to the half-step is2^(r-p). The band narrows as source
precision increases for fixed q; this is not a uniform fixed-margin limit claim.

## Complete prescribed verification

| Scope | Checked coverage |
|---|---:|
| Precision/code-bound/step models | 33 |
| Complete admitted finite states | 99 |
| Exact numerical subset actions | 693 |
| Tolerance cases / evaluated finite flags | 132 / 2,772 |
| Paired real witnesses | 132 |
| Legal plan identities / retained plan rows | 12 / 9,504 |
| Continuous oracle records / scale rectangles / anchor branches | 231 / 297 / 990 |
| Corruptions rejected | 4 |

Each model uses all seven nonempty subsets and all three admitted states. Four
tolerances test below the predicted band, its lower boundary, its interior and
the upper boundary. The stronger outside-band controls passed: a common finite
adverse state exists below the band, and the half-step tolerance admits all
actions. The gap cases were not selected after observing results.

The independent auditor imports no producer, quantizer helper or earlier oracle.
It enumerates normalized source significands and derives nearest-even codes
independently. A separate finite-center/interval/strict-scale-anchor analysis
determines universally safe actions in the continuous relaxation. Every real
witness realizes that independent universal mask, giving the exact real worst
plan count for these cases. General statements for arbitrary parameters remain
mathematical arguments; the finite test does not execute their proofs.

## Concrete BF16 example

At p8/q127/s1, the source is(1/2,z,64) and admitted middle values are63.25,
63.5,63.75: BF16 words0x427d,0x427e,0x427f. Neighboring words0x427c and0x4280
bracket the complete interval. At tolerance3/8, error pairs are(1/4,1/4),
(0,1/2),(1/2,1/4), respectively. All finite sources need two packets.

The continuous source z=63.5625 is inside the same interval and makes both pairs
unsafe. It requires three packets but is not an admitted BF16 value. The same
codebook and tolerance therefore produce different worst costs under the two
source models. This is a conservative relaxation gap, not an unsound upper bound.
The finite and continuous models can also differ on some monomer safety flags;
the complete evidence retains all subsets rather than implying identical masks.

## Scientific boundary

Finite-source semantics and joint error verification already exist, including
[QEBVerif](https://doi.org/10.1007/978-3-031-37703-7_20). Scenario reduction and
dominance also have an established apparatus; see
[Goerigk and Khosravi](https://doi.org/10.1016/j.ejor.2023.03.019).
This experiment does not claim those principles are new. Its candidate content
is the arithmetic family and source-resolution law delimiting when a local
numerical abstraction preserves an adaptive planning resource conclusion.
Scientific priority and a general useful observer construction remain unresolved.

No full matrix product, trained-network quality test, native integer ISA or
physical-energy result is part of this campaign. RHS/result transfers, source
observation, encoding, ports and scheduling still require their own contracts.
