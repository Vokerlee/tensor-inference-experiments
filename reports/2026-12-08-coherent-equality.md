# Equal-code complex reconstruction and a stronger fixed signed control

A complete current-decoder experiment removes a complex product whenever the
original quantized real and imaginary source vectors are exactly equal.
Outputs and activation grids remain bit identical. However, a fixed difference
form of the same known three-product identity achieves the same array savings
without the additional equality detector, and has lower measured pixel error
on this input. The detector is retained as an exact control; this experiment
does not support choosing it as the preferred efficiency mechanism.

## Exact reconstruction on the existing grid

For one complex source row, let a and b denote its real and imaginary INT8
vectors over the complete current K group. Let u and v denote the real and
imaginary weight matrices for an output panel. The existing coherent encoding
uses a common scale for a/b and a common scale for u/v, with a+b and u+v also
representable in INT8. Three real products give

```
p0 = a @ u, p1 = b @ v, p2 = (a+b) @ (u+v)
real = p0-p1, imag = p2-p0-p1.
```

If a==b for every K position, imag=p0+p1. The third product is omitted while
retaining the original codes, scales and weight banks. Equality is exact;
nearby rows are not treated as equal. Already-zero third-form rows are excluded
from the new reconstruction flag, so ordinary zero skipping is not counted twice.
Every remaining real product retains its ordinary128-FP32 return.

The native implementation issues only unreconstructed live rows of the third
dot. Its output placeholder is not passed off as the original third result;
the receiving path explicitly reconstructs the imaginary component. With
symmetric INT8 operands and K<=256, integer prefixes and their recombinations
remain within the exact-integer FP32 range used by the numerical interface.
Source scaling, weight scaling, typed K stores and the literal inverse retain
their previous order. Independent INT64 dot tests and native multi-K/N-tail
checks cover all three state formats, replicated and zero inputs.

## Complete current decoder comparison

All paths use the same128px crop, central4x4 latent,24 ordinary3x3 layers and
fixed16-region cohorts. Native repetitions match the saved reference. Each
modified path receives its own propagated inputs. The first two cases match
in all final output words,24 layer input/output trajectories, canonical
activation code/scale fingerprints, metrics and tails. All591 source records
also match after removing reconstruction flags and restoring the original
issue counts for comparison; source and prepared-weight encodings stay intact.

| FP16 row-wise case | Real array/return vectors | Native weight-context requests | Native useful context bytes | Image PSNR |
|---|---:|---:|---:|---:|
| Original sum form | 656,880 | 42,144 | 1,081,016,320 | 49.516975dB |
| Sum form with exact equal-row reconstruction | 639,216 | 40,896 | 1,040,121,856 | 49.516975dB |
| Fixed difference form | 639,216 | 40,896 | 1,040,121,856 | 49.943808dB |

Reconstruction omits17,664 vectors,2.69% of this decoder scope. Fixed interface
capacity decreases by4,521,984 input bytes and9,043,968 return bytes. Useful
native context-request payload decreases40,894,464 bytes. These are different
edges and must not be added as an energy estimate. CPU context requests are
observed; no physical PE-programming/backing-cache replay is claimed here.
The earlier joint-budget92-region comparison is a separate experiment: this
case has not been admitted or scheduled under a revised joint hardware budget.

All omissions occur in the five resolution-increasing convolution calls.
Each drops19.35% of its array vectors. Ordinary convolution calls show no
additional omission. This localization matters: a useful local pattern is not
a large whole-decoder optimization, still less a whole-generator energy result.

The detector additionally performs18,227,520 scalar code comparisons and
18,125,590 Boolean reduction operations, identifies10,464 source rows and
stores one host Boolean per candidate complex-orbit/region/K-group position.
Its comparison temporary and retained flags have explicit peak counters.
A physical implementation could reduce lane predicates during quantization;
that requires a specified datapath and ports, rather than crediting these
operations as free. A synthetic reconstruction descriptor still needs to
consume/release the two preceding prefixes. State reads/writes, conversions,
source coding, current range observations and inverse operations are unchanged.
The imaginary recombination uses2,260,992 fewer scalar additions.

## Fixed signed control and interpretation

The known difference form instead uses

```
p2minus = (a-b) @ (u-v)
real = p0-p1, imag = p0+p1-p2minus.
```

Source and prepared-weight ranges are computed for their selected signed
combination. Only one fixed family is prepared and used. This is not a live
sign selector, per-network activation calibration or storage of both families.
It changes quantization steps and codes, so its outputs need not match the
sum form. When a==b, its third source vector is zero, letting the existing
zero gate expose the same relation without a new equality detector.

In this current run, the fixed difference control matches the reconstructed
path's vector counts and native weight requests, without its additional code
comparisons/flags. Its pixel error is lower. Thus the exact detector does not
provide an incremental efficiency argument against this stronger control on
the measured input. Exact preservation of an already chosen grid is a distinct
use case; no universal quality dominance is inferred from one crop.

The general three-product complex construction is established in
[Meng and Brothers](https://arxiv.org/html/1901.01965v1).
Hardware reuse of nonzero repetition also predates this experiment:
[UCNN](https://arxiv.org/html/1804.06508v1) uses prepared weight grouping,
[RCA](https://doi.org/10.1109/TC.2021.3063269) describes live repetition detection,
and [SIRENA](https://doi.org/10.1016/j.sysarc.2025.103529) exposes nibble repetition.
RCA was screened through its institutional abstract; SIRENA through publisher
abstract/snippets, not full circuit verification. Neither generic equality
reuse nor its hardware implementation can be claimed new. The present result
is a reproducible control and a comparison boundary, not established PhD novelty.

## Evidence and reproduction

[Complete statistics and hashes](statistics/2026-12-08-coherent-equality/README.md)
preserve both execution campaigns, full headers, the independent comparison
and bounded host resources. Source snapshot:
`snapshot/coherent-equality-source-2026-12-08`. Decoder labels are
`coherent46-rowwise-fp16`, `coherent46-equal-fp16` and
`coherent46-minus-fp16`. `audit_coherent_equality.py` compares current, minus
and historical reports. Header checks establish complete dispatch/support/cost
coverage; they do not prove equality of hidden code arrays. Native primitive
checks and the executed source establish that predicate's numerical contract.

The scoped regression passes1,478 tests with two existing dependency warnings.
All recorded source hashes match their historical Git blobs. Jobs enforce3GiB
hard memory,2.5GiB soft memory, no swap, two CPUs and a live4GiB Windows-host
free-space guard. Complete forwards encounter soft-threshold pressure; hard
limit and OOM counters remain zero. No new model, capture or output tensor
archive is created. Host runtime is not modeled chip runtime.
