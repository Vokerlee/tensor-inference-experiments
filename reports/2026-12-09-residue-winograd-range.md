# Live residue-range admission: fewer issued vectors, expensive prepared banks

A current-input interval selector can combine exact residue F(4,3) convolution
with an unchanged-code digit-F2/direct path. On the retained SANA captures,
the hybrid reduces issued vector counts by 4.52% against a strengthened F2
control. Its additional weight-bank payload is substantial. These are numerical
and dataflow observations, not evidence of lower device energy or a new general
residue algorithm.

## Numerical contract and deployed information

The inputs are the existing two SANA decoder captures: 48 convolution operators,
76 channel groups, 16 captured 6x6 regions per group and all original N128
output panels. Regional A8 and per-output W8 codes use the original containing
power-of-two quantizer. Their identities match the earlier frozen experiment;
no model, checkpoint or activation was downloaded or generated.

The selector combines live source extrema with prepared sums of positive and
negative weights. It obtains a valid output interval using scalar/vector
arithmetic, then chooses a sufficient prefix of the coprime moduli 253, 251,
247 and 241. The reconstruction interval need not be centered around zero.
Its width must be strictly smaller than the selected modulus product. Merely
observing small residues cannot establish that an output has not wrapped.

No receiving convolution is computed to select the prefix. The offline
correctness oracle evaluates one output column and two regions per channel
group. All 2,432 integer witness values reconstruct exactly. The common F(4,3)
transform is also checked through its 72 integer one-dimensional bilinear
coefficients; separability gives the two-dimensional identity. The result is
exact relative to the selected integer operands. It does not remove their
quantization error against original BF16 operands or prove full-network quality.

Counts assume a prospective INT8 K256/N128 mode, 256 argument bytes per issued
vector and 128 FP32 outputs. This is not a native FP8 encoding: centered residues
are arbitrary small integers. Modular reductions, transforms and CRT are paid
algorithm operations. BF16 K128 execution would need separate mapping/counts.
Different source/weight scale groups are reconstructed separately; their
floating-point retirement is not certified by the integer identity.

## Actual comparison

The initial F2 control uses the established endpoint factorization, exact
low/high digit products, all source offset modes and packed direct fallback.
The strengthened control also permits prepared weight offsets. It freely takes
the smallest core count across those modes; additional correction and mode-bank
costs are not included. It is an optimistic strong core comparator, not a fully
priced implementation. All original comparisons remain in the archive.

| Policy | Issued vectors, both captures |
|---|---:|
| Packed direct | 569,556 |
| Initial digit-F2/direct | 373,236 |
| Strengthened digit-F2/direct | 371,748 |
| Residue F4, static universal source range | 436,160 |
| Residue F4, live symmetric range | 406,667 |
| Residue F4, live noncentered interval | 402,805 |
| Hybrid of strengthened F2 and live-interval F4 | 354,953 |

The hybrid saves 16,795 vectors relative to the strengthened control. Capture
0 changes 185,189 to 176,896; capture 1 changes 186,559 to 178,057. These two
old exploratory inputs do not estimate general workload frequency or confidence.

There are 4,320 region/panel decisions. Universal range bounds request four
residues on 1,248; live symmetric bounds reduce that to 173 and noncentered
intervals to 26. The remaining decisions request three residues. No decision
requests one or two. The hybrid selects residue F4 on 2,047 region/panel pairs.
Thus adaptivity changes actual admitted work; it is not merely a renamed static
three-residue implementation. F4 alone remains worse than F2 in aggregate.

## The paid obstacle

For selected residue modes, distinct active prepared banks total 567,214,080 B
when each captured group is cold. Avoided fixed argument/return payload is
12,898,560 B. The first figure is about 44 times the second, but it is not a
net traffic delta or an energy ratio. Displaced F2 banks, memory levels, actual
reuse, loading order and activity-dependent access costs remain unpriced.
The figures are sums over separate groups and captures, not simultaneous memory
residency or measured transfers.

One full K256/N128 residue F4 bank has 36 planes, or 1.125 MiB. Three such banks
need 3.375 MiB before source storage, exceeding the shared 2 MiB argument memory
if kept together. Sequential residue waves are possible and need explicit
source/CRT lifetimes and traffic. The 64 MiB general memory and 2 MiB result
memory also constrain a schedule. M can stream and must not be arbitrarily
capped at 128; larger reuse cohorts may amortize weights. Conversely, extending
the measured count benefit beyond the captured 16-region cohorts is untested.

A separate capacity-only example retains one residue weight bank and streams
80-region chunks across a 704-region cohort for one K256/N128 group. Its
declared buffers fit: 2,001,920 B of argument payload, 819,200 B of result payload
and 23,697,600 B of general-memory payload. It retains up to three completed
residue fields for the four-domain case. This checks only the listed buffer
sums, not a complete scheduler, port feasibility, transform throughput or
an amortized energy benefit. It prevents rejecting large-M reuse solely from
the size of an unnecessarily materialized full intermediate tensor.

Range comparisons, weight-bound delivery, modular conversion, constant
multiplications, inverse transforms, exact reconstruction, mode switches and
fallback banks are still required. A useful next implementation must reduce
or amortize these costs rather than report vector savings as energy savings.

## Prior work and compatibility

[Liu and Mattina](https://arxiv.org/abs/2007.12216v1) already implement exact
residue Winograd and require moduli coprime to transform denominators.
[Sakellariou et al.](https://arxiv.org/abs/2607.04475v1) already implement
ISA-controlled residue subsets with prepared layer-wise precision assignments.
[Ren](https://arxiv.org/abs/2610.05059v1) already keeps tensor-product chains in
residue form using prepared rescaling/base-extension plans. These mechanisms
are concrete comparators; their broad framing neither closes every current-input
case nor establishes this selector as novel.

An accompanying compatibility check examines a different interface: retaining
only a common-scaled output in the example base 5/7/9/31/32. The nominal period
312,480 then provides only 1,085 distinct scaled-output observations when the
common scale is 576. That is a restriction on composing those interfaces, not
a criticism of the cited architecture or a lower bound against all residue
representations. Extra quotient/carry information and different bases are
different paid algorithms.

Five focused tests pass. The first transform test exposed a mixed sign
convention in the provisional implementation; the corrected coefficients agree
with the cited F(4,3) basis. The failed run is retained. The [complete evidence
and recorded-decision audit](statistics/2026-12-09-residue-winograd-range/README.md)
preserve both 76-group versions, all panels, witnesses and unfavorable costs.
