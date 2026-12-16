# Coalescing exact convolution packets into matrix issues

The [previous packet analysis](../2026-12-16-conv-lattice-promotion)
checked native lattice membership before issue packing. This study
uses contiguous source channel slices from the same SANA and LTX
spatial captures. Each captured im2col path has four tap-major dot
products; Winograd has sixteen coordinate dot products. They cover
the same spatial tile and channel slice. Packet sizes are 8, 16 and
32 lanes. Direct input uses signed B bits and Winograd uses B+2
bits before any rounding. The chosen exponent for each issue has
to represent every narrow activation exactly.

## Packing and charged boundaries

For packets assigned to native service, the optimal one-exponent
cover takes the earliest right endpoint of an admissible interval
and fills the issue from packets containing that exponent in
right-endpoint order. This can regroup only within a dot product
and requires matching RHS gathers. The ordered control keeps
packet positions and uses contiguous compatible segments. A
relaxed segmented architecture may use independent exponents
inside one issue, paying one per-packet scale and requiring the
partial sums to be scaled before merging.

The optional ordered policy may send representable packets on the
wide path, via an exact prefix dynamic program. The optional
regrouped control can promote complete groups from its fixed
optimal native cover into wide issues. This is optimized within
that fixed cover. It leaves out joint re-optimization of
membership and regrouping. Raw wide service is always a feasible
control in the logical comparison.

The conditional geometries use K256 for 8-bit or narrower integer
operands and K128 for 9–16-bit operands, with 256 LHS bytes per
issue. Wide exact service is an optimistic logical K128 reference.
Per-issue retirement is 512 bytes, and exact internal merging
can instead use one retirement per complete dot. Integer formats,
a gatherable RHS and scale-aware accumulation require explicit
device support. The independent replay uses exact dyadic partials
and matching signed test weights. It checks placement and
recombination before a common exact vector operation.

## Results

| Policy | im2col cases with fewer issues than wide | Winograd cases with fewer issues than wide |
| --- | ---: | ---: |
| Mandatory native, original order | 102 / 408 | 0 / 408 |
| Mandatory native, regrouped common exponent | 114 / 408 | 0 / 408 |
| Mandatory native, independent exponent per packet | 114 / 408 | 0 / 408 |
| Optional wide, original order | 102 / 408 | 0 / 408 |
| Optional wide, fixed regrouped cover | 114 / 408 | 0 / 408 |

The optional policies never exceed the wide issue count in this
grid. Mandatory routing can consume an extra issue when a few
native packets no longer share space with a wide tail. Changing the
late promotion policy removes that penalty. Winograd gains no issue
reduction from the tested exact packets even with the segmented
exponent relaxation. When B exceeds six, B+2 moves Winograd to the
same modeled K128 capacity as wide service. At B6 the measured packet
grouping still fails to reduce the issue count in these cases.
This is a finite exact-lattice result for this issue model.

In the LTX-128 call 9, C256, im2col B6 example with 8-lane packets,
the ordered policy reduces 72 issues to 61. This moves the logical
LHS volume from 18,432 bytes to 15,616 bytes, with 22 more header
bytes. Regrouping gives the same issue count in this example with
1,728 extra RHS index bytes. External per-issue result bytes move
from 36,864 to 31,232. If K merges are local, the four complete
returns cost 2,048 bytes for both plans. Across the 408 direct
cases, ordered optional routing reduces LHS plus header/index
bytes in 102 cases and fixed-cover optional regrouping in 110.
RHS reprogramming and gather service are still outside this count.

The [hosted verifier](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49720581423)
audited 816 slice/path/format/packet cases, checked 3,692 small
covers against exhaustive search, and rejected three modified
records. It reconstructs the operand values, finds an independent
cover bound, and verifies exact packet dot recombination.
The [indexed archive](index.json) contains the plans and audit.
The experiment gives padded issue traffic for a conditional
operational model. It does not measure chip cycles, energy,
real accumulation rounding, or neural-network accuracy.
