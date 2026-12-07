# Live correction state: exact execution, limited aggregate benefit

The [complete evidence](statistics/2026-12-07-live-high-state/README.md)
preserves four screens, resource profiles and 144 passing focused tests.
Each screen covers 336 frozen source entries and 364 groups. No receiving
weights or complete generated outputs are evaluated in the corpus screen.

## Mechanism and controls

For unsigned affine9 codes `q` in `[0, 511]`, let `LOW = q & 255`,
`HIGH = q >> 8`, `c` be the original integer center and `s` the step.
The quantized value is `s * (LOW + 256 * HIGH + c)`. This study preserves
these values exactly; it changes how their HIGH products are computed.

A single live state retains the preceding nonzero HIGH product under the
same weights. Sparse changes update that state; direct execution reseeds it
when changes cost too much. Zero rows bypass the state without clearing it.
Dense seeds perform the original required HIGH multiplication. They are not
additional multiplications for deciding which route to take.

A strong representation control complements a nearly full HIGH mask:
`HIGH' = HIGH - v`, `c' = c + 256*v`, where `v` is either zero or one.
The decoded value is unchanged. For at most four zero HIGH entries this can
replace a dense positive mask with a sparse negative mask. Frequent-symbol
compensation and differential execution are established mechanisms; these
identities are not novelty claims. Both controls must accompany any proposed
adaptive use of this representation.

## Affine9 ablation

Counts below sum LOW and HIGH array-input vectors for one active padded N128
weight bank per source context. Sparse row operations and offsets are counted
separately in the evidence; fewer array vectors alone do not prove lower energy.

| Source role | Raw/direct | Raw/live | Compensated/direct | Compensated/live |
| --- | ---: | ---: | ---: | ---: |
| SANA decoder | 129,737 | 128,348 | 126,609 | 126,214 |
| LTX attention output | 18,377 | 18,260 | 18,341 | 18,248 |
| LTX FFN output | 54,068 | 53,358 | 54,066 | 53,358 |

Relative to the stronger compensated/direct control, live reuse removes
0.31%, 0.51% and 1.31% of these array vectors respectively. In SANA much of
the improvement over raw/direct comes from representation compensation.
These are component execution counts, not full-model savings.

The separate endpoint-quantizer experiment preserves its original source
choices and really serializes its correction packets. It reduces signed
shift/add operations from 27,887 to 25,294 for SANA, 356 to 201 for LTX
attention, and 55,922 to 52,776 for LTX FFN. Those larger component percentages
must not be substituted for the affine9 aggregate counts above. Affine9's
packet-byte ledger remains a proposed layout, not a serialized wire protocol.

## Costs and scope

The proposed live correction register reserves 512 bytes for 128 FP32 outputs.
Sparse history or a binary mask and polarity, updates, reset rules, dependency
service and ports are additional costs. The exact integer reference uses
INT16 HIGH sums with signed W8 bounds; synthetic signed-weight examples check
numerical replay. This does not establish a physical implementation or the
accuracy of approximate/photonic accumulators.

The final observer rejects opposite-polarity transitions before comparing
source entries: their difference cannot be cheaper than direct execution.
This leaves selected execution routes unchanged. It avoids unprofitable
source comparisons rather than creating further array savings.

LTX has only four sampled tokens per K group, selected far apart in the native
256-row input. This cannot establish consecutive-token reuse or an M128
streaming schedule. SANA likewise retains its sampled window order. Before
developing further cache variants, capture a bounded consecutive LTX input,
verify the existing four anchors exactly, and repeat the controls with explicit
tile and classifier-free-guidance boundaries. The current result does not
justify a standalone PhD contribution or a whole-inference energy claim.
