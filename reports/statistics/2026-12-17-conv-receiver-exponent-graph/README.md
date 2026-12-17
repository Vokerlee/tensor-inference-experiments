# Receiver-constrained exponents for hardware Winograd

The [paired scale-window study](../2026-12-17-conv-scale-window) compares
implicit im2col with Winograd using exact captured BF16 sources and
diagnostic spatial output contracts. This follow-up holds the same
32 LTX and SANA tile groups and four synthetic signed filter outputs
per group. It allows different physical weight exponents among the
16 coordinate packets. Winograd boundary rows in the weight transform
produce even integer codes. Divide the affected codes by two per
boundary axis and increase their weight exponent by the same amount.
That representation change preserves the exact weight, with physical
weight exponent offsets of zero, one or two steps relative to the
common baseline. All comparisons retain the same integer dot products
in real units for a given activation scale.

## Selection under combined exponent spans

Let `h[j]` be the minimum covering activation exponent, `w[j]` the known
weight offset, and `t[j]` the combined physical exponent. The lower
bound for `t[j]` is `h[j] + w[j]`. One option restricts the spread of
activation exponents alone. A second constrains the physical spread
over the tile. The third constrains only the packets that meet at each
inverse fan-in. For a fan-in of span `d`, any two participating packets
require `t[i] >= t[j] - d`. Shortest paths over those constraints yield
the least physical exponents consistent with every lower bound. This
captures scale interactions when a packet feeds multiple inverse
supports. The difference-constraint construction uses fixed support
graphs from the chosen inverse.

At INT8, a tile-wide activation span of one step violates the same
physical fan-in span in all 32 groups. A two-step activation span
violates it in 12. Both physical methods satisfy all fan-in constraints.
At a physical span of one step, the fan-in methods preserve 286 of 512
independent activation headers, compared with 275 when constraining the
whole physical tile. They use 206 versus 204 packed bytes across all
tiles. At a physical span of two steps, the two modes produce identical
results in this grid. The full size of the relaxation therefore depends
on where the largest packet scales occur in the inverse.

## Synthesis under a fixed accumulator width

With `B` signed integer bits and symmetric dot bounds `b[j]`, each
fan-in needs the aligned L1 sum of those bounds to fit within
`2^(B-1)-1`. The experiment certifies the bound before the products
using the full activation code limit times the compiled integer weight
L1 norm of each output lane. The test uses a shared exponent floor at
each fan-in and checks all four active lanes. It also checks the
resulting widths at the separable inverse and spatial output. The
three controls use the same magnitude envelope.

- **Tile span from width.** Convert each fan-in width limit into a
  sufficient exponent spread using the unshifted sum of its bounds.
  Apply the smallest allowed spread to the entire tile.
- **Fan-in spans from width.** Keep those sufficient spread limits
  on their respective supports and solve the combined constraints.
- **Direct width synthesis.** Use the actual weighted sum of the
  bound shifts. For one support and a candidate floor `f`, lift every
  exponent lower bound `l[j]` to `max(l[j],f)`. The worst declared
  integer magnitude is then the maximum across lanes of
  `sum(b[j] * 2^max(0,l[j]-f))`. This is nonincreasing in `f`,
  so binary search gives the first legal floor. Repeat this necessary
  lift across overlapping supports until no floor increases. Each
  lift preserves all feasible solutions of the original width model,
  so the resulting feasible vector is componentwise least under that
  model. A common maximum exponent gives a finite upper bound on the
  iteration whenever the unshifted sums fit. The guarantee uses the
  stated worst-case envelope and fixed compiled weight codes.

All three methods certify all 32 groups at every tested width. The
results below use INT8 activations and the common diagnostic receiver
of ReLU followed by horizontal differences. Error is pooled relative
RMS. Packet counts and metadata bytes are totals across 32 groups with
512 coordinate packets. The metadata uses the exact header/escape
format with byte-aligned framing from the parent study.

| Signed width limit | Method | Independent headers retained | Descriptor bytes | Receiver error |
| --- | --- | ---: | ---: | ---: |
| 22 | Tile or fan-in spans | 108 | 192 | 8.477% |
| 22 | Direct width | 317 | 204 | 3.625% |
| 23 | Tile span | 275 | 204 | 6.291% |
| 23 | Fan-in spans | 286 | 206 | 5.980% |
| 23 | Direct width | 452 | 214 | 3.426% |
| 24 | Tile or fan-in spans | 392 | 211 | 3.141% |
| 24 | Direct width | 502 | 216 | 3.533% |

At 22 signed bits the direct width solution preserves 209 more packet
headers with 12 additional descriptor bytes over the entire captured
set. At 24 bits it improves spatial RMS from 2.661% to 2.521%, while
the diagnostic contrast error increases. Receiver error can reverse
because signed residuals combine differently even when each entry's
quantization step is as fine or finer. Direct synthesis takes at most
three passes over the four fan-ins in these captures, including the
termination pass. The replay receives the exact transformed peaks and
fixed weight bounds before making the decision. Measuring their
availability and the latency of the search remains part of a timed
hardware comparison. The retained physical span and width evidence
describe this small signed-filter receiver with exact spatial synthesis
and a defined FP32 output cut.

## Verification

The [span run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49946833568),
[width-bound run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49946983830),
and [final verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49947333702)
agree on the overlapping outcomes. The hosted checks exhaust 81 small
span-constraint cases and 216 small declared-width cases against
complete enumeration. The replay checks the exact spatial output of
the recoded weights against the original weight representation at the
same activation exponents. The [archive index](index.json) binds all
19 source blobs and three hosted logs to the final capsule.
