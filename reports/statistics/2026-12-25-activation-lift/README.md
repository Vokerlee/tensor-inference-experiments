# Two activation scales at one signed-byte input

[Integer conversion](lift.json) · [Shared anchor](anchor.json) ·
[Finite probes](prefix.json) · [Scale and recoding controls](../2026-12-25-activation-beats/README.md)

## Decision and controls

After seeing the first 128 BF16 values, keep a four-bit code per
value and one eight-bit scale. An independent second scale can
require two separately scaled partial results. Can the two halves
instead expand into one signed-byte argument while preserving their
decoded values? Compare this with waiting for the second half.

Use the same 3 × 3,136 archived activation rows and 96 × 256 W8
groups as the preceding comparison. Here use the integer weight
codes and one exact scale per output directly. This avoids
per-coefficient binary32 rounding in the preceding diagnostic.
The reference is the same W8 group applied to the wide BF16 input.
All output losses are sums of squared errors with exact rescaling.
The bias, folded beta contribution and remaining input channels
are unchanged. Their common additive contributions cancel.

## Causal construction

Use four covering requests per element, based on fractions 12/16,
14/16, 15/16 and 16/16 of the local peak divided by 7. Round the
scale upward. Compute signed codes by nearest-even rounding with
saturation at ±7. Keep the candidate with least squared source
error, preferring the smaller scale at a tie. The **common**
control uses one BF16 scale and a maximum over the full row.
The other methods use an eight-bit positive scale per 128 inputs,
m × 2^(e−3) for m from 8 to 15 and e from −15 to 16.

Choose the first scale independently. For a proposed second scale,
substitute the closest compatible one, preferring the smaller at
a tie, then compute its codes and score. For the independent control
no substitution is made. For the integer path, divide both scales
by their greatest common unit on the dyadic grid. The two integer
factors must be at most 18 so that seven times either fits in 127.
The shift control also requires each factor to be a power of two.
The checker verifies every compatible pair on both code extrema
and exact reconstruction for every tested packet. Each integer
dot fits in INT32. The independent control has no such requirement
for its common reconstruction.

## Late controls

Adapt the activation rule in [Kang et al., Appendix A.3](https://arxiv.org/html/2611.32096v1)
to two groups, using our given inputs and W8 projection. Divide
the full peak by 56 and round upward to binary16. Each group uses a
multiplier equal to its peak divided by seven times this anchor,
rounded up and clamped to 1 through 8. The signed range is −8 to 7.
The common factor multiplies the integer dot. This does not reproduce
the paper's transforms, weight fitting, kernel or model.

Two **additional controls** allow clipped peaks in that rule.
The four-candidate search applies each fraction to both peaks.
The sixteen-candidate search tries all pairs of fractions.
Both choose the smallest combined squared source error, then
the smaller anchor and lexicographically smaller expanded digits.
Only the original anchor rule is attributed to the paper.

## Full capture

Output SSE relative to the common four-candidate control. Lower
is better. Each column has a separate denominator.

| Rule | Block 0 | Block 1 | Block 2 |
|---|---:|---:|---:|
| A4, single covering scale | 1.0540 | 1.5205 | 1.5313 |
| Common, four candidates | 1 | 1 | 1 |
| Independent local scales | 0.9138 | 0.8193 | 0.8676 |
| Shift-compatible | 0.9835 | 0.8960 | 0.9640 |
| Integer-compatible | 0.9170 | 0.8213 | 0.8730 |
| Late anchor | 0.9829 | 1.1552 | 1.1682 |
| Late anchor, four | 0.9341 | 0.8289 | 0.8846 |
| Late anchor, sixteen | 0.9143 | 0.8183 | 0.8645 |
| A8, single covering scale | 0.00498 | 0.00393 | 0.00427 |

The integer path beats shifts in all three aggregates as predicted.
It nearly matches independent rescaling. The strongest late search
has smaller error in every block. Ordinary A8 is much more accurate.
The relative L2 errors of the integer A4 path are 24.05%, 22.35%,
19.23% on the isolated contributions. No task tolerance was imposed.

| Block | Independent pair fits INT8 | Fits with shifts | Integer wins vs common | Losses | Lower source error but higher output error |
|---|---:|---:|---:|---:|---:|
| 0 | 2880 | 380 | 2105 | 1018 | 886 |
| 1 | 2852 | 435 | 2280 | 828 | 658 |
| 2 | 2946 | 382 | 1974 | 1130 | 982 |

Each denominator is 3,136. Closeness in input space cannot certify
the preferred matrix result. The independent compatibility count
tests the two independently selected scales. Projecting each proposed
scale into the compatible menu can also change the winning candidate.

## Boundary information

The first half of the causal construction occupies 520 bits after
its local decision. This excludes transient conversion scratch.
For the late anchor consider a finite set of BF16 prefixes. Two
prefixes requiring different outputs under one common continuation
cannot share state without a reread. The exact counts below also
hold for the four- and sixteen-candidate extensions.

| Family | Variable coordinates | Profiles per coordinate | Code lower bound | Integer-output lower bound |
|---|---:|---:|---:|---:|
| Wide | 128 | 128 | 896 bits | 672 bits |
| Peak ratio below three | 127 | 132 | 895 bits | 677 bits |

In the wide family each early value has the form
2^floor(q/40) × (128 + 3(q mod 40))/128 for q from 0 to 127.
A late peak immediately above 112 times the smaller differing
value puts the rounding threshold strictly between that value
and the next. The original anchor checker uses one late peak.
For the stronger searches repeat it 32 times and fill with zeros.

In the moderate family one early coordinate is 1. Vary other
coordinates over zero and positive BF16 values from 1/16 to 1.
The late probes have 32 copies of n/64 for n from 171 to 191
and otherwise zeros. The early multiplier is 3 when the late peak
is not clipped. The 21 probes give 132 distinct monotone response
profiles. Representatives are included in [the certificate](prefix.json).

For both families the checker bounds all early rounding errors
plus the 32 peak errors. The resulting total is strictly below
the late error alone if the chosen late fraction is at most 15/16.
With the full late peak every early fraction gives the same
multiplier. Thus the original and extended rules agree on these
probes. Restricting variation to the first 96 columns still gives
distinct integer outputs, since the checker verifies a nonzero
integer determinant in each weight bank. Keep the fixed early
peak outside those columns. Rounding the final outputs again
can erase a distinction.

These are operator inputs, independent of the captured image.
They bound exact single-pass emulation of a named rule. They do
not impose the same bound on another activation quantizer or on
the fidelity of a final prediction.

## Reproduction and hardware scope

At the [checked revision](https://github.com/Vokerlee/tensor-inference-experiments/tree/203dfa709f2b81f6b33e92ff775d3800fa65c106)
use Python 3.12.16 and the standard library.
[Integer run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51739017260) ·
[Anchor run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51739569798) ·
[Clipping proof](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51740320244).

```sh
python3 -B scripts/check_activation_lift.py --output /tmp/lift.json
python3 -B scripts/check_activation_anchor.py --output /tmp/anchor.json
python3 -B scripts/check_activation_prefix.py --output /tmp/prefix.json
for file in lift anchor prefix
do
    cmp /tmp/$file.json reports/statistics/2026-12-25-activation-lift/$file.json
done
```

The proposed packet uses 130 bytes before alignment with 256
expanded bytes for the matrix. A4 storage does not double INT8
compute throughput. The anchor has a 16-bit scale and two logical
three-bit factors in addition to the A4 codes. Programs can perform
the same conversion. This experiment measures neither conversion
service time nor full-model quality. One archived image is not
independent validation across networks.
