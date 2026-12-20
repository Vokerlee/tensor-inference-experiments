# Finishing the P/V certificate after the last packet

The [one-pass scale envelope](../2026-12-20-attention-scale-envelope/README.md)
certifies a narrow P/V recipe without first learning the packet's
E4M3FN scale. It leaves two modeled ticks after the last update.
This replay checks whether square comparison can replace the last
root, and what the resulting schedule needs from the finalizer and
from packet turnover. It preserves the exact BF16 refusal, the
two probability rows, the archived V summaries and the previous
source-memory budget.

## Numerical paths

Keep the early packet bounds in the same upward grid as the
existing certificate. Subtract their sum and the last packet's
mean term from the conservative source budget. Write the remaining
nonnegative budget in original units as \(R\). If the last
packet has \(n\) values and its moment radicand is \(A\), the
condition is \(A \le (n R)^2\). The budget is rounded down to
the accumulator grid before this comparison. With unchanged
overflow rules this is equivalent to rounding the last square
root up and testing the original integer certificate. In the
audit the exact comparison consumes 141–146 bits on the
accepted pair.

The smaller comparison drops the nonnegative centering
subtraction from the last radicand. The coefficient on the
squared-error sum is rounded up at compile time, and the
nonnegative remaining-budget operand is shifted downward
before squaring. Its shift uses the declared 24-bit probability
mass limit and the head's value maximum, without fitting to the
realized residual. Early roots use their normalized radicands
rounded up and a separately rounded-up mean term. Both are in
the bound's grid.

The two accepting rows survive this conservative change.
For them the last comparison uses at most 42 bits, with a
19-bit compiled coefficient, a squared-moment counter using
at most 20 bits, and a right-hand operand of at most 21 bits.
The declared right-hand field has 24 bits. Case 21 and the
independent head still refuse. By contrast, grouping the last
two or all four roots with either uniform Cauchy--Schwarz
weights or weights derived from V dispersion loses acceptance
on the more sensitive row of case 18. Those groupings cannot
remove the finalizer for this pair.

## Service and storage

Both lanes close their four candidate packets at ticks 13,
21, 29 and 34 under the frozen 64-value-per-tick input
service. Give each stage a declared number of independent
operation slots. Test result preparation, an early root of
two model ticks, accumulation, and the final comparison.
Keep an old packet snapshot if preparation cannot start
immediately as the next packet begins. Account for the
normalized early-root input and mean between preparation
and retirement. A fixed early payload uses 40 and 16 bits
respectively per row. The largest root code is reserved for
refusal, so a wider payload is not silently narrowed. The
independent head exceeds this interface and refuses.

| Finalization service | Decision tick | Occupied modeled bytes |
| --- | ---: | ---: |
| Two lanes, unnormalized root on final packet | 39 | 84 |
| One lane, unnormalized square comparison | 37 | 84 |
| Two lanes, unnormalized square comparison | 36 | 84 |
| Two lanes, normalized, one-tick preparation, snapshot | 36 | 48 |
| Two lanes, normalized, two-tick preparation | 37 | 48 |
| Two lanes, normalized, one-tick preparation, direct turnover | 36 | 44 |

Storage combines the 30 B persistent counters with live
packet snapshots and stage payloads. In the final row, direct
turnover lets preparation use the just-closed counters while
the next packet starts. The two live 56-bit early payloads
consume the remaining 14 B and finish before the final
packet needs its comparison. The model can reuse the
counter space for the final operands at that point. With
no turnover bypass the raw snapshot costs 18 B and exceeds
the 44 B allowance. The final gate retains the established
608/741-tick protected pair in the unified arena, conditional
on the listed service.

This is an arithmetic and resource schedule, without a
clock implementation. The viable row requires simultaneous
preparation and comparison service for both probability rows,
an outward normalization in preparation, and concurrent
ingress on rollover. The occupied bytes do not include V
metadata or unmodeled pipeline registers and controls.
The result gives an interface requirement to validate before
claiming a hardware speedup.

Run `python3 scripts/verify_attention_finalization.py --output /tmp/result.json`.
The [hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50626550265)
produced [result.json](result.json) from
`snapshot/attention-finalization-20261220`.
