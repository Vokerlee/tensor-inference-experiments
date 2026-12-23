# Can an available residual gate select one group to keep at full precision?

The [G64 study](../../2026-12-09-glu-storage-residency.md) compared
uniform storage widths. The [ordered projection replay](../2026-12-20-sana-fc2-feedback-precision/README.md)
specifies the operand identities and arithmetic. Use those same inputs
for one predeclared selection. The [prediction](../../../data/protect-gate-20261223/README.md)
and [program](../../../scripts/protected_gate.py) were frozen at
fa2b9263639bfad3259299ab01f3d05a52fdb456. This is a mechanism check
on development data. No model was executed.

## Decision and controls

For projection output row j and activation group g, define R(j,g) as
the sum of absolute weights in its 64 columns. All groups have the
same assumed unit bound on each coordinate of input error. Holding
one group g exact leaves the affine worst-case maximum coordinate
error equal to the largest value of

    abs(gate[j]) * (row_sum[j] - R(j,g))

over output coordinates j. The reference residual adds the same skip.
Use a full scan over all groups as the precise affine control. It does
not measure realized error or account for casting. The cheap rule
uses the largest gated row sum and protects its largest group. If
that row after protection still exceeds every other unprotected row,
no other choice can lower the maximum. The monitor needs the top two
gated row sums and the top row's precomputed group and contribution.
It uses no observed activations and no extra matrix product.

The two fixed controls are the last group in natural order (44) and
the equal-gain optimum compiled solely from weights. Also retain a
uniform byte baseline. Use original BF16 data for the protected group.
Others use independent symmetric signed G64 byte codes with a power
of two scale, reconstructed as BF16. Restore the original column order
for every policy. A protected group may be generated last only when
the upstream operation permits that permutation. No conversion time,
port saving or capacity advantage is measured in this numerical test.

## Measured outcomes

Each call contains 16 saved rows. Indices start at zero. In **all four
calls** output coordinate 446 satisfies the dominance test. The cheap
and full choices coincide. The per-block group also stays the same
between calls. A block-specific constant chosen from the first gate
would reproduce the second selection on these data. That observation
is retrospective and uses information beyond the weight-only control.

| Call | Block | Static group | Gate group | Static bound | Gate bound | Second-largest unprotected row |
|---|---:|---:|---:|---:|---:|---:|
| 000 | 0 | 38 | 26 | 2458.06 | 2444.12 | 1160.85 |
| 028 | 0 | 38 | 26 | 3249.92 | 3231.49 | 1288.49 |
| 014 | 14 | 0 | 31 | 4321.53 | 4303.06 | 1433.39 |
| 042 | 14 | 0 | 31 | 5713.70 | 5689.28 | 1585.42 |

The following columns report the sum of squared errors over the
rounded residual. The final column compares the maximum row-relative
error of the gate choice after centered normalization to both fixed
controls. All calculations use the same ascending FP32 recurrence.
Round the projection, gate product and residual in order to BF16.
The reference uses all original BF16 inputs and the same recurrence.
The largest row-relative difference between that reference and the
captured native residual is below 0.000091.

| Call | Byte | Last | Static | Gate and full | No worse than both after normalization |
|---|---:|---:|---:|---:|---|
| 000 | 0.423502 | 0.411476 | 0.424195 | 0.413283 | No |
| 028 | 0.532702 | 0.527967 | 0.530832 | 0.280440 | Yes |
| 014 | 17.626333 | 18.425293 | 17.016845 | 17.451164 | No |
| 042 | 27.214013 | 27.136466 | 27.046858 | 27.125874 | No |

Only call 028 passes both parts of the frozen deployment rule. Reject
the selector for that objective. Even relative to all-byte storage,
a smaller total squared error in all four calls coexists with larger
squared error on 4, 6, 4 and 5 individual rows respectively.
[Full metrics](result.json) preserve every row. The second receiver
is non-affine centered normalization with epsilon 1e-6. It is an
explicit diagnostic, not the next complete transformer block.

## What failed and when to revisit

The major difference is the objective. Unit independent coordinate
errors permit an adversary to align signs, while realized errors have
different group scales and can cancel. The logged comparison also
changes the metric and includes rounding. It cannot attribute a loss
to just one of these causes. No result justifies a requirement for a
dynamic selector, a speedup or an end-to-end quality guarantee.
Reopen if the actual downstream requirement is a certified coordinate
bound or if a pre-production observation can separate competing
actions at a justified final tolerance.

## Reproduction

[Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51299653186)
used CPython 3.12.16, NumPy 2.5.4, one BLAS thread, a 1 GiB address
limit and a 150 CPU-second limit. The earlier capture provides the
pinned checkpoint, two stages for blocks 0 and 14, and SHA-256
identities. The reader accepts only exact HTTP byte ranges and checks
the original tensor identities. Weight payloads total 13,271,040
bytes. No checkpoint is stored with this report.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/protected_gate.py --out /tmp/protected-gate.json
```

Compare group choices, passing flags and row errors with result.json.
Bound comparisons use relative tolerance 1e-12. Reductions in a
different numerical implementation can change the finite residual.
