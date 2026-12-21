# Exact error of several dyadic rounders sharing one input

An integer input on a bounded signed lattice
is rounded directly to steps that are powers
of two. A scalar reader combines its branches
using signed integer coefficients. The
reference uses the same combination of the
unrounded input. The check compares a
low-to-high bit-state recurrence with direct
integer enumeration, including midpoint ties,
interval bounds and negative inputs. It uses
nearest-even rounding with no saturation.
The only difference from the independent
error estimate is that all branches see the
same source value.

The hosted run checks 4,596 signed interval
and coefficient cases, plus eight example
rows on the interval −32 through 32.
It verifies the minimum and maximum values
and that their reported witnesses lie in
range and produce those values. The finite
examples include zero coefficients, opposite
signs and one rounder alone. The independent
estimate is attained in the single-rounder
control.

| Coefficients and steps | Independent bound | Attained absolute maximum |
|---|---:|---:|
| +1 at step 2, −1 at step 4 | 3 | 2 |
| +1 at step 2, +1 at step 4 | 3 | 2 |
| −4 at step 2, +2 at step 4, −3 at step 8, +6 at step 16 | 68 | 48 |
| +1 at step 8 | 4 | 4 |

For the first case, a separate 60-bit-domain
control also returns −2 through 2, with
attaining witnesses. That case checks the
bit-state procedure without enumerating the
60-bit domain. It is an integer arithmetic
comparison. There are no model runs, network
accuracy numbers or device timing claims.
The mechanism complements the
[earlier activation rounding experiments](../../2026-11-24-activation-rounding.md),
which use real neural network graphs.

```sh
python3 -B scripts/check_shared_dyadic_error.py --output /tmp/shared-dyadic-rounding.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50825084470)
at `1eeef54f2e2fe029628fddedc994dd4f3903fd6e`
produced [result.json](result.json). The restored
payload matched the SHA256 printed by the run.
