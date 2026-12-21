# Round at a K seam or correct at the return

The [step-four phase check](../2026-12-21-winograd-phase-step-four/README.md)
preserves an unrounded paired return and
carries enough information to recover the
separately rounded reference. Here the
published return is the sum of the separately
rounded segments. It can be generated without
a phase field on the return itself.

In the seam variant, round the first segment
before accepting products from the next segment.
For each subsequent tie use the quotient parity
relative to the prefix already accumulated.
At a common dyadic step this takes one bit of
prefix parity. If the steps are nonincreasing,
the prefix is still an integer multiple of the
current step and the same rule applies.
For arbitrary step order, the prefix residue
modulo twice the current step is sufficient.
As a distinct implementation, keep accumulation
unchanged and form the rounded paired return
at egress from the total and the first segment
residue. That option needs more local phase
state but does not insert arithmetic into
the K feedback path.

The hosted arithmetic control checked 8,214
signed two-segment cases, 85,184 mixed-step
three-segment cases and five scenarios on each
of four constructed C128/N128 tiles. All match
the sum of directly rounded segments.
At step four the same current total six
requires result eight for rounded prefix zero
and result four for rounded prefix four.
The prefix parity is therefore needed in
the general seam model. If the exact
unrounded fallback is also required, the
discarded difference must be recoverable.
The original residue modulo twice the step
recovers both this difference and prefix
tie parity. The finite code checks verify
the complete residue mapping.

All arithmetic uses declared exact integer
accumulation and unsaturated nearest-even.
This is a numerical check with the same
constructed Winograd operands. It does not
measure whether the seam update fits the
physical MAC feedback latency, whether
changing half order preserves input
readiness, or whether egress correction
fits the earlier bank calendar.

```sh
python3 -B scripts/check_winograd_rounding_seam.py --output /tmp/winograd-rounding-seam.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50835064707)
at `318089f5d7917faf04f7eb3034657fd35de24239`
produced [result.json](result.json). The restored
payload matched the SHA256 printed by the run.
