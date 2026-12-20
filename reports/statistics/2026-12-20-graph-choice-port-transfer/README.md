# A fixed-order compiler decision on a held gradient port profile

This check turns the comparisons of exact placement into one
finite compiler decision. The [frozen protocol](protocol.md)
combines quality availability, named memory reservations,
exclusive service and the actual consumer deadlines. Each
candidate has a concrete witness. Keep the known incumbent if
no witness fits every hard condition and strictly improves
the final output. Dropping an inherited witness leaves open
the possibility of a different valid order.

## Candidates, physical replay and calibration

Use ConvNeXt's exact early FC2 and late gradient readers. The
activation arena is 58,584 B. Argument and result SRAMs each
have a 2 MiB limit. Every packed alternative preserves BF16
words with the original exact encoder and fixed source
arithmetic. The successful archived numerical contract is
available before placement for these declared packed modes.
It does not establish a bound for unprofiled inputs.

Generate command graphs from the original capture. Each
template fixes the representation, traversal, number of
ingress slots and retention placement. Place every coupled
transfer in the order of both of its exclusive ports. Reuse
orders obtained with the two reference result rates, 32 and
256 B/tick, for the held rate of 64 B/tick. Verify each replay
with the actual scheduled durations and the parent lease and
address audits. Resource proofs for any unchanged template
still come from its physical graph builder. The selector has
no device-specific SRAM thresholds beyond the named caps.

Separately, use the [archived P/V two-outcome witness](../2026-12-20-attention-common-panel-prefetch/README.md)
to check the same hard conditions. The prefetched route
ends acceptance at tick 734 and preserves refusal at 739.
Its observation arrives at 130, before the first differing
issue at 161. A shared-only alternative with acceptance at
700 is rejected because refusal is at 833. Delaying the
observation in the certificate to tick 162 also rejects the
otherwise fast candidate. This is a check on known behavior,
with no fresh attention execution.

On ConvNeXt, forecast from the primary input before opening
the held-rate schedule search or running the decision on the
other captured block. The strongest comparison reoptimizes
placement and priority in the same finite menu at the held
rate. A second check compares choosing only by the first
gradient or by the sum of input, local, result and move
command bytes. The byte proxy counts an issued simultaneous
move once, and includes staged native operations. It does
not measure physical energy or per-port utilization.

## Held result

| Move width, B/tick | Decision | End of forward FC2 | First gradient | Final gradient |
| ---: | --- | ---: | ---: | ---: |
| 8 | Verified exact packing | 5,052 | 6,721 | 11,841 |
| 8 | Lowest transfer byte count | 6,354 | 9,170 | 14,808 |
| 16 | Verified exact packing | 5,052 | 6,721 | 11,841 |
| 16 | Lowest transfer byte count | 5,452 | 7,500 | 12,946 |

Both captures give these model ticks. On each, the frozen
packing plan matches the strongest newly searched certified
static result among 372 verified schedules per profile.
No addressed plan has a verified improvement at those
deadlines. The first-gradient-only rule happens to make
the same packing choice on both profiles. The byte proxy
favors an addressed move with 1,310,720 issued command bytes,
against 1,497,664 for the packed choice on the primary input.
That choice misses both early deadlines and finishes later.
This is a transfer of an exclusion and an incumbent witness,
with no demonstrated advantage over exact target-specific
static reoptimization. The checked cases reuse the same
operator structure and do not establish that the conditional
advantage in the P/V calibration generalizes.

## Reproduction

[The frozen forecast run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50638259518)
produced [forecast.json](forecast.json) from
`snapshot/graph-choice-port-forecast-20261220`.
[The two held replays](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50638451115)
produced [primary.json](primary.json) and
[independent.json](independent.json) from
`snapshot/graph-choice-port-validation-20261220`.

```sh
python3 scripts/gradient_port_choice_transfer.py --output /tmp/gradient-port-forecast.json
python3 scripts/gradient_port_choice_transfer.py --cohort independent \
    --forecast /tmp/gradient-port-forecast.json --output /tmp/gradient-port-validation.json
```

Use `--cohort primary` for the reoptimized calibration block.
