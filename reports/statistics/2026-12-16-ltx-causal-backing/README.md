# Causal retention with priced on-chip backing transfers

The replay uses the [traced LTX call-0 RMS boundary](../2026-12-16-ltx-causal-normalized-codes/README.md)
and the [panel-major producer](../2026-12-16-ltx-lookahead-live-state/README.md).
It repeats the 160 captured positions in controlled stripes, with
direct, spatial Winograd and quarter-mixed Winograd producers and
two or four bytes of priced raw staging. A decision sees the
current original panel, the committed receiver state and the
available local credit. Lookahead consumes the next panel only
after it arrives. No policy uses a planned future row profile.

## Allocation and service

The 2 MiB result buffer reserves worst-case producer scratch,
resident row statistics and a 1 KiB streaming workspace. The
remaining bytes are a persistent data credit. A record that
does not fit is written to a dedicated 8 MiB region in on-chip
backing. The total live record size, including at most one
pending package per row, provides an input-independent bound
on this reservation. A reread before conversion or normalized
delivery uses the reserved workspace. An encoded pending
package can discard unchosen portions without rereading them.
The model counts byte ownership, without physical fragmentation
or precision claims for the assumed metadata field sizes.

The exact policy stores every retained panel in the captured
exact format. Immediate compression tests the current numerical
certificate. The credit policy does the same until the
resident bytes plus an exact reservation for all remaining
retained slots fit the local credit. It skips subsequent
compression tests in that stripe. Lookahead uses its pending
raw or encoded record based on pending size. The final row
of each policy is checked against the exact normalized output.

The service lower bound allows wave packing and resource
overlap. The ordered witness finishes producer work and
serializes the dependent receiver reads, actions and writes.
It charges each transferred record in whole 256-byte link
tokens. Both prices include final writes and conditional
weight prefetch. Receiver actions are tested at prices of
zero and 16 tokens, with the same encoding and placement in
both settings. Neither price is calibrated to a device.

## Results

There are 96 matched workload/resource settings for each
action price. All four policies fit the two declared memories.
The maximum backing peak across the complete grid is
4,424,704 bytes. The local peak bound never exceeds 2 MiB.

| Policy | Settings using backing out of 96 | At 16 tokens, shorter ordered witness than immediate | Ordered witness beats immediate's lower bound |
| --- | ---: | ---: | ---: |
| Exact | 76 | 96 | 76 |
| Immediate | 60 | — | — |
| Credit | 60 | 44 | 28 |
| Lookahead | 59 | 0 | 0 |

Credit and immediate have identical backing byte traffic in
all settings. Both can place the early records in backing.
Once the exact reservation succeeds, all remaining exact
slots fit locally, so the credit policy skips observation
without another backed publication. The two ordered times
also agree in all 96 settings at zero action price. At that
price exact has a shorter ordered witness in eight settings,
ties in 20, and takes longer in 68. Per-record transaction
rounding affects these comparisons even when a policy writes
more payload bytes.

For mixed Winograd with a four-site stripe, 16 calls, four-byte
raw staging and tolerance 1/32, immediate compression has a
service interval of 1,490,432 to 1,783,040 ticks at 16 tokens.
Credit has 1,232,512 to 1,419,840 ticks and both use zero
backing bytes. Exact requires 2,367,488 backing-link bytes
over the schedule and has an ordered witness of
1,104,160 ticks at this price. These are model witnesses
within the declared scratch and bandwidth assumptions. An
energy comparison would need independent prices for receiver
operations and backing transfers.

For finalized records that must be consumed, twice the peak
overflow of finalized bytes gives a backing-traffic floor.
Exact retention attains that floor in all tested settings.
Immediate and credit attain it in 36 of 96. This separates
traffic forced by the local capacity from extra traffic due
to the placement order or pending records.

The [final hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49870573472)
checks 876 allocation controls and 768 policy/workload cases.
[Run 1](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49869937356)
checks the placement and numerical invariants.
[Run 2](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49870276164)
adds the finalized-record traffic floor.
[Run 3](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49870408891)
adds the ordered service witness. The final run charges separate
transactions in that witness. The [archive index](index.json)
binds all logs and numerical outcomes. No silicon timing, energy
or network-task measurement is inferred.
