# A certified format can fail the storage and service contract

The [archived SiLU replay](../2026-12-16-ltx-silu-retention/README.md)
uses BF16 convolution outputs from LTX calls 0 and 9 and three
fixed affine fixtures after RMS normalization. This comparison
uses the same 320 rows, bounded original RMS statistics, three
receivers and absolute post-SiLU RMS allowance of 1/32. The
original inverse or direct lowering has already deposited the
source values. The test does not combine errors from a changed
inverse, infer native affine values or execute the later network.

## Matched schedule

Each row has seven candidate N128 input panels and one final exact
panel that gates the receiver. The producer emits an original BF16
panel every eight or 32 ticks. At that event a 256 B input
reservation is live. A single physical preparation sequence
charges the observation, conversion and aligned store. For a
nonaliased conversion, reserve the packet destination during
conversion and release the original landing only after completing
the store. Raw storage may retain the source address. The
receiver waits for the final exact panel and paid preparation,
then reads and decodes the chosen carriers and executes the same
modeled RMS/SiLU work. Count the final exact panel and transitions
in the same live-data budget. Ingress is fixed and consumes the
same storage in every schedule.

Test literal BF16, exact exponent deltas on each N128 packet, and
E4M3FN or INT4 of the original power-of-two formats. The exponent
codec checks numerical identity of the archived BF16 words in
their dyadic representation. Signed-zero identity is outside the
integer source representation. The exact comparator grants
exponent range metadata, then charges packing, stored transaction
bytes and reading. A converted panel needs two 128-lane encode
passes and one decode pass at the declared 32 lanes/tick. An
observing policy pays four additional abstract lane passes
before even a wide choice. That is an optimistic common
observation price for the three fixtures, not a hardware timing
measurement.

The precise standalone certificate is taken from the earlier
signed derivative bound. Every committed narrow panel must fit
the accumulated error allowance on all supplied receivers at
that step, using the original prefix energy. A control sees the
identity receiver before placement and checks only it. The
shared policy has to cover the full declared family. A row is
directly reconstructed with real SiLU for the output discrepancy.
The wide comparator needs no observer. Four designated held
rows, one from each existing capture, are also exhaustively
enumerated using the same reservations, observation work and
port prices. The exact oracle uses future row values only as a
scheduling control.

## Test of a suffix reservation

The first shared selector chooses the safe option with the best
current elapsed estimate and may consume too much arena for
later raw arrivals. After testing that selector, compare a
simple causal storage rule. Before choosing a panel, estimate
the footprint of its current retired prefix plus an all-raw
suffix. If it exceeds the budget, rank numerically safe options
by physical stored bytes before timing. Use the same rule for
the exact-capacity control and evaluate the shared selector with
four and eight abstract observer passes. The rule sees no
future coefficients or activation values. It cannot guarantee
completion, because a later panel may have no sufficiently cheap
certified encoding. Compare against exhaustive scheduling on the
four designated rows.

## Results

Counts below require both an admitted timeline and a valid
certificate for the selected policy. The identity-only policy's
promised certificate covers only identity.

| Alignment / arrival gap / capacity | Fixed BF16 | Exact | Greedy shared | Suffix-aware shared, four passes | Suffix-aware shared, eight passes | Identity only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 B / 8 ticks / 1,536 B | 0 | 0 | 0 | 0 | 0 | 0 |
| 32 B / 32 ticks / 1,536 B | 0 | 0 | 0 | 253 | 0 | 142 |
| 32 B / 32 ticks / 2,048 B | 320 | 320 | 320 | 320 | 320 | 320 |
| 256 B / 32 ticks / 2,048 B | 320 | 320 | 320 | 320 | 320 | 320 |

At 1,536 B with the slower ingress, the suffix-aware rule keeps
253 of 320 rows under all three declared tolerances. Even the
smallest settled exact packet inventory needs 1,760–1,888 B
across these rows, before any transient overhead. The
identity-only policy fits 142, but all 142 give a binary64
discrepancy above the limit for at least one of the other
receivers. Exhaustive shared scheduling fits all four selected
rows at the same pressure. The suffix-aware rule finds three.
Its three successful timings are 395, 395 and 392 ticks,
against oracle timings 384, 392 and 387. This is a feasibility
gain over the greedy policy and leaves a gap to complete
decision search.

At 2,048 B and 32-byte alignment, the strongest exact policy
takes 384 ticks per row in this menu. With four observer passes,
the shared policy saves one tick on 132 rows and two on nine;
179 tie. Doubling observation work gives 440 ticks per row.
At 256-byte alignment, every carrier occupies 256 B and has
the same read transaction count. The best exact result is
328 ticks. The shared policy ties at four passes and takes
335 ticks at eight. Extra compute buys no reduction in
physical bytes in that profile.

## Exclusions available before numerical observation

At the eight-tick arrival gap, the last input lands at tick 56.
The fastest exact converted panel in the declared format needs
at least 13 ticks of service, rounded to at least 160 B of
storage. At most four conversions can finish before the last
landing, forcing at least 1,664 live bytes even with the best
exact packet sizes. For the shared selector, the fastest narrow
panel needs at least 27 ticks with the four-pass observer and
stores at least 96 B. At most two such conversions can finish,
forcing at least 1,728 B. Both exceed the 1,536 B capacity
without requiring knowledge of the SiLU fixtures' inputs.
Changing ingress timing or paying for more overlap changes
these physical exclusions.

This gives a compiler choice among exact and narrow retention
based on burst alignment and arrival pace, as well as receiver
tolerance. The 253 fitting rows establish a modeled capacity
opportunity. They do not establish native LTX timing, the
availability of modulation coefficients at ingress or a
hardware observer with the abstract service price.

## Reproduction

[The suffix-aware run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50570861294)
compares both observer prices and exhaustive controls. [The final
run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50570951461)
also checks the exact footprints and physical ingress lower bounds
and produced [result.json](result.json) from the
[source snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/ltx-silu-order-format-20261220).

```sh
python3 scripts/ltx_silu_order_format.py --output /tmp/ltx-silu-order-format.json
```
