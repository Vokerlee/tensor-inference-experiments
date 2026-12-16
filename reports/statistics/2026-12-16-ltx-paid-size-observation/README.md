# Paid panel-size observation before FIFO admission

This replay composes the prior [write-size feasibility test](../2026-12-16-receiver-size-threshold)
with the [ordered late-vector service](../2026-12-16-ltx-ordered-completion-credit)
over 120 captured-data LTX cohorts. The formats come from the same
absolute post-SiLU RMS certificate at 1/32. The comparison keeps the
vector receiver's original denominator and FIFO release order.
Encoding and decoding each charge one extra modeled slot
for a compressed panel. All profiles use the same numerical choices.

The blind policy issues the oldest ready panel eligible under the
256-byte bound. The oracle uses the actual payload size at issue
with the same priority, without paying to find or hold it. A probe
starts only when no ready panel passes the blind test and when a
65-byte outcome could fit. Its speculative production and inspection
occupy the producer. A successful probe also pays the declared encode
and copy service. During the copy, both the raw scratch and encoded
payload count against the same capacity. If the width fails the
pre-check threshold, the result is discarded and that panel can
later run through the direct path. The probe uses the capacity
credit at launch. A bounded-idle probe additionally requires that
its worst service fit before the next declared arrival or release.

## Results

The grid comprises three capacities (1,920, 2,304 and 2,816 bytes),
two active windows and two producer readiness profiles. Every regime
below has 720 staggered settings. Faster and slower compare last
receiver completion with blind admission. The slots are model
inputs and timing outputs.

| Policy | Raw scratch (B) | Scan slots | Copy slots | Faster | Slower | Committed probes | Discarded probes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle | 0 | 0 | 0 | 264 | 5 | 0 | 0 |
| Probe | 256 | 0 | 0 | 29 | 48 | 1,016 | 866 |
| Bounded idle | 256 | 0 | 0 | 15 | 24 | 608 | 535 |
| Probe | 256 | 1 | 1 | 30 | 17 | 689 | 534 |
| Bounded idle | 256 | 1 | 1 | 2 | 0 | 44 | 92 |
| Probe | 512 | 3 | 1 | 24 | 45 | 404 | 346 |
| Bounded idle | 512 | 3 | 1 | 0 | 0 | 0 | 0 |

With warm inputs, the oracle is faster in 241 of 720 settings.
None of the stall-triggered policies launches a probe in those
settings. There can therefore be value in knowing panel width
even when this particular trigger never observes it.

In the 2,304-byte, four-row window staggered LTX-256 channel-pattern
fixture, the bounded-idle policy with the lightest cost completes
in 183 slots versus 173 for blind admission. First output stays at
slot 50. It discards two probes that finish before the next service
event, and commits three speculative writes for row 3. Row 1's
third panel issues at slot 50, while the blind schedule issues it
at slot 22. Capacity is feasible throughout. Using idle producer
slots for the probe did not assure preservation of later memory
service.

The independent checker constructs the same decisions tick by tick
by completing all live rows in FIFO order in a separate capacity
test. It verifies all 11,520 timelines under the declared service prices.
The replay studies modeled service and payload capacity under fixed
formats, copy placement, and arrivals. Probe frequency, codec
implementation, memory bank service and energy on an accelerator
remain separate evidence.

The [verification record](index.json) binds the source and retained records
to the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49740278774).
