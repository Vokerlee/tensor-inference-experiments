# Streaming the early FC2 input makes exact late retention feasible

The [reversible retention comparison](../2026-12-20-gradient-reversible-retention)
found that the BF16 payload plus its directory can fit while the
raw group and its packed destination exceed 58,584 B during conversion.
This experiment changes when a physical raw packet lands and when
it can retire. It keeps the same nine 48-row ConvNeXt cohorts, exact
BF16 operands, arbitrary late reader and independent derived GRN block.

## Producer and consumer contract

After the GRN statistic is ready, one K128 slice of two rows lands
in each 512-byte input slot. The early FC2 reads the exact slice.
The retention encoder then writes it into an eight-row slab for the
same feature panel, finishing the slab over four separate arrivals.
The decoder uses the same length records and verifies a bit-exact
round trip. Late BF16 panels are assembled at the original token
positions, including zeros for the 80 unused positions of the
K128 gradient input. They use the same gradient matrix sequence.

The model compares two static early issue orders. K-major holds
one RHS tile while all 48 rows consume it and revisits each row
for the next K128. Every row still reduces in ascending K order.
It writes and rereads the FP32 partial between K blocks.
Row-major completes all six K blocks for the two current rows
before moving on. As an optimistic control their two FP32 partials
stay in the active array context, while RHS programming repeats
for each row pair. Both use the same single matrix and the same
two local staging budgets. Two-slot ingress retires source storage
in prefix order before reuse. This trace assumes the post-statistic
GRN producer can emit the chosen feature order without materializing
a second normalized tensor. It does not show that a native runtime
already schedules that traversal.

## Charged calendar and live storage

The calendar includes raw landing, the common GRN epilogue,
arguments, weight programming, matrix issue, BF16 reads for
encoding, exponent encoding and slab writes. It charges two
128-lane passes for a compressed packet's encode, and one pass for
decode. The packed reader fetches each aligned slab transaction
once, reserves one encoded and one decoded scratch packet, and
reuses that scratch only after the argument assembly consumes it.
The late gradient matrix, padding, programming and result returns
are common across routes. Precedence and exclusive port occupancy
are audited. Encoder search, physical bank conflicts, time until a
gradient becomes available and computation before the GRN statistic
are outside the model.

The result SRAM charges K-major for 122,880 B of FP32 partial writes
and the same volume of partial reads. These fit alongside the
modeled gradient result space within 2 MiB. The declared 58,584 B
activation arena is separate from argument and result SRAMs.
K-major programs six early RHS blocks, while row-major programs
144. The late gradient programs one block in both cases.

For raw BF16, each candidate places the spilled prefix, suffix or
interleaved packet positions statically and uses the same ingress
slots and ports. It can stage from backing into the final late
argument positions. Both one-slot and two-slot layouts compete,
with the same three dispatch priorities for each calendar.
The count of spilled packets can change to preserve the same
capacity limit. Packed comparisons fetch no backing activation.

## Results

The best legal mode at each rate is K-major with two slots.
All nine primary cohorts and the second block produce the same
model times and activation peaks under the declared assumptions.

| Backing B/tick | Packed exact, model ticks | Raw exact with backing, model ticks |
|---:|---:|---:|
| 4 | 10,860 | 12,268 |
| 8 | 10,860 | 8,518 |
| 16 | 10,860 | 7,622 |
| 32 | 10,860 | 7,190 |

The packed layout settles at 56,608 B and peaks at 57,664 B,
which leaves 920 B in the arena. The compared raw plans peak
at 58,368 B and spill 30 packets, requiring a 15,360 B write and
read. At 4 B/tick the packed calendar uses 1,408 fewer ticks
(11.48%). Raw is faster at 8 B/tick and above. The sign of the
timing effect changes between those tested rates. Without backing,
raw exact retention requires at least 73,728 B; the packed plan
still fits. The capacity point depends on the specified producer
order and a separate allowance for FP32 state.

For the packed layout with two slots, row-major takes 40,706 model
ticks, with 144 early programming operations instead of six.
A memory fit alone therefore does not select the early order.
K-major is a compiler choice exchanging one longer-lived FP32
state for fewer programming operations and a smaller live raw
group. These are feasible calendars within the audited model,
with no device timing or measured end-to-end training speedup.

## Reproduction

[Result](result.json) records the source identities, all candidate
calendars, capacities, transfer bytes and service bounds.
[Hosted run 50562314718](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50562314718)
uses source archived at `snapshot/gradient-streamed-landing-20261220`.

```sh
python scripts/gradient_streamed_landing.py --output /tmp/gradient-streamed-landing.json
```
