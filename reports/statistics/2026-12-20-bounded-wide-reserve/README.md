# Reserve space before a record may widen

The [exact gradient replay](../2026-12-20-gradient-line-ownership/README.md)
and [physical feedback slots](../2026-12-20-feedback-slot-addressing/README.md)
each obtain a feasible narrow layout. The gradient archive has no
near-full assembly with a raw escape. The feedback replay knew the
wide mask before layout. Here both use a reservation before learning
the next record's size. The evidence distinguishes the cost of a late
larger record from producing a correct size or precision decision.

## ConvNeXt exact retention

Keep the same two BF16 ingress slots, 512 B transactions, sequential
cross-panel stream, two-line assembly and 58,584 B activation arena.
Force consecutive runs of records to use their original BF16 data
with the existing escape header. This retains exactly the same
weights and operands, and any selected timed run verifies decoding
every packet. No new activations or gradient requests are generated.

Enumerate every start for each run length from zero through twelve.
For each start, inspect every intermediate record and both limits:
the complete stream plus two ingress and two assembly lines, and the
largest previous tail plus the next framed record. Whole-line overhead
is counted even when it does not change the decoded sequence. The
raw path at 4 B/tick is the same archived static control. For timing,
replay the first position, the last position and the position with
largest admitted payload at each length when they fit. This checks
feasibility and timing on different sets of positions. The timing
samples do not bound every timed schedule in the enumerated set.

The follow-up gives the append state one carry byte in a scalar
register. A partly full line contains at most 511 bytes. An exact raw
record adds at most 514 bytes, including its length. Their sum fits
the two assembly lines and the carry byte. On the boundary case the
first two lines flush to the already reserved destination. Retaining
the final byte costs one vector-service tick before the next append.
This changes assembly feasibility alone. It leaves the global
payload reservation and its transfer inventory unchanged.

## SANA feedback

Keep the 512-row producer cohort, the two K8/K16 feedback boundaries
and the following LayerNorm-to-QKV graph. The compiled payload is
divided into 128-context groups. Fix a quota of wide records per group
and reserve whole lines for the maximum payload. The writer claims
aligned wide slots from the front and narrow half-slots from the back.
These addresses depend only on the flags seen so far. The late
reader follows the same logical order using the stored mask and two
running counters. It can use the existing counter logic only with
that traversal. Keep one assembly line and the original tag lines
in the result budget. The quota admits either balanced or consecutive
exceptions within a group.

One group has room for 40 wide records in the maximum tested
fitting reservation. An equal total of wide records can still be
inadmissible. For example, 41 records spread across groups fit the
quota, while 41 entering one group exceed it. The excess needs an
explicit spill or a different schedule. The reserve handles only
the specified local cap.

Evaluate the fixed padded issue calendar at its group reservation.
Price two result-service ticks per group for counter setup and allow
an extra parity tick if a smaller admissible group can leave an odd
half-slot. The no-extra-port schedule can allocate full time slots
even when an actual group uses fewer lines. Compare with the fastest
archived exact plan meeting the 900,000-tick first-QKV-tile deadline.
The numerical flag is supplied externally. The experiment neither
provides a prospective SANA accuracy certificate nor assumes a
native bound on the number or distribution of wide flags.

## Results

In ConvNeXt, two one-record runs and five two-record runs fit the
complete stream yet require 1,025 live assembly bytes. Carrying
one byte restores all of them. With the carry, every tested position
of one or two consecutive raw records fits. Three do not fit in
any of the nine original cohorts. All 142 placements of length
three fit in the held block. Four do not fit in any cohort. Thus
the portable reservation across these captures covers bursts up
to two. The limit at higher counts comes from the accumulated
payload. The timed feasible samples finish by 11,023 ticks, versus
12,268 ticks for exact global backing. The count here constrains
one injected burst in an otherwise fixed captured stream. It
provides no guarantee for arbitrary sequences of narrow records.

With 40 slots per SANA group, the model reserves 1,568,256 B
before the two-row bridge staging. This covers up to 1,440 wide
records when the group cap is respected. The padded schedule
produces the first QKV tile at tick 884,596 and finishes Q/K export
at tick 2,977,000. The exact plan at the same first-tile deadline
finishes at tick 3,020,680. With 41 wide records reserved in every
group, the address inventory exceeds SRAM. These are service
and allocation bounds conditional on a supplied width flag.
The count of wide contexts alone cannot establish that the schedule
is safe.

## Reproduction

Run `python3 scripts/replay_bounded_wide_reserve.py --output /tmp/bounded-wide-reserve.json`
with the pinned NumPy version. The [first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50586477894)
and [carry and quota run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50586624578)
agree on the overlapping admission counts and SANA calendars.
The final [result](result.json.gz) uses
`snapshot/bounded-wide-reserve-20261220`. Both tests use declared
service rates. They do not measure accelerator timing, energy or
native end-to-end accuracy.
