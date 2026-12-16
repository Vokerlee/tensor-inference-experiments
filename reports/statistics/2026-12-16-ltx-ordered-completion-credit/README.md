# Ordered completion credit at a late vector receiver

A late RMS denominator keeps early numerators live until the row can
run through the affine and SiLU stages. This study replays the
[certified panel formats](../2026-12-16-ltx-silu-retention) and
[reservation baseline](../2026-12-16-ltx-late-vector-admission)
on the same LTX source rows at absolute post-SiLU RMS tolerance 1/32. The format
choices are identical between policies. A serial matrix producer can
issue any ready next panel among the admitted rows. The vector stage
consumes complete rows in entry order and releases their storage
when it finishes.

The baseline reserves all 1,792 possible early-payload bytes at
admission and refunds unused bytes as each format becomes known.
The alternative admits rows within a bounded metadata window and
checks each proposed write assuming its widest possible payload.
For capacity C and active FIFO row i, let S_i be the bytes already
stored and R_i the remaining widest payload. The safety check is
R_i + sum of S_j for j >= i <= C for every active row. It preserves
a completion schedule that finishes and releases rows in order.
The test accounts for the bytes of younger rows that would still
be live when row i completes. It uses no realized payload length
before issuing the panel.

## Results

The grid comprises 120 eight-row cohorts, capacities 1,792, 2,304
and 2,816 bytes, windows of two and four admitted rows, two
input-readiness profiles and two codec costs. These repeated
settings use captured LTX numerators and imposed affine fixtures.
The readiness profiles and compute/codec service times are declared
model inputs.

| Input readiness | Settings | Ordered credit faster | Slower | Higher peak live payload |
| --- | ---: | ---: | ---: | ---: |
| Warm | 1,440 | 1,196 | 0 | 1,289 |
| Staggered | 1,440 | 1,272 | 0 | 1,290 |

At 2,304 bytes with a two-row window and one extra service slot per
encoded or decoded compressed panel, the first identity-fixture
cohort from LTX-128 call 0 finishes in 143 modeled slots with
ordered credit and 248 with reservations. First output arrives at
slot 31 under both policies. Ordered credit retains up to 1,806
bytes of delayed payload versus 903 with reservations. That peak
counts stored numerators and excludes unused reserved capacity.

An independent tick-based checker replays every issue and release
by explicit FIFO completion. It also checks the inequality against
6,561 exhaustive finite capacity and row-state controls.
The comparison establishes capacity feasibility and the listed
service outcomes for these policies and traces. Queue metadata,
the guard's implementation cost, task accuracy, physical timing
and energy require separate evidence.

The [verification record](index.json) binds the source and retained records
to the [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49736335172).
