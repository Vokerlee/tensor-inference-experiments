# A fixed decision boundary for a convolution and its late vector join

The [signed vector join](../2026-12-16-conv-vector-join)
found a tighter error bound on some four-tile convolution streams.
Its timing stopped before paying for the new observation and the
late vector join. This replay checks whether that bound changes
a feasible physical plan after paying for both.

## Frozen menu and legal execution

The archived SANA/LTX activation patches, synthetic filters,
im2col and Winograd INT8 prefix menus and tolerance 1/64 are
unchanged. Four ReLU tile outputs enter a signed coordinatewise
sum, which feeds a final ReLU. Trial signs are all positive or
alternating. The runtime rule uses the same conservative reference
scale and chooses the fastest permitted plan under this scale
and the selected output error bound. An oracle knows realized
receiving error and reference scale before any input work.
The diagnostic readout is not a native model layer.

A compile-time decision boundary specifies zero, one or two
early exact tiles. Their paths are fixed using only shape and
resource prices. Later tiles wait for the remaining scans.
The exact outputs already available contribute their known
signed terms to the receiver interval. An eager scan needs one
source slot and the input port. At most two 16 KiB slots are
available. When the scanned suffix is larger than two tiles,
the first retained source stays in one slot and the other slot
scans and releases the rest. The latter must be acquired again.
If the suffix fits both slots, its inputs are fetched once.
No charged scan time is refunded when the selected suffix stays
exact. Each policy records its actual source reads.

The vector join holds a 2,048 B running accumulator through its
last reader. The shared case reserves it within the existing
11,264 B result arena, leaving 9,216 B to the producers. This
excludes the 10,240 B Winograd producer reservation in that
layout. A separate 2,048 B region lets the Winograd producer
compete without increasing the number of input slots or ports.
Each received vector charges a two-slot read, an add and a
two-slot write on the ordered return/receiver schedule.
The final ReLU and store are included.

The bank-only estimate charges each scan its normal 16 input
slots and grants moment evaluation for free. A lighter charged
control adds 16 serial slots per scanned tile. A literal pass
over the 36 direct and 16 transformed 256-lane operands at
128 elements per slot adds 104. These are service assumptions.
They do not measure an implementation of the complete
certificate or selector.

## Controls

The all-wide reference chooses the fastest problem-legal static
sequence on the same buffers and return path. For each of the
six capture families with two cohorts, a stronger finite static
control chooses one common sequence made of the exact same
physical prefix masks, preparation and issue orders. It must
certify both cohorts. That control uses hindsight over the
finite family and gets no credit for a general deployment rule.
The adaptive comparison may also choose one boundary common to
both cohorts. This gives it the same finite-family hindsight
over policy structure, while its initial exact paths are fixed
before the remaining certificate values are used. Its scans,
rereads and selected suffix are paid separately in both histories.

The optional producer scheduling arguments preserve old behavior
when absent. The hosted check reproduces all 512 archived
producer-only witnesses, using their original plans and service
assumptions, before evaluating the new cut.

## Results

Counts are settings faster than the strongest applicable
static control. Each row has 32 settings across 16 cohorts and
two service profiles. The frozen policy uses two exact tiles,
then always scans the remaining two. The oracle can choose its
full route before ingress.

| Join state | Readout | Frozen bank-only | Frozen +16 slots/tile | Frozen +104 slots/tile | Oracle |
|---|---|---:|---:|---:|---:|
| Shared | Sum | 10 | 4 | 0 | 30 |
| Shared | Contrast | 2 | 0 | 0 | 30 |
| Separate | Sum | 2 | 0 | 0 | 32 |
| Separate | Contrast | 0 | 0 | 0 | 32 |

The four charged successes in the frozen policy occur in
single-cohort families against the all-wide control. The controls
with two cohorts give the more informative decision. In one
shared-memory, positive-filter LTX-256 setting hold the first
tile exact, scan the final three and acquire two of those tiles
again. This single fixed boundary beats the best common fixed
physical sequence in both cohorts under the light monitor price.

| LTX-256 positive cohort | Best common fixed | Paid scalar certificate | Paid signed coordinates | Paid terminal ReLU certificate |
|---|---:|---:|---:|---:|
| 0 | 540 | 543 | 519 | 519 |
| 1 | 540 | 541 | 535 | 535 |

The same two cohorts take 541 slots each with the two-exact-tile
boundary. That boundary eliminates the rereads and still loses
to the fixed 540-slot plan. At the one-tile boundary the signed
intervals change the useful suffix menu; the last ReLU tightening
does not improve it further. Neither the contrast readout nor
the separately reserved join keeps an advantage over the common
fixed control. With the literal pass over both operand views,
the receiver loses every tested setting even if the boundary can
be chosen with per-cohort hindsight. The oracle still has savings
in 30/32 or 32/32 settings depending on the reservation, so an
uncharged numerical optimum is insufficient to motivate a new
observer. The light-monitor pair is a conditional service
opportunity. A native implementation and an independent
bound on the monitor's cost would be needed to claim it.

## Reproduction

[Result](result.json) contains the fixed and adaptive schedules'
cuts, selected actions, reread counts and times.
[Hosted run 50564078892](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50564078892)
uses source archived at `snapshot/conv-protected-vector-join-20261220`.

```sh
python scripts/conv_protected_vector_join.py --output /tmp/conv-protected-vector-join.json
```
