# When must the first activation cell be available?

[Full checks](prefixes.json) · [Compiler](../../../scripts/activation_replay.py) ·
[Direct comparison](../../../scripts/check_activation_prefix_storage.py)

The [activation replay check](../2026-12-25-activation-replay/README.md)
established a boundary record and separately tested a schedule for
known responses. It left open when cells have to become available
as a tensor arrives. Here the producer gets one visit per packet.
No backing read can occur before the shared request. After it, each
slot can read one original from a prescribed neighborhood.

## Prediction and falsifier

Fix n packets, R possible requests and a maximum matching of size a.
We target exactly k = n − a retained cells of one response label each
at the end. Consider maximum read assignments with pairwise disjoint
omissions. Give each packet R−1 mandatory copies. Slots have R copies.
Then offer one more copy of each packet in producer order, augmenting
without losing any previous acceptance. If D optional copies have been
rejected by a prefix, the predicted occupancy there is ceil(D/R).
The prediction requires **one** plan to attain the separate minima
at every prefix. A merger that only matches the final size can fail it.

The compiler adds an auxiliary slot for each R consecutive omitted
packets in production order. Recoloring makes each such group contribute
one omission per request. The encoder can combine those labels in one
cell. This construction presupposes enough service to accumulate and
decode the groups.

## Search with no matching algorithm

Use every multiset of nonempty interval neighborhoods for each geometry
below. Birth order visits even packet indices, then odd indices, counting
from zero. Enumerate address choices directly. The table excludes the
4,015 calendar and request-count pairs without full slot rank, as those
change the targeted k. For each of the others form all possible omitted
sets, then all disjoint families of R such sets. Request permutations
and renaming cells do not affect occupancy. Hold one row of omissions
fixed and permute the others to try every grouping. A cell becomes
live at its first contribution and remains live through the last input.

| Packets | Slots | Requests | Attained | Impossible | Families with pairings |
|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 2 | 10 | 41 | 48 |
| 5 | 3 | 2 | 203 | 386 | 2,764 |
| 6 | 3 | 2 | 235 | 1,390 | 9,132 |
| 6 | 4 | 2 | 3,888 | 4,851 | 127,684 |
| 6 | 4 | 3 | 1,156 | 7,583 | 50,580 |

The direct search considered 190,208 choices of omitted sets and
groupings. In all 5,492 successful cases one compiled program attained
the pointwise minima. Each had another choice with larger total
occupancy summed over prefixes. For the other 14,251 cases the
compiler returned a packet subset with fewer than (R−1)/R as many
neighboring slots as packets. This checks assignment and grouping.
An impossibility for arbitrary early codes requires the mathematical
response-class argument. No device time or learned-model effect
is measured.

## A decision at fixed final size

Two banks allow adjacent pairs {0,1}, {1,2} and {3,4}, {4,5}.
Each pair names the alternatives at one slot. Two binary responses
on each ternary source have tables 001 and 011. Both views decode
the same two representatives 0 and 2, and their cells at each
representative differ. The exact answers were checked on all 729
inputs under both requests in the first order.

| Input order | Occupied cells after 0 through 6 inputs |
|---|---|
| 0 1 2 3 4 5 | 0 0 1 1 1 2 2 |
| 0 3 4 1 2 5 | 0 0 0 1 1 2 2 |

If another operation keeps both cells through the second production,
only the interleaved order fits these two schedules, provided one
cell is free after the third and two after the fifth. Compare an
alternative producer layout before attributing this to extra memory.

## Packed execution of the 17-row case

The [byte interface](../../../scripts/activation_link.py) runs the
compiled plan on 17 rows of 128 unsigned bytes. Offset r is one
of 0 through 16. The reference per lane is floor((x + r) / 17).
An early group identifier is r modulo the number of groups.
The full offset becomes available for conversion at replay.
Slot j may read only row j or j + 1. Both implementations deliver
16 immediately converted rows and then the missing row, in the
order known from the program.

The remote decoder starts with one 64-byte record. Each of the 16
replies contains 64 bytes of packed values. A row marked for another
offset also carries 16 bytes of correction flags. Each lane changes by
at most one in a direction known from the offsets. Alternatively the
source updates its record as it reads. This requires a final link slot
for the recovered row, with no additional read.

| Early bits | Arrivals with no free cell | Addresses selectable late | Largest remote payload, bytes |
|---:|---:|---:|---:|
| 0 | 0 | 16 | 1,280 |
| 1 | 8 | 8 | 1,152 |
| 2 | 12 | 4 | 1,088 |
| 3 | 14 | 2 | 1,056 |
| 4 | 15 | 1 | 1,040 |
| 5 | 16 | 0 | 1,024 |

The [integration test](../../../tests/test_activation_link.py) counts
the replies and verifies the output position and every nibble against
independent scalar division. Two complementary input patterns cover
all byte levels in each row for each of the 17 offsets. Each program
also rejects one extra blocked arrival and, where possible, one
fewer address selectable late. The local variant always sends 1,088
bytes including its last transmission. The remote payload excludes
its initial record. Both require the original 2,176 bytes to survive.
Their link traffic alone cannot rank the complete designs.

[Hosted check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51835097554)
with Python 3.12.16 and the standard library. Reproduce with
`python3 -B tests/test_activation_link.py`. These are functional
checks of a particular constructed schedule. They establish neither
optimality over other programs nor a speedup.

## Reproduction

Use Python 3.12.16 with the standard library from the
[checked tree](https://github.com/Vokerlee/tensor-inference-experiments/tree/a9063ff37023355b13bef7b16f9b81a3003f9554).
The [hosted check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51832730995)
also preserved the earlier replay results.

```sh
python3 -B scripts/check_activation_prefix_storage.py --output prefixes.json
cmp prefixes.json reports/statistics/2026-12-25-activation-prefix-storage/prefixes.json
```

The test concerns a conditional storage target for a fixed copy and
read interface. Reopen for a changed service model, dependent inputs
or a consumer that cannot accept the recovered rows in the offered order.
