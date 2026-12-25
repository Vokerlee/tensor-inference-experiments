# Can late control match early activation storage?

[Result](result.json) · [Compiler](../../../scripts/activation_replay.py) ·
[Independent searches](../../../scripts/check_activation_replay.py)

The [late group study](../2026-12-25-late-group-replay/README.md)
counts full records that can be revisited after a request. The
[scale study](../2026-12-25-activation-profile/README.md) considers
an approximate delayed response without revisits. Here a separate
live copy may be read at specified slots. The target is exact.
The question is whether changing the addresses after a request can
make the early record as small as if that request had been known.
All cases are generated finite contracts. No trained data are reused.

## One schedule for all storage cuts

Four records have births and later uses at the boundaries of three
ticks. Each may use any specified subset of the read ticks strictly
after its birth through its use. Each tick serves at most one read.
There are 22 possible individual contracts. Enumerate multisets of
four, treating permutations as equivalent. The compiler considers
private birth opportunities and shared replay slots in reverse time.
It reroutes earlier matches when adding another slot.

The control directly enumerates acquisition choices, rejects double
bookings and separately minimizes stored record count after each
boundary. A record is live from acquisition up to but excluding use.
Across 12,650 calendars and 133,025 legal assignments the one compiled
schedule for each calendar met all its separate minima. This tests
the schedule construction. It does not enumerate coded memory states
over successive cuts.

## A decoder that can adapt its next read

The input has n independent ternary records. Every ordered set of n−1
nonempty slot neighborhoods on these records with matching size n−1
is included, for n in {2,3}. Each slot reads one original record or
idles. One of R requests asks for a binary value from each record.
In order, the truth tables on inputs 0,1,2 are 001, 011 and 010.
With the request known early one retained bit is necessary and
sufficient. One record can be omitted from the reads and its answer
stored directly.

**Prediction.** One bit before the request still suffices precisely
when each subset S can reach at least (R−1)|S|/R distinct slots.
The compiler either constructs maximum assignments with disjoint
omissions or supplies a failing subset. A parity across omitted
answers recovers the answer of the requested omission from the others.

**Falsifier.** Any disagreement with a search that can mix all records
in one bit and select a fresh address from previous replies refutes
the prediction on that input. The search assigns input tuples to two
classes. It prunes only symmetric label exchange and infeasible partial
classes. Any program serving a class also serves its subsets. For a
fixed class and request, stop when the required answer is constant.
Otherwise try skipping the next slot or any eligible read with a
separate continuation for every possible reply. This checks exact
existence without requiring a parity code or an address assignment
independent of the stored bit. Successful cases can stop at one witness.

| Records | Requests | Minimum attained | One bit impossible |
|---:|---:|---:|---:|
| 2 | 2 | 1 | 2 |
| 2 | 3 | 0 | 3 |
| 3 | 2 | 25 | 21 |
| 3 | 3 | 13 | 33 |

All 98 decisions agreed. Every returned positive program also
reconstructed its omitted values on all inputs. Replacing two distinct
requests by identical ones breaks necessity. If only record zero is
readable, store the common answer of record one. The slot condition
fails but the search correctly finds one bit sufficient.

## Requantization after a broadcast

A byte x and a broadcast r in 0 through 16 produce the four-bit value
floor((x+r)/17). The checker verifies the nibble implementation at all
4,352 scalar pairs. Each request gives 16 levels. All requests together
distinguish 256 inputs. At each input the 17 response classes containing
it are distinct. These are exact answers at the quantized boundary.

For 17 packets and 16 slots, slot j can read j or j+1, numbered from
zero. Both the general compiler and a direct streaming implementation
recover one missing answer per request. The latter reads j before
position r and j+1 thereafter. Checks use 256 vectors with entry j equal
to (seed + 37j) modulo 256 under all 17 requests. Every deletion of one
of the 32 edges failed the compiler condition. This part tests the
construction and condition, not an exhaustive search over byte encoders.

## Reproduction and limits

Use Python 3.12.16 with the standard library from the
[checked source tree](https://github.com/Vokerlee/tensor-inference-experiments/tree/b098d8555fc078ccc29039fb7139d01b22034993).
The [hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51830345107)
used the same tree. No random choices or model files are required.

```sh
python3 -B scripts/check_activation_replay.py --output result.json
cmp result.json reports/statistics/2026-12-25-activation-replay/result.json
```

The cost is retained state and eligible reads. A paid raw source,
processing both numerical views of a replay, request routing, reorder
space and output timing remain device obligations. There is no cycle
measurement, end-to-end accuracy test or independent workload validation.
Revisit the equality test for a new receiver only after checking its
response classes, packet support and availability of the raw addresses.
