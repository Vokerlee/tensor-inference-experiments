# Can arbitrary dialogue beat an early transfer and one response?

[Memory group](../../guide/topics/memory.md) · [Earlier information versus storage comparison](../2026-12-24-result-credit-information/README.md)

## Result

[The prediction](https://github.com/Vokerlee/tensor-inference-experiments/pull/4884)
was an exact maximum residual class size for independent common and private
fields, and a failure of request-first optimality on a row or column broadcast.

The two calculations agree on all **96** interface and deadline pairs. The
protocol search considered 17208 nonempty support subsets with multiplicity
across those pairs. These are exhaustive finite coding problems. There are
no model samples, timing measurements or learned parameters.

## What was compared

A result contains one common field and a private field for each possible
request. The answer is the common field and the requested private field.
Before the request, an arbitrary early message can leave a subset of the
source words unresolved. We ask for the largest such subset on which the
remaining protocol fits a given number of serialized packets.

Use all nondecreasing private field widths of one or more bits, one to
three choices, and zero to two common bits, with at most three source
bits in total. Forward and reverse packet sizes in bits are (1,1),
(2,1) and (1,2). Deadlines range from zero to the time for sending every
source bit. This gives 30 interfaces.

- The protocol oracle uses the full table of answers. A leaf succeeds
  when each possible request has a constant answer on the surviving
  source words. Otherwise try every partition of those words or of the
  remaining requests into at most one packet alphabet of children.
  Either side can speak next. Each child may use a different continuation.
  Sending a constant packet cannot improve feasibility.
- The prediction first assigns a group of requests to each reverse
  codeword. A terminal group uses the remaining packets for its common
  and private fields. At a branching node subtract each child's total
  private width from its capacity. Combine deficits by summing negative
  differences, or take the smallest difference if all are nonnegative.
  Add the parent's total private width. Maximize over partitions and the
  option of sending a direct response. This calculation never inspects
  source subsets.

The [archive](result.json) gives the number of feasible subsets at every
size. Only the **maximum** is predicted. An arbitrary subset of that
cardinality need not work.

## A dependence that changes who should speak first

Form a binary 4 by 4 array by broadcasting one four-bit word by rows or
by columns. There are 30 different arrays. The receiver requests one
position. For every one of the 65535 nonempty groups of positions,
the number of distinct joint answers exceeds the group size. The
archive gives the minimum at each size.

If the receiver sends a prefix identifying a group, and the sender then
answers with no further interaction, each group needs at least that many
leaves. Summing over the groups requires more than 16 leaves. Five bits
suffice by sending the position and its bit. Sending the orientation
first, then a two-bit index, then the answer costs four bits. Constant
arrays can use either orientation.

Three bits cannot suffice. With no remaining message a fixed request set
has at most one distinguishable answer vector. With one more binary
message, the number can grow by at most the larger of twice its old
bound (sender splits) and its square (receiver splits). The successive
bounds are 1, 2, 4 and 16, below 30. This is a counterexample to
dropping the independent-source hypothesis.

## Reproduction and limits

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51556462428)
used the [independent oracle and capacity calculation](../../../scripts/check_request_capacity.py)
with the [pinned standard-library environment](../../../.github/workflows/request-capacity.yml).
SHA-256 of the JSON is
`10869b6622f26e0faa29d08377f0668da1c500cb1dbb207411fc454c845b2b24`.

This checks the finite cases, not the proof for arbitrary widths. The
broadcast case changes which arrays are legal. It describes no measured
frequency. The cost of learning the orientation and the time when a
request is available require separate accounting in a hardware model.
