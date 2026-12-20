# A deferred exact request trades sender retention for shared-link service

The [receiver-contract comparison](../2026-12-20-attention-receiver-contract/README.md)
used a closed delivery cut. An unknown late choice between exact even and
odd K64 blocks forced transmission of both supports. This experiment
allows one paid reread from retained originals on the same link. The
P/V arithmetic, 1/64 receiver allowance, physical narrow runs, padded
256-byte FP32 blocks, and recorded 48 rows are unchanged.

## Frozen comparison

At the first phase, transmit the certified P/V view and any proactive
exact companions. The remaining narrow blocks stay exact at the sender
in 256-byte slots. Any wide or proactively copied block can serve the
later reader from destination memory. The even-or-odd request arrives
at a declared tick, after which only the realized exact tail needs to
cross the link. Retire the other tail. No additional reader needs the
original rows. Every compared policy has the same sender and destination
opportunities, and the wide witness remains legal at every capacity.

Round the total first-phase transfer up to ticks of 256 B service.
The link then offers the realized exact tail one tick per block. The
tail cannot begin before both the request availability and the end
of first-phase service. For a nonempty tail, charge zero or one tick
of additional request service. At a fixed first-phase cost and reveal
tick, the worst case is the larger of the two tail counts. A policy
may send exact companions proactively for any number of selected
blocks of either parity. Its sender reservation is the sum of the
two remaining counts times 256 B. Moving an exact block early
spends another first-phase tick and frees one such sender slot.
Wide data already sent are not charged a second time.

The first-phase and deadline coordinates are link-relative. The
fixed all-wide deadline for each row is its count of wide packets.
The model tests request readiness up to eight ticks before that
deadline, with a zero-tick floor. It includes no matrix timing,
encoder cost, control traffic beyond the stated request cost, or
bank arbitration. It assumes the full destination exact payload can
remain accessible until the late reader. It measures the sender
reservation at the cut, not the peak of an upstream producer that
must overlap multiple rows. Transferring a retained block earlier
changes where those exact data live.

Compare the prior common mask per head and the prior causal mask,
each with all-wide fallback and best admissible proactive copies.
The fallback selection uses the declared readiness profile, not
the outcome of the late request. On query 0 of every head also search
all legal masks to provide a stronger per-row ceiling. Minimize the
worst completion of the two tails at each sender budget. Recheck
each chosen mask against its original signed prefix enclosure and
independently reconstructed P/V output.

## An exclusion before observing numerical data

Let (W) be the number of wide blocks, (k>0) the count of
narrow blocks, and (h) the count of originals still held at
the sender after proactive copies. The first phase incurs at
least

[
W-h+lceil k/4ceil+1
]

ticks. The narrow runs each contain at most four blocks and
their nonzero scale traffic takes at least one additional tick
under the aggregate link convention. The larger of the two late
tails contains at least (lceil h/2ceil) blocks. For a one-tick
request and nonempty tail, the elapsed time is therefore at least
(W+lceil k/4ceil-lfloor h/2floor+2), even with early
knowledge of when the request becomes available.

Since (kge h), a strict improvement first becomes possible
when (h=12), or 3,072 B. Even then the request needs to be
available at least eight ticks before the wide deadline.
The bound relaxes scale constraints, numerical constraints, the
true parity balance, and the segmentation of runs. A zero-tail
plan sends every exact block proactively and cannot win on this
link. This test excludes all smaller sender allocations and all
later requests in the declared one-tick model without building
a schedule or inspecting the values. The one-tick case is also
optimistic for any implementation whose request consumes more.

## Results

The previous common mask and causal mask have zero strict wins
out of 48 rows at any tested budget or request lead once the
one-tick request is charged. The exhaustive query-0 search
recovers a one-tick gain on four of its twelve rows for the
eight-tick lead and a 16-slot sender budget. The winning paths
retain 12 slots. The 4- and 8-slot budgets and the four-tick lead
exclude these wins. This finds a narrow opportunity for a
transport-aware mask while ruling out a gain for the two
previous policies at that price.

For each head with a winning query-0 plan, the follow-up freezes
its mask and its parity split between proactive copies and
deferred work. It checks the other three rows from the same head
against the same signed numerical restrictions. No other mask
is tried on a failed transfer. A successful replay of a held row
is evidence about that archived row, with the original capture
and late-branch fixture unchanged.

Six of the twelve held rows reached by these frozen masks pass the
certificate and preserve a 16-tick completion against 17 for
wide. The other six fail at least one signed window certificate,
so the experiment assigns them zero gain. A failed enclosure test
does not measure the actual product error. The four source rows
and the six certified follow-up rows spend the same 3,072 B
sender reservation and have a one-tick margin. Any additional
serialized work of one tick on these winning paths erases it.

The transfer therefore gives a prescheduling exclusion with a
small, reproducible conditional opportunity. An implementation
would need evidence that the actual reader is ready sufficiently
early, that the sender can keep the live exact words, and that
the required certificate and request can be paid within the same
calendar. Arrival information still refers to these constructed
late requests over post-softmax values.

## Reproduction

[The first run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50567567056)
evaluates the two request prices and the fixed masks plus the query-0
optimum. [The follow-up](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50567674459)
also tests frozen-mask transfer and produced [result.json](result.json)
from the [input snapshot](https://github.com/Vokerlee/tensor-inference-experiments/tree/snapshot/attention-deferred-exact-20261220).

```sh
python3 scripts/compare_attention_deferred_exact.py --output /tmp/attention-deferred-exact.json
```
