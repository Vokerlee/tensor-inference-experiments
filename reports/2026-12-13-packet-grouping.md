# Grouping phase can preserve or amplify a resource discrepancy

The fixed finite protocol passed eight tests and an independent exhaustive audit.
It establishes a useful distinction in a declared model: divergent packet
boundaries can have the same total payload count, while one changed eligibility
option can alter the entire remaining count under a different greedy policy.
An existing full-lookahead optimal planner is a strong control that removes the
prescribed amplification. This is not a fundamental impossibility result.

Canonical source: `d7686fa9deaa4bbdb24269af47a39261af27d57e`, tag
`research/packet-grouping-source-20261213`.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49063172556).
[Full tables, source hashes and log](statistics/2026-12-13-packet-grouping/README.md).

## Explicit logical and price contract

There are N ordered logical units. Every start permits a one-unit packet, and
the input field lists which longer fitting packets are eligible. The greedy
policy chooses the largest eligible packet at its current boundary. Every packet
initially has the same price P=1 for count comparisons. A second planner computes
the full-lookahead minimum packet count; a panel control restricts that planner
to public panels of four units.

For one application, a unit is 128 LHS coordinates. A native BF16 packet consumes
one unit and an FP8 packet two, both with 256 bytes of LHS array-input payload.
Thus P=256 bytes transfers the count result to that named interface. This is
not total data movement, bandwidth, cycles or energy. A four-unit packet would
require a proposed capability such as a wider INT4 mode; it is not native support
already declared for the target system.

Eligibility is defined on a common logical clock at every possible start,
including starts skipped by an issued long packet. Observer acquisition and
updates cannot be omitted at those coordinates by silently switching to native
packet counters. Actual offset alignment, lookahead, buffering, conversion,
RHS staging and result accumulation remain separate obligations. An eligibility
field is not automatically a sound neural accuracy certificate.

## Complete checked domains

| Check | Complete prescribed scope |
|---|---|
| One/two-unit fields | 4,096 fields, N=0..12, all fitting two-unit option masks |
| Joint binary comparison | 87,382 ordered pairs, N=0..9, full row digest and slack histogram |
| Binary option edits | 40,962 directed one-option flips, N=0..12 |
| One/two/four-unit fields | 1,368 fields, N=0..7, independent fitting two/four-unit options |
| Optimal-value mixed edits | 12,746 directed one-option flips |
| Prescribed negative families | Both families at every m=1..32, complete choices and plans |
| Evidence corruption | Four expected independent-audit rejections |

Every field retains its greedy and optimal plans, counts and all suffix values.
The auditor imports neither producer nor planner. It checks every small suffix
optimum by enumerating all feasible tilings. Longer negative families are checked
by exact suffix recurrences and feasible plans meeting the elementary
maximum-length lower bound. No selected numerical samples replace these domains.

## Two formats: a value certificate without trace equality

Two-unit packets correspond to nonoverlapping eligible edges on a path. Taking
the leftmost such edge is the standard equal-length interval-scheduling optimum.
If the maximum number of two-unit packets is m, the complete tiling uses N-m
packets. Changing one eligible edge changes that optimum by at most one.
All joint and edit cases satisfy the corresponding count/Hamming bound.

With N=2m+1 and all two-unit starts eligible, removing only the first option
shifts the selected two-unit starts from even to odd indices throughout.
Both paths still have m+1 packets. Therefore requiring exact boundary or parser
phase agreement would be unnecessarily strong for this constant-price total.

The previous scalar observer-potential bound can potentially feed this result:
if a common threshold produces eligibility labels, the number of differing labels
is at most the number of differing observer stages. The HAND transfer then
bounds expected absolute payload discrepancy without requiring issued packet
traces to match. It retains all fixed-grid, input-error, fresh-randomness and
common-logical-clock premises. This protocol does not re-execute that probability
campaign or validate a mode-dependent observer.

## Two distinct failure mechanisms and their controls

First change the observable: let a packet starting at an even index cost 1 and
at an odd index cost 2. In the same shifted-phase family the two greedy charges
are m+1 and 2m+1. A single option difference now gives discrepancy m despite
uniformly bounded common prices. This artificial price example refutes transfer
to arbitrary setup/cache/metadata scores; the actual fixed feeder payload remains
constant. Such hardware prices were not measured.

Next retain constant packet price and add a third length. For N=4m+1, the
prescribed options allow length two at starts 0 modulo four and length four at
starts 1 modulo four. Removing only the length-two option at start zero changes
longest-greedy packet counts from 3m+1 to m+1. The count gap is 2m. This family
uses explicitly declared option fields; the run does not derive them from a
native range/quantization predicate or prove prevalence in a trained network.

The full-lookahead optimal planner uses m+1 packets in BOTH fields, attaining
the maximum-length lower bound. Thus the failure concerns the greedy policy.
The known planner's optimal value also satisfies a local-repair bound: removing
one length-l interval can replace it by l always-legal unit packets, costing at
most l-1 extra packets. Every prescribed mixed-field edit passed this check.

Four-unit public panels instead produce 3m+1 and 3m+2 packets: they bound the
effect of the changed initial option but lose cross-panel opportunities. Relative
to full lookahead, the original field pays 2m additional packets. A synchronization
barrier can therefore improve stability and worsen resource cost simultaneously.
No choice is declared universally better from these examples.

## Scientific boundary and next discriminating question

Interval scheduling, full-lookahead dynamic programming, optimal-value local
repair and network packetization are existing tools. The useful domain question
is how to transfer numerical-observer guarantees to the actual grouping-policy
resource observable, with paid acquisition and complete state. A parser can be
resource-stable without phase synchronization; a richer greedy policy need not
inherit that property. This is supporting knowledge, not established PhD novelty.

A next native-source construction must derive sound eligible formats from
actual finite values, include nested precision options, preserve the declared
reference accuracy, and compare a cheap extra-lookahead control as well as DP.
It must also account for retained source and real grouping offsets. The current
generic option-field check does not satisfy those obligations by itself.

Hosted verification used Python 3.12.16 standard library only. Tests used 0.08
CPU / 1.33 wall seconds and 17,040 KiB maximum RSS; the producer used 0.72 CPU /
1.04 wall seconds and 35,960 KiB; the auditor used 0.82 CPU / 0.82 wall seconds
and 37,664 KiB. These are verification resources, not modeled hardware timing.
The complete six-file capsule is 64,692 bytes and full compressed log 72,582
bytes. No local numerical run, models, packages, engine change or pin update.
