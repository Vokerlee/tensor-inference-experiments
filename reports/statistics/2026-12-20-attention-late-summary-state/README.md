# A late attention reader can require a function instead of a tensor

The [exact-sibling comparison](../2026-12-20-attention-receiver-contract/README.md)
had separate contracts for a known mass and an unknown late
literal support. This experiment retains state for three
different requests disclosed after the P/V deadline. The
request can ask for an even or odd K64 mass, the mass of
any one K64 block, or the original FP32 values of one parity
support. Only the last contract requires individual values.
The [protocol](protocol.md) fixes the distinction and adds
an independent reader of literal even blocks.

## Numerical and physical contracts

Use 48 archived attention rows from 12 heads. Keep the P/V
relative error allowance of 1/64 and independently check
each proposed common mask for all four queries of its head.
No format is selected with a realized late request. Use the
original static and realized-error masks from the
[paid mass calendar](../2026-12-20-attention-mass-calendar/README.md),
plus literal wide. Selection is retrospective within that
finite menu. The proof of an exact summary sums the input
FP32 probabilities on the archive's public dyadic lattice.
This is the declared receiving operation. It does not
replace a native reduction in some other arithmetic.

Two 64-bit counters for parity occupy one 32 B-aligned
slot. Arbitrary K64 mass uses one counter per block. Model
two P/V windows, a shared serialized link and resident V.
An exact counter pass costs one or four modeled lane passes.
A held source counter can send one answer after disclosure.
A proactive sidecar leaves a live copy on each side during
transfer. The wide destination control can accumulate exact
summary fields from its original windows and then retire
the literal data. Charge early P/V and late reply deadlines
against the full-row reference. The small-state capacity
applies to extra late retention. Common scores and window
reservations are still present.

## What survives after the early product

| Declared late request | Short rows | Long rows |
| --- | ---: | ---: |
| Either parity mass | 32 B | 32 B |
| Mass of any one K64 block | 64 B | 160 B |
| Original elements of either parity, literal packets | 1,280 B | 4,352 B |

All 12 heads qualify under a 128 B late-state cap for the
parity-mass contract at both port rates and both costs.
Only the six short heads qualify under that cap when the
index of any K64 block can be requested. The literal
requirement refers to fixed padded packet inventory;
compressed original data could use another representation.

The strongest tested wide summary route already achieves
the 32 B footprint. Quantization can still change early
service. At 32 B/tick, the timing-oriented finite menu
improves P/V on 44 of 48 isolated rows against the best
wide summary schedule with one pass, and on 40 with four
passes. At 128 B/tick and four passes the timing choice
ties wide in every row. The compact exact state and the
speed benefit of lossy P/V are separate decisions.

## An independent exact reader changes the reservation

Add a sibling that always needs every original even K64
block. Keep the parity-mass request unchanged. The new
static menu forces those P/V blocks wide and checks the
revised masks again. Literal retention is 768 B or 2,304 B
in the two recorded row sizes. With the summary, the two
reserved totals are 800 B and 2,336 B. At these capacities,
direct placement into the persistent destination satisfies
both deadlines for all 12 heads with the wide P/V summary
route at both port rates. The transport writes each known
exact block once and the receiver can use those addresses
directly.

The copy comparison lands the packet in its ordinary
window, then moves the exact even blocks to persistent
memory. Charge a read and write at 128 B/tick, keeping
the old window live through the transfer and serializing
subsequent consumer use of the same local resource. With
that cost the same finite menu qualifies zero heads at
either port rate under both deadlines. Exact delivery
requirements decide which data must survive. The address
to which those data are first written can still decide
whether the placement is useful.

In seven heads there is a constructed two-position swap
within a narrowed block with identical decoded values and
exact block and parity totals. The original and swapped
row both satisfy the independently checked 1/64 P/V
allowance of that mask. Their individual exact values
differ. The compact states therefore cannot also provide
arbitrary original elements under this contract. This
checks the specified representation, without ruling out a
lossless retained record with additional information.

## Reproduction

[The summary sweep](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50640451212)
produced [summary.json](summary.json) at
`snapshot/attention-late-summary-state-20261220`.
[The joint-reader run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50640619164)
produced [joint.json](joint.json) at
`snapshot/attention-late-summary-joint-20261220`.
[The priced placement comparison](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50640760920)
produced [physical.json](physical.json) at
`snapshot/attention-late-summary-physical-20261220`.

```sh
python3 scripts/attention_late_summary_state.py --output /tmp/attention-summary.json
python3 scripts/attention_late_summary_state.py --joint --physical --output /tmp/attention-summary-physical.json
```
