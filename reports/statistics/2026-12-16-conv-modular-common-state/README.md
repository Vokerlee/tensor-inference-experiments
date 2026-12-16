# Reversible modular preparation for a deferred convolution lowering

A late receiving-side decision can choose between implicit im2col
and Winograd after source acquisition. This experiment evaluates a
common, exact partial representation for the two paths under a
declared signed-integer lattice. It uses spatial sizes and resource
settings from the [late receiver study](../2026-12-16-conv-late-side-input)
and the existing [low-bit tile arithmetic](../2026-12-16-lowbit-convolution-vector-contract).

## Exact preparation

For signed B-bit codes a and c, keep c and the wrapped difference
u = (a - c) mod 2^B. Direct reconstruction recovers a by modular
addition. Winograd recovers a - c by restoring the carry of the
unsigned sum of u and the biased anchor c + 2^(B-1). The opposite
outer difference uses the corresponding borrow. All original
spatial values and the exact vertical transform can then be
recovered. Each path applies its original quantization afterwards.

A direct sign extension of the stored residue gives the wrong
difference for 16,384 of the 65,536 pairs at B=8. For example,
a=-128 and c=1 yield u=127 and exact difference -129. The two
interior Winograd residues alone also have two preimages per
reachable tuple. Storing one interior sign bit resolves that
ambiguity. The tested implementation retains both source anchors
and postpones computing the two interior transform coordinates.

The baked input contract is a common signed lattice, with source
value represented by its integer code times a fixed dyadic scale.
The test checks 65,872 exhaustive code pairs, 368 integer tiles
including range stress and the earlier periodic source, and both
fixed INT4 and E2M1 rounding placements on every tile. The
independent check uses a dense matrix transform and rejects three
modified records.

## Preparation cut and storage ownership

A resident-source control keeps a common patch backing available
for overlapping windows. It can store just the additional
differences, reuses source anchors and can deduplicate equal
vertical differences across horizontal tiles. A captured-tile
control considers an independent tile-local state that may replace
its own raw copy with the reversible carrier. It does not claim
that this releases the overlapping common backing memory upstream.

For the 6×6, C64, B8 case with four group additions and sixteen
carry checks per modeled slot, examples are:

| State and ownership | State bytes | Work before selection | Direct work after | Winograd work after |
| --- | ---: | ---: | ---: | ---: |
| Shared raw source | 2,304 | 0 | 0 | 64 |
| Shared raw source plus wrapped differences | 3,840 | 12 | 0 | 52 |
| Shared raw source plus exact differences | 5,376 | 12 | 0 | 48 |
| Sealed raw tiles | 4,096 | 0 | 0 | 64 |
| Sealed modular replacement | 4,096 | 16 | 16 | 52 |
| Sealed exact replacement | 6,144 | 16 | 16 | 48 |

Slots in this table describe only the preparation arithmetic,
including carry/borrow checks and direct restoration. The modular
sealed representation uses the same bytes as that raw-tile
control and moves work ahead of the decision. A resident raw
source makes the matching side buffer dominate a separate
replacement: both keep the original backing, but the side buffer
shares anchors and outer differences, and direct needs no
restoration. This is a result under equal cache access conditions.

In 9,216 cut settings, a candidate was ranked by worst remaining
preparation work, then early work, then state bytes, subject to the
state budget. All 576 wrapped resident choices selected the side
buffer. All 576 wrapped sealed choices selected the replacement.
The other feasible choices used raw or exact differences.
Some archived condition fields repeat the same preparation-cut
inventory. The counts summarize the finite grid. No full issue
schedule, bank layout for the carrier, acquisition into a common
lattice, network accuracy, or energy estimate is credited.

The [hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49717233395)
retains exact transform outputs, all candidate inventories and the
audit in the [indexed archive](index.json).
