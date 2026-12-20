# In-place BF16-to-E4M3 handoff in an exact RMS receiver

The [native LTX SiLU control](../2026-12-20-ltx-native-silu-order/README.md)
found that one fixed E4M3 mask covers both receiver cuts and both
capture resolutions at the 1/32 RMS tolerance. The [range handoff
study](../2026-12-20-range-ownership-handoff/README.md) found that
changing which byte ranges remain owned can change placement.
This test keeps the LTX numerical choice fixed and prices the
difference between copying and reusing a BF16 source address.

## Byte identity and a late exact reader

Use the original authenticated BF16 row inputs and the same panel
scales and E4M3 rounding as the native comparison. The first and
last N128 panels stay BF16. For each of the six interior panels,
compare the written scale and all 128 codes against the original
carrier logic. Then unpack the in-place bytes and compare their
reconstructed values. The mask and exact input RMS are unchanged,
so this audit inherits the published native receiver comparison
for these captures. It neither fits a mask nor needs the weights.
The two resolutions share one source clip.

A controlled exact reader may need the raw words of an otherwise
narrow panel. Swapping two distinct BF16 words with the same E4M3
code in one captured panel preserves the scale, the full sequence
of packed codes and the exact sum of squares. An exact reader can
still distinguish the two source arrangements. The record includes
one such witness for each cohort. Keeping panel 6 raw provides a
conservative physical comparison for a declared exact reader,
with the remaining narrow panels unchanged. This is a declared
reader contract, not an observed new reader in the archived LTX
graph. The exact branch does not optimize other lossless carriers.

## Physical handoff and matched controls

Use contiguous 32 B transactions, a 256 B input panel, and a
160 B padded narrow output including its one-byte scale header.
The converter charges one input and one output scratch line,
plus scalar scale/packing state in registers. Walk input lines
forward and publish a complete output line only after its
source words are captured. Before each overwrite, verify that
the destination lies below the unread source boundary.

Compare disjoint atomic storage, disjoint range release, and
in-place range release. The disjoint range control may reuse
already read lines of other inputs. Each destination is still
disjoint from its own source panel. The in-place destination
is the prefix of its original input interval. All use the
same FIFO work, address alignment, two scratch lines and write
traffic. The checked lifetime search allows arbitrary aligned
bases with those constraints. A search limit is recorded as
unresolved. Capacity includes the scratch lines.

Raw panel landings are externally paced at 16, 24 or 32 ticks.
The model charges their input bytes on an independent ingress
path and uses a serial service envelope for local raw reads,
conversion and packed writes. Charge the receiver's reads,
unpacking and vector stages. Compare a local peak scan with
a producer that supplies the same statistic during input
landing. The latter requires a sideband reduction at ingress
rate and preserves the exact original sum of squares.
It removes one SRAM read pass in every placement candidate.

An additional favorable static producer route computes and
emits the packed panel directly from a buffered BF16 producer.
Its raw panel needs a 256 B producer window while the scan,
quantization and output transfer finish. That storage and its
service contract are required even if it is provided by an
existing register file. Quantized values and the later vector
receiver remain the same.

## Results

The byte comparison covers 320 rows, 1,920 narrow panels and
245,760 E4M3 codes. All reconstructed integers match. An
exact-reader ambiguity witness is present in each of the
four cohorts.

| Arrival gap | Peak scan | In-place address witness | Disjoint atomic witness | Disjoint range witness |
| ---: | --- | ---: | ---: | ---: |
| 16 | Local | 1,824 B | 2,080 B | 1,984 B |
| 24 | Local | 1,728 B | 1,888 B | 1,888 B |
| 32 | Local | 1,632 B | 1,792 B | 1,696 B |
| 16 | At ingress | 1,728 B | 1,888 B | 1,792 B |
| 24 | At ingress | 1,536 B | 1,536 B | 1,536 B |
| 32 | At ingress | 1,536 B | 1,536 B | 1,536 B |

The table shows feasible witnesses for the fixed calendar.
Search limits leave lower disjoint-range capacities unresolved
in several rows. For example, at gap 32 without an ingress
statistic, the in-place search excludes 1,536 B and finds a
1,632 B witness. The disjoint-range search is unresolved
from 1,536 to 1,664 B. The table therefore establishes a
positive storage comparison with the atomic control but
does not establish the minimum gap to the disjoint-range
control. At gap 24 with the ingress statistic, all placements
reach 1,536 B and finish in 334 modeled ticks. The ingress
statistic removes 1,536 B of local raw rereads for the row.
At gap 32 it produces the same 390-tick finish for all
placements. At gap 16, even the 1,632 B live-byte lower bound
with the ingress statistic exceeds 1,536 B.

The direct producer control needs 1,472 B of settled local
storage and 256 B held separately during quantization. It can
match the ingress-statistic finish at gap 24 or 32. It has a
better modeled finish at gap 16 under the declared producer
hold and issue assumptions. This is a useful compiler
alternative when the producer can supply that storage and
service. A local fixed range handoff is an alternative for
raw landings already materialized in SRAM.

For the declared exact-reader panel, retaining one more
BF16 panel adds 96 B to the settled output. With the two
scratch lines the floor is 1,632 B. Overwriting that panel
unconditionally cannot be repaired with the E4M3 codes and
original RMS statistic alone. A remedy can preserve an
exact representation, place the reader before the overwrite,
or make its precision contract known earlier. This experiment
checks the raw-preserving alternative only.

## Reproduction

Run `python3 scripts/ltx_inplace_format_handoff.py --output result.json`
with NumPy 2.5.4. The only array inputs are the eight existing
LTX capture files. The [result record](result.json.gz) is from
[run 50596074496](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50596074496)
at `snapshot/ltx-inplace-format-handoff-20261220`.
