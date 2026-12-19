# The retention choice changes with output-panel fanout

The [Wan history comparison](../2026-12-20-wan-history-preparation)
found a useful FP32 partial-state control for **one** N128 output panel.
This transfer uses the archived [LTX native projection shapes](../2026-12-02-ltx-causal-projection-risk/README.md):
self-attention's output projection maps K4096 to N4096 and the final
FFN projection maps K16384 to N4096. All 32 N128 panels of each
projection read the same input row. Each tested row comes from block 0,
at one of the recorded steps 0, 24 and 49. The half-K arrival cut is
a model intervention. The native capture did not report this timing.

## Matched alternatives

At the cut, the first half of the source row is ready and the second
half is about to reserve its full BF16 space. Charge two 512 B stages
and a 64 B descriptor in every plan. Starting from the unchanged raw
layout, remove 1,600 B from the arena budget, the same deficit as the
13 KiB Wan case. There are eight available K256 packets in the
attention prefix and 32 in the FFN prefix. Use the same 32 B/tick
operand port and two-slot late service as in Wan.

- The reversible controls use the existing exponent and readable E4M3
  packet encoders on the captured BF16 words. They preserve the captured BF16 words and canonical
  wide and narrow operands. Reuse the exact simultaneous fallback
  frontier and the fixed source-order scan from Wan. Packing and
  rejected scans are priced under the same optimistic encoder rates.
- A strong delayed baseline spills four raw packets to backing and
  rereads them in order. At 32 B/tick on the local port and 32 B/tick
  to backing, four local reads and writes to backing take 128 modeled
  ticks. The serial reload also takes 128. This control uses 2,048 B of
  backing. Backing availability and contention therefore matter. A
  source that already has a usable backing copy could defer at lower
  cost.
- To release a packet through early execution, process its contribution
  for **every** later output panel, preserving K order within each
  result. A pending direct wide or narrow plan needs one FP32 vector
  per panel. When either command is possible, retain both sets. Account
  separately for a common arena and for an arena with independent
  result memory. Charge weight programming for each visited K/N block.
  The cold-weight lower bound grants 2 MiB of warm weights and allows
  low-precision weights to be derived from the wide ones. The example
  programs BF16 K128 weights or FP8 K256 weights for the two modes.
  It does not claim that these weight layouts were measured on LTX.

## Capacity and preparation bounds

| Control | Known command | Wide or narrow request |
|---|---:|---:|
| FP32 state for all panel consumers | 16,384 B | 32,768 B |
| Retired packets needed in the common arena | 36 | 68 |
| Retired packets with an independent result arena | 4 | 4 |

The common-arena prefix execution is infeasible at both captured
shapes, even if early issue were free. No early subset of output
panels releases an input packet that the other panels still need.
With separate result memory, processing four packets can meet the
activation cut. Even for a fixed narrow command the optimistic lead
is at least 65,536 ticks under the stated RHS and backing service.
For a fixed wide command or both requests it is at least 196,608.
These are resource-work lower bounds with ideal overlap, no switch
penalty and the full warm-weight allowance. They do not charge a full
model traversal.

At the same deficit, none of the three self-attention rows packs its
eight available packets sufficiently. Raw backing fits all of them.
All three FFN rows can retain a reversible exponent layout. The
fastest certified source-order exponent policy requires 378–511
preparation ticks, versus 774–972 for the readable E4M3 prefix.
Backing enters the same arena earlier, at the price of an extra
transfer when the consumer needs the data.

## Ordered downstream service

The static delayed control partitions the 32 outputs into contiguous
panel groups. A one-panel group can hold its FP32 context through
the full K loop. A wider group reads each packet once and returns each
panel's state between packets. The optimizer enumerates all group
widths and partitions under this ordering. It charges shared FP32
feedback at 256 B/tick and matches operand and arithmetic in each
requested mode. The common RHS programming and arithmetic times are
outside these service totals.

The optimum uses one 32-panel group in this serialized service
model. On FFN, the wide operand and FP32 feedback stages take
9,088 ticks for raw and 9,037–9,038 for the exponent layout, before
any backing reload. The narrow E4M3-prefix layout reduces these
stages to 8,872–8,914 ticks. Its higher preparation cost remains
outside those late ticks. This qualifies the prepared-packet speed
benefit: feedback contributes 8,064 ticks to each 32-panel FFN
group, and the timing preference changes with the earlier
preparation and backing constraints.

## Reproduction and limits

[Hosted run 50548302359](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50548302359)
records all six profiles and the [complete result](result.json).
The schedule witness separately uses the retained
[INT8 arithmetic archive](../2026-12-04-integer-partial-codec/README.md).
It suspends accumulation at three K cuts and resumes in reversed
N-panel order while keeping each panel's K order. For both LTX
projection shapes, both recorded rounding modes and all 32 panels,
196,608 FP32 output values match their original bytes. This checks
state continuation using the archived arithmetic. It does not run
new BF16 or E4M3 inferences.

```sh
python scripts/ltx_panel_retention_cut.py \
    --capture reports/statistics/2026-12-02-ltx-causal-projection-risk/ltx-native-main-projections-20261202 \
    --arithmetic reports/statistics/2026-12-04-integer-partial-codec/ltx-integer-partial-arithmetic-20261203 \
    --output results/ltx-panel-retention-cut
```

The measured archive establishes fanout and values. The budgets,
K-arrival boundary, rate assumptions and weight warming conditions are
modeled. The experiment does not establish hardware cycles, whole-layer
stall behavior or end-to-end energy.
