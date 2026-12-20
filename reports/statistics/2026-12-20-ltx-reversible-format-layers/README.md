# A fast E4M3 layer and a reversible late-reader layer

The [LTX address handoff](../2026-12-20-ltx-inplace-format-handoff/README.md)
showed that the E4M3 codes and the original RMS statistic can
be insufficient for an arbitrary later exact reader. Test
whether a separate reversible remainder lets a known early
receiver use those same E4M3 codes while the late exact reader
can be serviced without learning its decision at production.

## What is written and verified

Use the original six E4M3 panels of the fixed mask for all 320
native LTX rows. Hold the original RMS and the E4M3 codes fixed.
One residual stores BF16 rank differences from the reconstructed
E4M3 values, with an exception bitmap and raw words. The other
stores the position of each BF16 magnitude within the preimage
of its existing E4M3 code. The endpoints of those ranges follow
nearest-even rounding at the published panel scale. A native
minus-zero word, which has a positive zero code, needs its own
sign bit. Decode both representations and check the BF16 bits.
Padding, the panel scale, the residual metadata and optional
exceptions count toward storage. The exact exponent comparison
uses the established exponent, fraction and exception layout at
N128 width. The E4M3 prefix has 129 bytes before transaction
alignment. No new native captures or model weights are used.

For local residence, compare a single adjacent prefix and
residual object, separately 32 B-aligned objects, the full BF16
or exact exponent record with on-demand E4M3 conversion, and
the E4M3 prefix mirrored alongside either exact record. For
backed residence the fast prefix stays local while the
remainder can use another port. Exact controls can alternatively
back the original or its reversible exponent record. Price
the first consumer even where a late exact read never occurs.
The optional exact read is allowed on one specified narrow
panel or on all six, with both unchanged BF16 endpoints
outside the optional contract. These are imposed reader
contracts on the same captured activations.

## Memory and service comparison

Use a reusable BF16 staging interval of 256 B where a
conversion needs it, plus two 32 B working lines. Settled
bytes are measured separately. Local write and read sizes
are counted after alignment. For local codec comparisons
the paid serial service and a per-resource overlap floor
are recorded. Backed schedules actually allow overlap
between shared 32 B/tick local service, vector service and
4 or 32 B/tick backing service. Reuse one producer slot
under backpressure. Hold the next early consumer until the
row statistic and operands are ready. The late exact read
follows the early consumer. Model a producer hold as a
separate 256 B staging interval with direct access instead
of a SRAM reread. Give the same option to the exact plans.
The rank implementation assumes an available table indexed
by scale and code. Charge the assumed pack/decode service
and independently double the residue decode price.

At equal 1,536 and 1,792 B local capacity, also search fixed per-panel
combinations of local and backed raw, exponent and mirrored
records. Size each slot from the maximum aligned outcome for
that panel, before replay. Search multiplicities of the eight
options with increasing and decreasing placement order.
Pick the best early finish and the best complete finish
from the declared menu, independently, and replay both
on all rows. This is a fixed mixed control of the same
two phases, with a bounded set of fixed schedules. These are model
ticks with declared compute and port service. The study
does not measure device performance.

## Results

All 1,920 native narrow panels recover the original BF16 bits.
The rank residual takes 71–77 B, with mean 73.33 B. The delta
residual takes 65–90 B, with mean 80.97 B. At 32 B alignment,
both use 96 B for every measured separate sidecar. Together
with the 160 B prefix slot, that is the same 256 B as raw
BF16. A joint record needs 224 B and can be larger than the
standalone exact exponent representation. Thus the raw
rank size gain over the delta code does not become a
separate-transaction traffic gain in this capture.

| Possible exact panels | Backing B/tick | Separate producer hold | Local budget B | Early, mixed exact / layered | Complete, mixed exact / layered |
| --- | ---: | --- | ---: | ---: | ---: |
| 1 | 4 | No | 1792 | 357.18 / 323 | 415.35 / 351 |
| 1 | 4 | Yes | 1536 | 309.18 / 275 | 367.35 / 303 |
| 1 | 4 | Yes | 1792 | 246 / 275 | 254 / 303 |
| 1 | 32 | No | 1792 | 294 / 304 | 302 / 313 |
| 6 | 4 | No | 1792 | 449.19 / 438 | 568.97 / 586 |
| 6 | 4 | Yes | 1536 | 417.19 / 390 | 536.97 / 538 |
| 6 | 32 | Yes | 1536 | 220 / 276 | 244 / 310 |

The split can help under a tight local budget and slow backing
when only one panel may need exact recovery. It removes
64.35 modeled ticks from the complete comparison in both
listed winning configurations. The equal-budget exact
control there mirrors an exponent record in backing and
the E4M3 body locally. Its backed record averages 216.7 B
versus the split's 96 B. Doubling the split decoder price
adds four ticks to the complete one-panel route and keeps
these two wins.

Increasing local room with a separate producer hold lets the
best exact control keep the single needed panel in BF16.
For all six panels, the optimized mixed exact layout can keep
selected panels in fast SRAM and back the others. This
changes the preferred route even at 4 B/tick. The all-six
tight case with a hold still improves early release by
27.19 ticks, while the complete modeled finish increases
by 1.03 ticks. Thus the difference depends both on the
particular late-reader contract and the target endpoint of
the schedule. A physical design would still have to budget the
rank table and validate the modeled issue costs.

As an independent byte-size check, the two ConvNeXt GRN
blocks contain 288 N128 panels each. Their joint rank
representation needs 64,512 aligned bytes in each block,
versus 64,064 and 63,360 B for exact exponent records at the
same panel granularity. The previously audited exact slab
schedules take 10,993 and 11,009 ticks with a 58,368 B arena.
The split supplies no established improvement for those
exact FC2 and gradient readers. The ConvNeXt check verifies
the lossless record sizes, and does not change the forward
FC2 precision or its existing calendar.

## Reproduction

```sh
python3 scripts/ltx_reversible_format_layers.py --output result.json
```

[Results](result.json.gz) come from
[run 50596974600](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50596974600)
at `snapshot/ltx-reversible-format-layers-20261220`. The inputs
are the existing LTX captures and the two authenticated
ConvNeXt GRN inputs. NumPy 2.5.4 was used.
