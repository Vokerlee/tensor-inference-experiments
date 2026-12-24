# Which accumulator layouts must remain distinguishable?

[Group](../../guide/topics/convolution.md) · [Window labels](../2026-12-24-window-code-transform/README.md) · [Uniform return](../2026-12-24-volume-return-layout/README.md)

## Decision

**Four layout bits per tile suffice and three fail** under the following
contract. There are eight output positions, one fixed reversible accumulator
matrix over the tile, 216 individual updates and at most four destinations
per arriving product. The output code at a position is shared over channels.
Different codes at a plane have separate products. All label partitions
are allowed. These counts do not pay for routing a product to its own
label, sending numerical scales, forming the observer or reading its table.

A static spatial basis minimizes total updates but reaches eight destinations.
A fixed basis working at both limits on every partition would have to be
spatial on the all-singleton partition and cannot work on the common code.

## Finite certificate

1. At minimum work every accumulator row has the form of a three-letter
   tensor word on one label. Letters 0, 1, 2, 3 denote picking endpoint
   zero, picking endpoint one, sum and difference. Each reaches 27 planes.
   Only groups larger than four need a nonspatial choice.
2. For each possible strict majority consider its hardest partition, which
   keeps the remaining sites separate. Enumerate independent words supported
   on that majority. Bound the depth of a branch by the remaining rows and
   reject a fifth update immediately. Complete the other sites with spatial
   coordinates. Cube isometries reduce the 92 proper majorities to seven
   representatives. The eight-site demand only needs a separate witness if
   no proper majority shares it.
3. For each layout compute every majority it serves. A coupled row has to
   be inside that majority. All other coordinates contribute on their
   individual supports. Discard contained families. The 101 maximal families
   have six distinct count profiles under the cube symmetries.
4. Give weight 1 to all eight sites, 1/6 to each seven-site demand,
   1/2 to each image of 012347 and 1/2 to each image of 01247, numbering
   sites from 0 to 7 in binary order. Every profile has weight at most one.
   Total demand weight is 1 + 8/6 + 12/2 + 8/2, just above twelve.
   Thirteen explicit layouts cover every majority. Spatial coordinates
   are forced on all singletons and suffice whenever no majority exists.
   This adds exactly one. The greedy search is used only for the upper
   certificate. The lower certificate uses the full family enumeration.
5. The final check reconstructs every masked column for every claimed
   hardest partition with exact rational arithmetic. A scalar multiple
   of a row preserves support. The stored integer witnesses use decoder
   divisors 1, 2 or 4. Integer wrap needs a separate scaling argument.

## Reproduce

Run from the experiment root with the Python standard library.

```sh
python3 -B scripts/check_masked_fanout.py --output result.json
python3 -B scripts/check_layout_codebook.py --output layouts.json
```

[Shape check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51493858671)
and [cover check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51494349167)
ran on hosted CPU. The first output was identical after sharing the generator.
[Shape certificates](result.json) · [Weights, profiles and covering layouts](layouts.json).
Different valid witnesses need not be byte-identical across Python versions.

| Output | SHA-256 |
|---|---|
| result.json | 602c1d305b0794b7c0fe3e4e03da7333a4355ef47329163f0c189af436287fd3 |
| layouts.json | f02be082cf97c8297eabe5a0ac854bb1e501f62687ab07d62137fc87ec04f718 |

**Limit.** This is a finite circuit and information certificate. It assumes
the indicated transform, no skipped active labels, no buffer between arrivals
and no change of accumulator coordinates within a tile. It gives no timing
for a whole layer. With fewer legal partitions the minimum may fall.
