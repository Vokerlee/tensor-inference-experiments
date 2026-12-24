# Which additional reader changes a pair of overlapping windows?

[Convolution group](../../guide/topics/convolution.md) · [Earlier finite communication check](../2026-12-24-request-capacity/README.md) · [Variable-length inverse](../2026-12-24-folded-volume/README.md)

## Result

Two neighboring stride-one sums of length three see four integers
from 0 through 3. A third consumer may request a label of the left
endpoint. Interpret the four levels as ordered values −3, −1, 1, 3
to obtain a sign flag or an outer-magnitude flag. Recovering the
integer sums also recovers the rescaled sums by a fixed affine map.

| Additional distinction | Labels in order | Responses | Bits for five independent groups | 4096-bit packets for 128 lanes |
|---|---|---:|---:|---:|
| None | 0000 | 58 | 30 | 1 |
| Sign | 0011 | 76 | 32 | 1 |
| Outer magnitude | 1001 | 90 | 33 | 2 |
| Low bit | 0101 | 92 | 33 | 2 |
| Sign and magnitude | 0123 up to relabeling | 112 | 35 | 2 |

The two one-bit tests on sign and magnitude are balanced on uniform
inputs. They differ in which pairs remain indistinguishable. For
128 lanes and five groups per lane the exact count is the number of
responses to the power 640. One packet fits exactly when the fifth
power fits in 32 bits. All counts here need at most two packets.
The lower bound allows joint coding across all lanes. It requires the
full product of legal inputs and a receiver without side information.

## Independent checks

[Prediction before the run](https://github.com/Vokerlee/tensor-inference-experiments/pull/4886).
For 2 through 8 ordered levels and window lengths 2, 3 and 4, enumerate
all input words. For every unlabelled partition of the first level set
form unions of its actual output pairs. Compare these with the gap
formula and the proposed minimum and maximum at each label count.
All **15882** partition and length cases agree across 21 geometries.

For the length-three case with four levels, the independent integer
F(2,3) calculation uses a filter of three ones. It agrees with direct
windows on all 256 words. The distinction counts concern the semantic
outputs. No speed comparison between im2col and Winograd follows.

## One-packet construction

Index the 76 sign outputs in order of first occurrence. The
[artifact](result.json) contains both tables. In each lane retain
the five low nibbles. The five high parts are digits from 0 to 4.
Pack two as a five-bit radix-five index and three as a seven-bit
index. This uses all 32 positions. The checker verifies the inverse
on all 3125 high tuples and all 1048576 low tuples. The two sets
occupy disjoint bits and their product includes all 76⁵ valid tuples.
This is a factorized check, not a run over billions of complete inputs.

Only transmitted bits are measured. No inference run is involved.
The check does not establish that these codes can replace a trained
activation tensor, that the link is occupied or that lookup hardware
is preferable to compiled operations. A separate encoder for each
window, an extra reader of the original, a changed tolerance or a
different maximum frame size changes the question.

## Reproduction

[Hosted CPU check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51558814250) · [Driver](../../../scripts/check_window_consumers.py) · [Environment](../../../.github/workflows/window-consumers.yml).
The Python standard library is sufficient. SHA-256 of the JSON is
`f7f8ab5272c3b9008c6d53968a95f5a9801be316f9178eb92dd048bb6eb577f6`.
