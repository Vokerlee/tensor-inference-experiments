# Which scale information has to travel with a window result?

[Precision group](../../guide/topics/precision.md) · [Equal weights and label geometry](../2026-12-24-window-consumers/README.md)

## Result

Take independent levels −3, −1, 1, 3 and two overlapping sums of three
values. Only the right endpoint of the second sum has gain 17/16.
The flag, if requested, reads the left endpoint of the first sum.
Both numerical answers have the same maximum absolute error allowance.
The label is exact.

[Prediction](https://github.com/Vokerlee/tensor-inference-experiments/pull/4888).
The minimum number of messages at error 1/16 should be 74 without a
flag, 76 with a sign and 94 with an outer-magnitude test. Unknown
scale information should change the required packet count.

| Flag | Exact | 1/16 | 2/16 | 3/16 |
|---|---:|---:|---:|---:|
| None | 112 | 74 | 62 | 58 |
| Sign | 112 | 76 | 76 | 76 |
| Outer magnitude | 112 | 94 | 94 | 90 |
| Low bit | 112 | 112 | 92 | 92 |
| Both sign and magnitude | 112 | 112 | 112 | 112 |

These are arithmetic test cases. The error radii probe predicted changes
in the answer count. None is a recommended neural network tolerance.

## Independent certificates

The [driver](../../../scripts/check_window_scale.py) enumerates legal
inputs in units of 1/16. It selects a witness and a reconstruction for
each uncovered answer in order. It then verifies coverage of every answer
and pairwise incompatibility of witnesses at twice the radius. Thus the
lower bound allows arbitrary encoders and real reconstructions. The
upper bound uses numbers exactly representable in BF16. Each coordinate
is an integer of magnitude below 256 times a power of two, within range.
[The JSON](result.json) stores both certificates, in the order
(label, first output, second output) and in units of 1/16 for the outputs.

## Two scale states

Keep the sign and radius 1/16. Permit the right gain to be 1 or 17/16.
A receiver that knows the gain needs only the same 76 nominal labels.
For 20 labels there is a common valid answer under either gain.
For 56 labels the two gains cannot always use a common answer.
The union for one tuple has a verified minimum of 132 messages.

If a hidden mode is shared by five groups in each of h lanes, independent
legal inputs give exactly 2 × 76^(5h) − 20^(5h) messages. For each
nominal label tuple, the two modes need separate messages exactly when
some position has incompatible outputs. Separate tuples cannot merge.
The counts for one and two lanes are 5067850752 and 12857767624679882752.
Only the latter fits the respective allowance of 32 bits per lane.
These counts combine the finite certificates with the product argument.
No exhaustive run over the product space is implied.

## Payload construction

At two lanes per mode, the ten 76-valued indices each supply two low
bits and one digit below 19. Pack the high digits in blocks of four,
four and two using 17, 17 and 9 bits. The shared mode takes the last
bit. The checker verifies all 130321 four-digit blocks and 361
two-digit blocks, the 76 low-part decompositions and the quotient
calculation for every reached value. A software compiler may implement
the same packing if allowed to operate across lanes.

Independent modes and a shared mode describe different allowed inputs.
A device cannot assume equality of two scales without checking it or
deriving it from the model. The packet comparison excludes the cost
of choosing a mode and does not establish wall-clock acceleration.

## Reproduction

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51560362801) · [Standard-library workflow](../../../.github/workflows/window-scale.yml).
SHA-256 of the compact JSON is
`44b24f558138057f3f9ccdd54011d33ba9cd2e23cafc55718ccb6c8fc87554b0`.
