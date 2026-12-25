# Which activation decisions transfer to W8?

[Four-way measurements](result.json) ·
[Activation-only runs](../2026-12-04-code-budget-vision/README.md) ·
[Corrected W8 runs](../2026-12-04-code-budget-fixed-weights/README.md)

## Two separate tests

On the same 100 Imagenette inputs, compare ConvNeXt V2 Tiny with its
original 1,000-class head. Cross the original or fixed symmetric W8
weights of the 36 MLP Linear layers with unchanged or quantized
activation inputs to those same layers. All four executions propagate
their own results. The fixed-weight variants use the original FP32
biases and reconstruct the quantized operands before Torch Linear.
The other weights and operations retain the original arithmetic.

The first test asks whether the **locations** selected for lower
precision survive a change of weights. The second asks whether the
**effect on logits** transfers even when the locations do survive.
These comparisons reuse network outputs. No inference path is rerun.

### Placement

Each position is an image, layer, spatial row and contiguous group
of up to 256 input channels. The [code rule](../../../docs/integer-precision-budget.md)
compares the additional source change with a fine INT8 query on
each current input. The tolerance only controls this comparison.
A lost position used the coarse width on the original-weight path
and used A8 on W8. A gained position made the opposite switch.

| Candidate and tolerance | Lost | Gained | Changed groups | Coarse MACs, original weights | Coarse MACs, W8 |
|---|---:|---:|---:|---:|---:|
| A4 at 1/4 | 232,026 | 232,485 | 8.610% | 58.447% | 58.429% |
| A4 at 1/8 | 32,277 | 32,165 | 1.194% | 7.663% | 7.657% |
| A6 at 1/16 | 107,434 | 108,971 | 4.011% | 60.562% | 60.578% |

The group denominator is 5,394,900. MAC shares use 4,455,531,264
logical matrix and convolution products per image, counting short
tails at their actual lengths. The 36 layers contribute 4,161,798,144.
Every first-layer mask matches. Later masks see different inputs.
For A4 at 1/4 the net change of 459 masks hides 464,511 switches.
This rules out exact reuse of these locations across weight paths.
The directions count disagreement with the live rule. They do not
prove a violated output budget or predict a frozen-mask trajectory.

### Response

Let logits Y, W, A and J denote the original, W8 alone, activation
policy alone and their joint execution. The additive prediction is
W + A − Y. Its residual H = (J − W) − (A − Y) tests the transfer of
the **same policy**, including any reaction to the current input.
Norms below concatenate all 100 logit vectors. The last column counts
top-1 differences between the additive prediction and J.

| Policy | ‖H‖ / ‖Y‖ | ‖H‖ / ‖J − W‖ | Top-1 misses / 100 |
|---|---:|---:|---:|
| A8 | 0.0143 | 0.828 | 0 |
| A4 everywhere eligible | 0.2089 | 0.395 | 5 |
| A6 everywhere eligible | 0.0501 | 0.434 | 2 |
| Phase A4, 1/12 | 0.0462 | 0.550 | 0 |
| Phase A6, 2/3 | 0.0402 | 0.477 | 0 |
| A4 at 1/4 | 0.1340 | 0.479 | 5 |
| A4 at 1/8 | 0.0344 | 0.802 | 0 |
| A6 at 1/16 | 0.0350 | 0.835 | 1 |

A fixed width still allows the scale and numerical codes to change.
For row 25, the native winner and true label are 217. Compare the
logit of 217 with that of 210, the actual joint winner.

| Activation policy | Y | W | A | W + A − Y | H | J |
|---|---:|---:|---:|---:|---:|---:|
| A6 at 1/16 | 0.27521 | 0.17227 | 0.14780 | 0.04486 | −0.07334 | −0.02848 |
| Uniform A6 | 0.27521 | 0.17227 | 0.14424 | 0.04130 | −0.18680 | −0.14550 |

The additive prediction still selects 217 for both. The uniform
control has zero placement switches. A mode change is unnecessary
for a reversal. Conversely, A4 at 1/8 switches positions but keeps
all native winners on W8. Inspect the direction of H at competing
classes before interpreting its norm. No internal source of H can
be uniquely attributed from these endpoints.

## Verification and limits

Run at [the checker revision](https://github.com/Vokerlee/tensor-inference-experiments/blob/80aab821f703e1fea8056ef1d44c234fa65ad392/scripts/check_activation_transfer.py)
with Python 3.12.16 and the standard library.

```sh
python3 -B scripts/check_activation_transfer.py --output /tmp/transfer.json
cmp /tmp/transfer.json reports/statistics/2026-12-25-activation-transfer/result.json
```

[Hosted execution](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51735338930)
checks the four report hashes, shared input manifest, checkpoint,
preprocessing, module order, labels, native logits and case hashes.
The corrected W8 report authenticates the deduplicated output files.
It compares positions only after validating call geometry, packed
tails, coarse counts, absence of pruning and input order. Uniform
and phase controls must match at every position. The result retains
per-layer transition counts, per-image norms and all changed winner
contrasts. Top-1 columns are Y, W, A, J and the additive prediction.

These are reused inputs and selected interventions, with no second
model, population estimate, native low-bit kernel or device timing.
A missed classification cannot establish hardware value. A software
implementation with access to the same current codes can apply the
same rule.
